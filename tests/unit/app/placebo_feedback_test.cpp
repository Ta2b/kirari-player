// Presentation feedback (app/play/screen/placebo_feedback.h) without a GPU: a simulated wp_presentation
// feedback source, and present timing without a device, which falls back at once.
#include "app/play/screen/placebo_feedback.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <spdlog/logger.h>

#include "app/play/screen/placebo_wayland.h"
#include "app/play/session/present_level.h"

namespace kirari::app::play {
namespace {

constexpr std::uint32_t k144HzNs = 6'944'444;
constexpr std::int64_t k144HzUs = 6'944;

// The simulated compositor: each feedback request is noted; the test says what comes back.
class FakeWayland final : public WaylandPresentation {
 public:
  void request(std::uint64_t id) override { requested.push_back(id); }
  void read(std::vector<WaylandDone>& out) override {
    out.insert(out.end(), coming.begin(), coming.end());
    coming.clear();
  }
  std::vector<std::uint64_t> requested;
  std::vector<WaylandDone> coming;
};

std::shared_ptr<spdlog::logger> quiet() {
  return std::make_shared<spdlog::logger>("test-feedback");
}

struct WaylandRig {
  FakeWayland* fake = nullptr;
  std::optional<PresentFeedback> feedback;
  std::int64_t now_us = 1'000'000;
  WaylandRig() {
    auto source = std::make_unique<FakeWayland>();
    fake = source.get();
    feedback.emplace(nullptr, PresentLevel::Wayland, PresentCaps{.wayland_presentation = true}, quiet(),
                     std::move(source));
  }
  // count presentations at 144 Hz; each comes back at the next round with what the compositor says.
  void present(int count, std::uint32_t refresh_ns, std::uint32_t flags) {
    for (int i = 0; i < count; ++i) {
      feedback->prepare_wayland(now_us);
      const std::uint64_t id = fake->requested.back();
      fake->coming.push_back(WaylandDone{.id = id,
                                         .visible_us = now_us + 2 * k144HzUs,
                                         .refresh_ns = refresh_ns,
                                         .msc = id,
                                         .flags = flags});
      now_us += k144HzUs;
    }
    feedback->prepare_wayland(now_us);  // reads the last feedback again
  }
};

}  // namespace

TEST_CASE("wp_presentation feedback: each presentation requests its feedback", "[app][present]") {
  WaylandRig rig;
  rig.present(3, k144HzNs, kWaylandKindVsync);
  REQUIRE(rig.fake->requested.size() == 4);
  CHECK(rig.fake->requested[0] == 1);
  CHECK(rig.fake->requested[3] == 4);
  CHECK(rig.feedback->last_id() == 4);
  CHECK(rig.feedback->last_read().id == 3);
  CHECK(rig.feedback->dated());
}

TEST_CASE("wp_presentation feedback: switching to VRR removes the grid (C10-01)", "[app][present]") {
  WaylandRig rig;
  // Windowed, fixed 144 Hz: the period is reported and the state changes once.
  rig.present(10, k144HzNs, kWaylandKindVsync);
  CHECK(rig.feedback->refresh_state() == RefreshState::Fixed);
  CHECK(rig.feedback->fixed_refresh());
  CHECK(rig.feedback->refresh_duration_ns() == k144HzNs);
  CHECK(rig.feedback->take_refresh_change());
  CHECK_FALSE(rig.feedback->take_refresh_change());
  // Full screen, KWin arms VRR: refresh = 0. Before, the 144 Hz period stayed, and so did the Fixed state.
  rig.present(10, 0, kWaylandKindVsync);
  CHECK(rig.feedback->refresh_state() == RefreshState::Unknown);
  CHECK_FALSE(rig.feedback->fixed_refresh());
  CHECK(rig.feedback->refresh_duration_ns() == 0);
  CHECK(rig.feedback->take_refresh_change());
  CHECK(rig.feedback->clock().nominal_period_us() == 0.0);
  // Back to windowed: fixed again.
  rig.present(10, k144HzNs, kWaylandKindVsync);
  CHECK(rig.feedback->fixed_refresh());
  CHECK(rig.feedback->take_refresh_change());
}

TEST_CASE("wp_presentation feedback: a frame outside vblank does not make a fixed rate (C10-01)",
          "[app][present]") {
  WaylandRig rig;
  rig.present(5, k144HzNs, 0x6);  // hardware clock and zero copy, without vsync
  CHECK(rig.feedback->refresh_state() == RefreshState::Unknown);
  CHECK_FALSE(rig.feedback->take_refresh_change());
}

TEST_CASE("wp_presentation feedback: a frame discarded by the compositor is not dated", "[app][present]") {
  WaylandRig rig;
  rig.feedback->prepare_wayland(rig.now_us);
  rig.fake->coming.push_back(WaylandDone{.id = 1, .visible_us = 0});
  rig.feedback->prepare_wayland(rig.now_us + k144HzUs);
  CHECK(rig.feedback->last_read().id == 0);
  CHECK(rig.feedback->refresh_state() == RefreshState::Unknown);
}

#if defined(VK_KHR_present_id2) && defined(VK_KHR_present_wait2) && defined(VK_EXT_present_timing)
TEST_CASE("Presentation feedback: present timing without functions falls back on an offered level (C10-03)",
          "[app][present]") {
  // Without a device, the present timing functions are missing: the level falls back right at construction.
  const PresentCaps timing_only{.present_id2 = true, .timing = true};
  const PresentFeedback alone(nullptr, PresentLevel::Timing, timing_only, quiet());
  CHECK(alone.level() == PresentLevel::Open);
  const PresentCaps with_wait{.present_id2 = true, .present_wait2 = true, .timing = true};
  const PresentFeedback waits(nullptr, PresentLevel::Timing, with_wait, quiet());
  CHECK(waits.level() == PresentLevel::Wait);
  const PresentFeedback dated(nullptr, PresentLevel::Timing, timing_only, quiet(),
                              std::make_unique<FakeWayland>());
  CHECK(dated.level() == PresentLevel::Wayland);
}

TEST_CASE("Presentation feedback: libplacebo gets one VkPresentTimingInfoEXT", "[app][present]") {
  const VkPresentTimingInfoEXT info = timing_request(7, VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT, 0);
  pl_vulkan_present present{};
  request_timing(present, info);
  const auto* seen = static_cast<const VkPresentTimingInfoEXT*>(present.timing);
  CHECK(seen->sType == VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT);
  CHECK(seen->timeDomainId == 7);
  CHECK(seen->presentStageQueries == VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT);
  CHECK(seen->flags == 0);  // an absolute time, and none here
  CHECK(seen->targetTime == 0);
}
#endif

}  // namespace kirari::app::play
