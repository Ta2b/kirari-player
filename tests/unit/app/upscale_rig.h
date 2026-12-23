// The gpu stage rig of the [app][stage] tests: the UpscaleStage stage on the fake backend (stage_rig.h), its
// fake engines and the live settings, and the shape of the frames received.
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/player/options.h"
#include "chain/run/live_settings.h"
#include "chain/run/upscale_stage.h"
#include "core/clock.h"
#include "stage_rig.h"

namespace kirari::app::play::upscale_test {

inline constexpr int kWidth = 320;
inline constexpr int kHeight = 180;
inline constexpr std::int64_t kPeriodUs = 40'000;

struct Rig : test::StageRig {
  test::FakeEngine span{"span", {"input"}, {"output"}};
  test::FakeEngine rife{"rife", {"input"}, {"output"}};
  test::FakeEngine drba{"drba", {"pair01", "pair12"}, {"output"}};
  test::FakeEngine drba_motion{"drba_motion", {"pair01", "pair12"}, {"flow", "mask"}};
  test::FakeEngine motion{"rife_motion", {"input"}, {"flow", "mask"}};
  std::shared_ptr<LiveSettings> live = std::make_shared<LiveSettings>();

  // SPAN always; RIFE ×num/den through the live settings when with_rife.
  UpscaleSetup setup(bool with_rife, Factor factor = {.num = 2, .den = 1}, std::uint32_t slot_count = 4) {
    live->set_rife_factor(with_rife ? factor : Factor{.num = 1, .den = 1});
    return UpscaleSetup{.backend = &backend,
                        .engine = &span,
                        .rife = with_rife ? &rife : nullptr,
                        .live = live,
                        .source_width = kWidth,
                        .source_height = kHeight,
                        .slots = slots(slot_count, kWidth * kSpanFactor, kHeight * kSpanFactor)};
  }
  void start(UpscaleSetup s, const MasterClock* clock = nullptr) {
    auto started = UpscaleStage::start(init(clock), std::move(s));
    if (!started) FAIL("refusal " << name(started.error().code) << ": " << started.error().detail);
    stage = std::move(*started);
  }
  // Pushes frames id = first … last, kPeriodUs apart, in the given epoch.
  void feed(std::uint32_t first, std::uint32_t last, std::uint32_t epoch = 0) {
    for (std::uint32_t id = first; id <= last; ++id)
      REQUIRE(push(test::host_frame(id, kWidth, kHeight, static_cast<std::int64_t>(id) * kPeriodUs, epoch)));
  }
};

// A clock the test moves while the gpu thread reads it.
struct MovingClock final : MasterClock {
  mutable std::mutex mutex;
  ClockSnapshot value;
  ClockSnapshot snapshot() const override {
    const std::scoped_lock lock(mutex);
    return value;
  }
  void jump(std::int64_t media_us) {
    const std::scoped_lock lock(mutex);
    value.media_us = media_us;
    value.host_us = host_now_us();
  }
};

// Waits for the fake backend's log to count n entries equal to entry; false after the timeout, which is only
// a safety net: the test moves on as soon as the condition is true, without a fixed wait.
inline bool logged(const Rig& rig, std::string_view entry, std::size_t n = 1,
                   std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
  const auto until = std::chrono::steady_clock::now() + timeout;
  while (rig.backend.count(entry) < n) {
    if (std::chrono::steady_clock::now() > until) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

// The stage has nothing left to do; its slots are returned as they arrive if release.
inline bool drained(Rig& rig, bool release = true) {
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!rig.stage->idle()) {
    if (std::chrono::steady_clock::now() > until) return false;
    if (release) rig.release_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

// "3": source 3 as is; "2-3": a frame between sources 2 and 3.
inline std::vector<std::string> shape_of(const std::vector<RingFrame>& frames) {
  std::vector<std::string> out;
  for (const RingFrame& f : frames) {
    out.push_back(f.left == f.right ? std::to_string(f.left.value)
                                    : std::to_string(f.left.value) + "-" + std::to_string(f.right.value));
  }
  return out;
}

inline std::vector<std::int64_t> pts_of(const std::vector<RingFrame>& frames) {
  std::vector<std::int64_t> out;
  for (const RingFrame& f : frames) out.push_back(f.pts_us);
  return out;
}

}  // namespace kirari::app::play::upscale_test
