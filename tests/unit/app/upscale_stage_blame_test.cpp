// A network's refusal during playback names the stage that returned it; a refusal that comes from no network
// (ingestion) names none. The fallback (stage_fallback.h) only removes the named stage.
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/player/links.h"
#include "chain/run/upscale_stage.h"
#include "stage_rig.h"
#include "upscale_rig.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;
using upscale_test::Rig;

std::vector<Refusal> refused_by(const std::string& engine, bool with_rife, const std::string& op = {},
                                bool motion = false) {
  Rig rig;
  rig.backend.refuse_engine(engine);
  if (!op.empty()) rig.backend.refuse_op(op);
  UpscaleSetup s = rig.setup(with_rife, Factor{.num = 2, .den = 1});
  if (motion) {
    s.rife = nullptr;
    s.rife_motion = &rig.motion;
  }
  rig.start(std::move(s));
  rig.feed(1, 4);
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (rig.reported().empty() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  rig.stage.reset();
  return rig.reported();
}

}  // namespace

TEST_CASE("C09-01: a SPAN refusal during playback names SPAN", "[app][stage]") {
  const std::vector<Refusal> reported = refused_by("span", false);
  REQUIRE_FALSE(reported.empty());
  CHECK(is_fatal_stage_key(reported[0].key));
  CHECK(blamed_stage_key(reported[0].key) == kSpanRefusalKey);
  CHECK(reported[0].code == RefusalCode::VendorCallFailed);  // the code stays
}

TEST_CASE("a motion measurement lost before the grid names interpolation", "[app][stage][free]") {
  // Fast mode, one instant per pair away from the middle: its motion is read back before the next pair is
  // planned. Like the pass that measured it, that reading only removes interpolation.
  Rig rig;
  rig.backend.refuse_flow_take(true);
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1});
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  rig.live->set_free(true, 30'000, host_now_us());
  rig.start(std::move(s));
  rig.feed(1, 4);
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (rig.reported().empty() && std::chrono::steady_clock::now() < deadline) {
    rig.release_all();
    std::this_thread::sleep_for(1ms);
  }
  rig.stage.reset();
  const std::vector<Refusal> reported = rig.reported();
  REQUIRE_FALSE(reported.empty());
  CHECK(blamed_stage_key(reported[0].key) == kMotionRefusalKey);
}

TEST_CASE("C09-01: a RIFE refusal during playback names interpolation", "[app][stage]") {
  const std::vector<Refusal> reported = refused_by("rife", true);
  REQUIRE_FALSE(reported.empty());
  CHECK(is_fatal_stage_key(reported[0].key));
  CHECK(blamed_stage_key(reported[0].key) == kMotionRefusalKey);
}

TEST_CASE("an interpolation kernel refused during playback names interpolation", "[app][stage]") {
  // Not a network: the warp, the RIFE input. Playback goes on without interpolation instead of stopping.
  for (const std::string op : {"warp_blend", "rife_input"}) {
    INFO(op);
    const std::vector<Refusal> reported = refused_by("", true, op, true);
    REQUIRE_FALSE(reported.empty());
    CHECK(blamed_stage_key(reported[0].key) == kMotionRefusalKey);
  }
}

TEST_CASE("C09-01: the stage refusal keys", "[app][stage]") {
  CHECK(fatal_stage_key("") == kFatalStageKey);
  CHECK(fatal_stage_key("audio.delay_ms") == kFatalStageKey);
  CHECK(fatal_stage_key(kSpanRefusalKey) == "stage.fatal|stage.span");
  CHECK(fatal_stage_key(kRingRefusalKey) == "stage.fatal|stage.ring");  // the ring keeps its stage too
  CHECK(is_fatal_stage_key("stage.fatal|stage.motion"));
  CHECK_FALSE(is_fatal_stage_key("stage.fatalx"));
  CHECK_FALSE(is_fatal_stage_key(kSpanRefusalKey));
  CHECK(blamed_stage_key(kFatalStageKey).empty());
  CHECK(blamed_stage_key(kRingRefusalKey) == kRingRefusalKey);
  CHECK(blamed_stage_key("other").empty());
  // A key already set stays.
  std::expected<void, Refusal> keyed = std::unexpected(Refusal{.code = RefusalCode::Cancelled, .key = "x"});
  CHECK(blame_stage(keyed, kSpanRefusalKey).error().key == "x");
  CHECK(blame_stage({}, kSpanRefusalKey).has_value());
}

}  // namespace kirari::app::play
