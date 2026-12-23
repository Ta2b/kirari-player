// The loop round after a gap in time: announced sleep, seen sleep, loop freeze without a pause, GPU refused
// or lost on waking.
#include "app/play/player/after_gap.h"

#include <cstdint>
#include <expected>
#include <optional>
#include <ranges>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "app/play/ui/controls.h"
#include "doubles.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

using test::FakeClock;
using test::FakeScreen;
using test::FakeStages;
using test::ring_frame;

constexpr std::int64_t kSourceUs = 41'708;
constexpr std::int64_t kGapUs = 30'000'000;
using Health = std::optional<std::expected<void, Refusal>>;

// A session showing a frame, the clock at 1 s.
struct Rig {
  FrenchUi french;
  FakeStages stages;
  FakeScreen screen;
  FakeClock clock;
  Session session{SessionConfig{.display_period_us = 16'667}, stages, screen, clock};
  Controls controls;
  Rig() {
    for (std::uint32_t k = 0; k < 40; ++k) session.handle(ring_frame(k, k * kSourceUs));
    (void)session.tick(screen.now_us);
    clock.value = {.media_us = 1'000'000, .host_us = screen.now_us, .rate = 1.0, .valid = true};
    (void)session.tick(screen.now_us);
    stages.log.clear();
  }
  bool sought_exact() const {
    return std::ranges::any_of(
        stages.log, [](const std::string& l) { return l.starts_with("seek ") && !l.ends_with("fast"); });
  }
  bool toast() const { return controls.toast(screen.now_us).has_value(); }
};

}  // namespace

TEST_CASE("C12-09: announced sleep, pause and reopening of the chain, without seek", "[app][sleep]") {
  Rig rig;
  bool announced = true;
  const AfterGap out =
      after_gap_seen(rig.session, rig.controls, kGapUs, false, Health{}, announced, rig.screen.now_us);
  CHECK(out.reopen);
  CHECK_FALSE(out.lost);
  CHECK_FALSE(announced);
  CHECK(rig.session.paused());
  CHECK_FALSE(rig.sought_exact());  // the reopened chain starts again from the position
  // F50-03: the message waits for the reopened chain's first frame, not for "Loading" to hide it.
  CHECK_FALSE(rig.toast());
  rig.controls.show_deferred(rig.screen.now_us);
  CHECK(rig.toast());
}

TEST_CASE("C31-08: sleep seen only at wake-up, pause and reopening of the chain", "[app][sleep]") {
  Rig rig;
  bool announced = false;
  const AfterGap out = after_gap_seen(rig.session, rig.controls, kGapUs, true,
                                      Health{std::expected<void, Refusal>{}}, announced, rig.screen.now_us);
  CHECK(out.reopen);
  CHECK(rig.session.paused());
  CHECK_FALSE(rig.sought_exact());  // the reopened chain starts again from the position
  // F50-03: the message waits for the reopened chain's first frame, not for "Loading" to hide it.
  CHECK_FALSE(rig.toast());
  rig.controls.show_deferred(rig.screen.now_us);
  CHECK(rig.toast());
}

TEST_CASE("C12-09: loop freeze, resync without pause or message", "[app][sleep]") {
  Rig rig;
  bool announced = false;
  const AfterGap out =
      after_gap_seen(rig.session, rig.controls, kGapUs, false, Health{}, announced, rig.screen.now_us);
  CHECK_FALSE(out.reopen);
  CHECK_FALSE(rig.session.paused());
  CHECK(rig.sought_exact());
  CHECK_FALSE(rig.toast());
}

TEST_CASE("Loop freeze: the resync aims inside the source on screen", "[app][sleep]") {
  Rig rig;
  const std::int64_t start_us = rig.session.view().position_us;
  bool announced = false;
  static_cast<void>(
      after_gap_seen(rig.session, rig.controls, kGapUs, false, Health{}, announced, rig.screen.now_us));
  // At its start, a timestamp rounded to the millisecond would give back the source before it.
  CHECK(rig.session.view().position_us > start_us + 10'000);
  CHECK(rig.session.view().position_us < start_us + kSourceUs - 10'000);
}

TEST_CASE("Announced sleep given up: the playback it paused goes on", "[app][sleep]") {
  Rig rig;
  SECTION("it was playing") {
    const bool was_playing = pause_for_sleep(rig.session);
    CHECK(rig.session.paused());
    bool announced = true;
    after_announced_sleep(rig.session, announced, was_playing);
    CHECK_FALSE(announced);
    CHECK_FALSE(rig.session.paused());
  }
  SECTION("it was already paused") {
    rig.session.command(cmd::Pause{});
    const bool was_playing = pause_for_sleep(rig.session);
    bool announced = true;
    after_announced_sleep(rig.session, announced, was_playing);
    CHECK(rig.session.paused());
  }
  SECTION("the sleep took place") {
    const bool was_playing = pause_for_sleep(rig.session);
    bool announced = true;
    static_cast<void>(
        after_gap_seen(rig.session, rig.controls, kGapUs, true, Health{}, announced, rig.screen.now_us));
    after_announced_sleep(rig.session, announced, was_playing);
    CHECK(rig.session.paused());
  }
}

TEST_CASE("C12-09: GPU refused at wake-up, the chain reopens; lost, it restarts", "[app][sleep]") {
  {
    Rig rig;
    bool announced = false;
    const Health refused{std::unexpected(Refusal{RefusalCode::GpuMemoryExhausted, "tampons perdus"})};
    const AfterGap out =
        after_gap_seen(rig.session, rig.controls, kGapUs, true, refused, announced, rig.screen.now_us);
    CHECK(out.reopen);
    CHECK_FALSE(out.lost);
    CHECK(rig.session.paused());
    CHECK_FALSE(rig.sought_exact());
  }
  {
    Rig rig;
    bool announced = false;
    const Health lost{std::unexpected(Refusal{RefusalCode::DeviceLost, "appareil perdu"})};
    const AfterGap out =
        after_gap_seen(rig.session, rig.controls, kGapUs, true, lost, announced, rig.screen.now_us);
    REQUIRE(out.lost);
    CHECK(out.lost->code == RefusalCode::DeviceLost);
    CHECK(out.paused);  // the restart keeps the pause from before the sleep
  }
  {
    // A GPU refusal after a freeze, without a sleep, also reopens the chain, without a pause or a seek.
    Rig rig;
    bool announced = false;
    const Health refused{std::unexpected(Refusal{RefusalCode::GpuMemoryExhausted, "tampons perdus"})};
    const AfterGap out =
        after_gap_seen(rig.session, rig.controls, kGapUs, false, refused, announced, rig.screen.now_us);
    CHECK(out.reopen);
    CHECK_FALSE(out.paused);
    CHECK_FALSE(rig.session.paused());
    CHECK_FALSE(rig.sought_exact());
  }
}

}  // namespace kirari::app::play
