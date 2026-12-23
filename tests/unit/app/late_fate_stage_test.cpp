// "One frame at a time" producer (UpscaleSetup::late_fate): each instant is compared with the clock predicted
// just before it is computed. Here, the clock jumps while the pair waits for a slot: with late_fate, its past
// instants are neither computed nor written; without it, they come out late. Also what Fast mode writes and
// counts when a pair loses some of its instants: the drawing after a held one, the counters of "Turn off if
// the graphics card can't keep up" and the measured service time.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "chain/run/live_settings.h"
#include "core/ring.h"
#include "core/vblank_clock.h"
#include "doubles.h"
#include "media/flash_dimmer.h"
#include "upscale_rig.h"

namespace kirari::app::play {
using namespace upscale_test;
using namespace std::chrono_literals;

namespace {

struct Played {
  std::vector<std::string> shape;
  std::size_t rife = 0;
  std::size_t span = 0;
  std::size_t drba = 0;
};

Played play(bool late_fate, bool drba = false) {
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = 0, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.live->set_free(true, 6'060, host_now_us());
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.clock = &clock;
  s.late_fate = late_fate;
  if (drba) {
    s.rife = nullptr;
    s.distil_drba = &rig.drba_motion;
    s.drba_motion = true;
    s.warp_after_span = true;
  }
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  if (drba) rig.feed(2, 2);              // DistilDRBA waits for the next frame to show source 1
  REQUIRE(rig.collect(1, false));        // the only slot is held
  rig.feed(drba ? 3 : 2, drba ? 3 : 2);  // the pair (1, 2) is prepared on time, then waits for the slot
  // The pair (1, 2) prepared (RIFE input written, or the next one's measurements started for DistilDRBA): it
  // waits for the slot. A condition, not a fixed wait: on a loaded machine, 150 ms was not always enough.
  REQUIRE(logged(rig, drba ? "scores_start 2 3" : "rife_input"));
  clock.jump(10'000'000);  // the clock passes the pair during the wait
  rig.release_all();
  (void)rig.collect(4, true, 400ms);
  rig.stage.reset();
  return Played{.shape = shape_of(rig.sink.frames()),
                .rife = rig.backend.count("engine rife"),
                .span = rig.backend.count("engine span"),
                .drba = rig.backend.count("engine drba_motion")};
}

}  // namespace

TEST_CASE("gpu stage: Fast keeps B's SPAN when all its intermediates pass", "[app][stage][free]") {
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.live->set_free(true, 6'060, host_now_us());
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.clock = &clock;
  s.late_fate = true;
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  rig.start(std::move(s), &clock);
  rig.feed(1, 2);
  REQUIRE(rig.collect(1, false));
  REQUIRE(logged(rig, "rife_input"));

  // The two instants 46,060 and 66,060 are late. B (80,000), past the last instant, comes out as the source
  // in its place (free_grid.h); it still stays the left source of the pair (B, C).
  clock.jump(70'000);
  rig.release_all();
  const auto until = std::chrono::steady_clock::now() + 2s;
  while (!rig.stage->idle() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(1ms);
  REQUIRE(rig.stage->idle());
  CHECK(pts_of(rig.sink.frames()) == std::vector<std::int64_t>{40'000, 80'000});
  CHECK(rig.backend.count("engine rife_motion") == 0);

  clock.jump(70'000);
  rig.feed(3, 3);
  REQUIRE(rig.collect(2));
  rig.stage.reset();
  const auto pairs = rig.backend.warp_pairs();
  REQUIRE_FALSE(pairs.empty());
  CHECK(pairs.front() == std::pair<std::uint32_t, std::uint32_t>{2, 3});
  CHECK(rig.backend.count("engine span") == 3);
}

TEST_CASE("gpu stage: Fast, an instant that passed during the wait is neither computed nor written",
          "[app][stage][free]") {
  const Played late = play(true);
  CHECK(late.shape == std::vector<std::string>{"1", "2"});  // source 2, late too: nothing else to show
  CHECK(late.rife == 0);
  CHECK(late.span == 2);
}

TEST_CASE("gpu stage: Fast, DistilDRBA does not compute an already past instant either (A09-07)",
          "[app][stage][free]") {
  const Played late = play(true, true);
  CHECK(late.shape == std::vector<std::string>{"1", "2"});
  CHECK(late.drba == 0);
  const Played old = play(false, true);
  INFO("shape " << old.shape.size() << ", passes " << old.drba);
  REQUIRE(old.shape.size() >= 2);
  CHECK(old.shape[1] == "1-2");
  CHECK(old.drba >= 1);
}

TEST_CASE("gpu stage: Fast without late_fate, the pair still comes out, late", "[app][stage][free]") {
  const Played old = play(false);
  INFO("shape " << old.shape.size() << ", rife " << old.rife << ", span " << old.span);
  REQUIRE(old.shape.size() >= 2);
  CHECK(old.shape.front() == "1");
  CHECK(old.shape[1] == "1-2");  // computed and written after its instant
  CHECK(old.rife >= 1);
}

TEST_CASE("gpu stage: Fast, B's SPAN ahead forces neither a RIFE pass nor a second SPAN",
          "[app][stage][free]") {
  const bool ahead = GENERATE(false, true);
  const bool expired = GENERATE(false, true);
  const bool source_on_grid = GENERATE(false, true);
  INFO("lead " << ahead << ", delay " << expired << ", source on the grid " << source_on_grid);
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.live->set_free(true, source_on_grid ? 20'000 : 6'060, host_now_us());
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.clock = &clock;
  s.late_fate = true;
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.span_early = ahead;
  s.warp_after_span = true;
  rig.start(std::move(s), &clock);
  rig.feed(1, 2);
  REQUIRE(rig.collect(1, false));  // A keeps the only slot
  REQUIRE(logged(rig, "rife_input"));
  // B past the last instant is on the grid either way (free_grid.h): its SPAN goes ahead whenever allowed.
  const bool enqueued = ahead;
  if (enqueued) REQUIRE(logged(rig, "engine span", 2));
  CHECK(rig.backend.count("engine span") == (enqueued ? 2 : 1));
  CHECK(rig.backend.count("engine rife_motion") == 0);

  if (expired) clock.jump(10'000'000);
  rig.release_all();
  if (expired) {
    const auto until = std::chrono::steady_clock::now() + 2s;
    while (!rig.stage->idle() && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(1ms);
    REQUIRE(rig.stage->idle());
    // B comes out alone, late: the SPAN done ahead is not wasted.
    CHECK(pts_of(rig.sink.frames()) == std::vector<std::int64_t>{40'000, 80'000});
    CHECK(rig.backend.count("engine rife_motion") == 0);
  } else {
    // Off the grid's step, B still comes out after the last instant, as the source in its place.
    REQUIRE(rig.collect(source_on_grid ? 3 : 4));
    const std::vector<std::int64_t> pts = source_on_grid
                                              ? std::vector<std::int64_t>{40'000, 60'000, 80'000}
                                              : std::vector<std::int64_t>{40'000, 46'060, 66'060, 80'000};
    CHECK(pts_of(rig.sink.frames()) == pts);
    CHECK(rig.backend.rife_ts() == std::vector<float>{0.5F});
    CHECK(rig.backend.count("engine rife_motion") == 1);
  }
  rig.stage.reset();
  CHECK(rig.backend.count("engine span") == 2);
}

TEST_CASE("gpu stage: Fast, copying a pose always waits for the slot", "[app][stage][free]") {
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.live->set_free(true, 20'000, host_now_us());
  rig.live->set_keep_poses(true);
  rig.backend.offer_ahead(false);
  rig.backend.score(SourceId{1}, SourceId{2}, 0.0, 0);
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, 1);
  s.clock = &clock;
  s.late_fate = true;
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.skip_held = true;
  s.span_early = true;
  s.warp_after_span = true;
  rig.start(std::move(s), &clock);
  rig.feed(1, 3);
  REQUIRE(rig.collect(1, false));
  REQUIRE(logged(rig, "scores_now 2 3"));
  CHECK(rig.backend.count("engine span") == 1);
  CHECK(rig.backend.count("engine rife_motion") == 0);
  REQUIRE(rig.collect(2));
  rig.stage.reset();
  CHECK(pts_of(rig.sink.frames()) == std::vector<std::int64_t>{40'000, 100'000});
  CHECK(rig.backend.count("engine span") == 2);
  CHECK(rig.backend.count("engine rife_motion") == 0);
}

// --- The drawing after a held one ---

namespace {

// 23.976 fps on a 59.94 Hz display without VRR: five vsyncs for two sources, so that the instants of every
// other pair keep the same place.
constexpr std::int64_t kFilmUs = 41'708;
constexpr double kVsyncUs = static_cast<double>(kFilmUs) * 2.0 / 5.0;

enum class Drawing : std::uint8_t { Rife, RifeBeforeSpan, Drba };

// Fast mode on a fixed-rate display, with a vblank at the pts vblank_us. Without any measured pair, the step
// is half a pair: a vblank more than 14.6 ms after the source is then the only instant of a film pair.
UpscaleSetup on_vsyncs(Rig& rig, const MasterClock& clock, std::int64_t vblank_us, Drawing drawing,
                       std::uint32_t slots = 8, double vsync_us = kVsyncUs) {
  const std::int64_t now = host_now_us();
  const ClockSnapshot at = clock.snapshot();
  const std::int64_t period = std::llround(vsync_us);
  rig.live->set_free(true, period, now);
  rig.live->set_vsync(period, 0);
  rig.live->vsync_note(now,
                       core::VblankGrid{.phase_us = static_cast<double>(at.host_us + vblank_us - at.media_us),
                                        .period_us = vsync_us});
  rig.live->set_keep_poses(drawing != Drawing::Drba);
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, slots);
  s.clock = &clock;
  s.rife = nullptr;
  s.skip_held = true;
  s.late_fate = true;
  s.span_early = true;
  s.warp_after_span = drawing != Drawing::RifeBeforeSpan;
  if (drawing == Drawing::Drba) {
    s.distil_drba = &rig.drba_motion;
    s.drba_motion = true;
  } else {
    s.rife_motion = &rig.motion;
  }
  return s;
}

void feed_film(Rig& rig, std::uint32_t first, std::uint32_t last) {
  for (std::uint32_t id = first; id <= last; ++id) {
    REQUIRE(rig.push(test::host_frame(id, kWidth, kHeight, static_cast<std::int64_t>(id) * kFilmUs)));
    rig.release_all();
  }
}

test::FakeClock far_ahead() {
  test::FakeClock clock;
  clock.value = ClockSnapshot{
      .media_us = -10'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  return clock;
}

}  // namespace

TEST_CASE("gpu stage: Fast, a drawing whose pair has no instant from 1/2 on is still shown",
          "[app][stage][free]") {
  const Drawing drawing = GENERATE(Drawing::Rife, Drawing::RifeBeforeSpan, Drawing::Drba);
  // 6 ms: the first instant of the pair falls after 1/2. 18 ms: its only one falls before.
  const std::int64_t phase_us = GENERATE(6'000, 18'000);
  INFO("engine " << static_cast<int>(drawing) << ", vblank " << phase_us << " us after the source");
  Rig rig;
  const test::FakeClock clock = far_ahead();
  for (std::uint32_t id = 1; id < 12; id += 2) rig.backend.score(SourceId{id}, SourceId{id + 1}, 0.0, 0);
  rig.start(on_vsyncs(rig, clock, 2 * kFilmUs + phase_us, drawing), &clock);
  feed_film(rig, 1, 12);
  rig.stage->post(StreamEnd{.epoch = 0});
  REQUIRE(drained(rig));
  rig.stage.reset();

  const std::vector<RingFrame> frames = rig.sink.frames();
  CHECK(shape_of(frames) == std::vector<std::string>{"1", "3", "5", "7", "9", "11"});
  // Each new drawing during its pair, not one source late.
  for (std::size_t k = 1; k < frames.size(); ++k) CHECK(frames[k].pts_us < frames[k].right.value * kFilmUs);
  CHECK(rig.backend.count("engine span") == 6);
  // Neither engine ran, and the copies are what these pairs owed: the card keeps up.
  CHECK(rig.backend.count("engine rife_motion") + rig.backend.count("engine drba_motion") == 0);
  CHECK(rig.live->motion_tally().owed == 5);
  CHECK(rig.live->motion_tally().made >= 5);
}

TEST_CASE("gpu stage: Fast, motion on ones after a held drawing is warped from the drawing before it",
          "[app][stage][free]") {
  const Drawing drawing = GENERATE(Drawing::Rife, Drawing::RifeBeforeSpan, Drawing::Drba);
  INFO("engine " << static_cast<int>(drawing));
  Rig rig;
  const test::FakeClock clock = far_ahead();
  rig.backend.score(SourceId{1}, SourceId{2}, 0.0, 0);  // then 3, 4, 5… each a new drawing
  rig.start(on_vsyncs(rig, clock, 2 * kFilmUs + 18'000, drawing), &clock);
  feed_film(rig, 1, 8);
  rig.stage->post(StreamEnd{.epoch = 0});
  REQUIRE(drained(rig));
  rig.stage.reset();

  const std::vector<RingFrame> frames = rig.sink.frames();
  REQUIRE(frames.size() >= 2);
  CHECK(shape_of(frames)[1] == "3");
  for (const RingFrame& f : frames) CHECK(f.right.value - f.left.value <= 1);
  const auto pairs = rig.backend.warp_pairs();
  REQUIRE_FALSE(pairs.empty());
  for (const auto& [left, right] : pairs) {
    INFO("warp " << left << " " << right);
    // DistilDRBA warps from b first past 1/2.
    CHECK((right == left + 1 || (drawing == Drawing::Drba && left == right + 1)));
  }
}

TEST_CASE("gpu stage: Fast, a drawing never shown is written when the next source holds it",
          "[app][stage][free]") {
  // Pair (1, 2) moves; its only instant passes while it waits for the slot, and 2 is not on the grid. 3
  // repeats 2: the screen still shows 1, so that 3 is written, with a SPAN of the new drawing.
  const Drawing drawing = GENERATE(Drawing::Rife, Drawing::RifeBeforeSpan);
  INFO("engine " << static_cast<int>(drawing));
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.backend.score(SourceId{2}, SourceId{3}, 0.0, 0);
  rig.start(on_vsyncs(rig, clock, kFilmUs + 18'000, drawing, 1), &clock);
  REQUIRE(rig.push(test::host_frame(1, kWidth, kHeight, kFilmUs)));  // not feed_film, which returns the slots
  REQUIRE(rig.collect(1, false));                                    // the only slot is held
  REQUIRE(rig.push(test::host_frame(2, kWidth, kHeight, 2 * kFilmUs)));
  REQUIRE(logged(rig, "rife_input"));
  clock.jump(2 * kFilmUs);
  rig.release_all();
  REQUIRE(drained(rig));
  REQUIRE(shape_of(rig.sink.frames()) == std::vector<std::string>{"1"});

  clock.jump(-1'000'000);
  feed_film(rig, 3, 3);
  REQUIRE(drained(rig));
  rig.stage.reset();
  CHECK(shape_of(rig.sink.frames()) == std::vector<std::string>{"1", "3"});
  CHECK(rig.backend.count("engine span") == 2);
}

// --- The source shown alone ---

TEST_CASE("gpu stage: Fast, the source after a cut lands on a vsync and the next one is served",
          "[app][stage][free]") {
  // Source 3 between two vsyncs, nearer the one before it: the screen shows it there. A whole period: the
  // grid rounds it to the microsecond, which adds up over the seconds this clock is behind.
  constexpr std::int64_t kVsyncPeriodUs = 16'683;
  Rig rig;
  const test::FakeClock clock = far_ahead();
  rig.backend.score(SourceId{2}, SourceId{3}, 0.5, 1000);
  const std::int64_t vblank_us = 3 * kFilmUs - 5'000;
  rig.start(on_vsyncs(rig, clock, vblank_us, Drawing::Rife, 8, kVsyncPeriodUs), &clock);
  feed_film(rig, 1, 4);
  REQUIRE(drained(rig));
  rig.stage.reset();
  const std::vector<RingFrame> frames = rig.sink.frames();
  const auto cut = std::ranges::find_if(frames, [](const RingFrame& f) { return f.right == SourceId{3}; });
  REQUIRE(cut != frames.end());
  REQUIRE(cut + 1 != frames.end());
  CHECK(cut->left == SourceId{3});
  CHECK(std::abs(cut->pts_us - vblank_us) <= 1);
  CHECK(std::abs((cut + 1)->pts_us - cut->pts_us - kVsyncPeriodUs) <= 1);
  // The gap planned before it follows the same grid: no missed frame is counted.
  CHECK((cut + 1)->planned_gap_us == (cut + 1)->pts_us - cut->pts_us);
}

TEST_CASE("gpu stage: Fast, the source after a cut keeps the flash gain of its own image",
          "[app][stage][free]") {
  // Source 3 opens a shot, 5 ms after a vsync or 5 ms before one: it is shown there, off its own pts.
  constexpr std::int64_t kVsyncPeriodUs = 16'683;
  const std::int64_t shift_us = GENERATE(-5'000, 5'000);
  INFO("vsync " << shift_us << " us from the source");
  Rig rig;
  const test::FakeClock clock = far_ahead();
  rig.backend.score(SourceId{2}, SourceId{3}, 0.5, 1000);
  rig.start(on_vsyncs(rig, clock, 3 * kFilmUs + shift_us, Drawing::Rife, 8, kVsyncPeriodUs), &clock);
  feed_film(rig, 1, 4);
  REQUIRE(drained(rig));
  rig.stage.reset();
  const std::vector<RingFrame> frames = rig.sink.frames();
  const auto cut = std::ranges::find_if(frames, [](const RingFrame& f) { return f.right == SourceId{3}; });
  REQUIRE(cut != frames.end());
  REQUIRE(std::abs(cut->pts_us - 3 * kFilmUs - shift_us) <= 1);

  // The image opens the dimmed sequence, or closes it: no gain on the other side of its pts.
  const auto dim = [](std::int64_t source, float gain) {
    return media::FlashDim{.pts_us = source * kFilmUs, .gain = gain};
  };
  const std::vector<media::FlashDim> first{dim(3, 0.05F), dim(4, 0.1F)};
  const std::vector<media::FlashDim> last{dim(2, 0.1F), dim(3, 0.05F)};
  for (const auto& dims : {first, last}) {
    const auto shown = media::dim_in(dims, content_us(*cut));
    REQUIRE(shown);
    CHECK(shown->gain == 0.05F);
  }
  // An interpolated frame has no source of its own: its instant says what it shows.
  for (const RingFrame& f : frames)
    CHECK(content_us(f) == (f.left == f.right ? f.right.value * kFilmUs : f.pts_us));
}

TEST_CASE("gpu stage: Fast, a pose copied ahead of its pts shows its own source", "[app][stage][free]") {
  // Drawings on twos: 3 replaces the drawing that 2 held, written at an instant of the pair (2, 3).
  const Drawing drawing = GENERATE(Drawing::Rife, Drawing::Drba);
  INFO("engine " << static_cast<int>(drawing));
  Rig rig;
  const test::FakeClock clock = far_ahead();
  for (std::uint32_t id = 1; id < 6; id += 2) rig.backend.score(SourceId{id}, SourceId{id + 1}, 0.0, 0);
  rig.start(on_vsyncs(rig, clock, 2 * kFilmUs + 6'000, drawing), &clock);
  feed_film(rig, 1, 6);
  rig.stage->post(StreamEnd{.epoch = 0});
  REQUIRE(drained(rig));
  rig.stage.reset();
  const std::vector<RingFrame> frames = rig.sink.frames();
  REQUIRE(frames.size() >= 2);
  CHECK(frames[1].pts_us < 3 * kFilmUs);
  for (const RingFrame& f : frames) {
    REQUIRE(f.left == f.right);
    CHECK(content_us(f) == f.right.value * kFilmUs);
  }
}

// --- The last drawing of a movement ---

namespace {

enum class After : std::uint8_t { Held, Cut };

constexpr std::uint32_t kLastMoving = 8;

// Sources 1 to 8 move, 9 repeats 8 or opens another shot. vblank_us: a vsync of the display; nothing with
// VRR. service_us: what the card takes per frame, measured before the first pair; 0: no measurement.
std::vector<RingFrame> movement_ends(After after, Drawing drawing, std::int64_t period_us,
                                     std::optional<std::int64_t> vblank_us, std::int64_t service_us) {
  Rig rig;
  const test::FakeClock clock = far_ahead();
  UpscaleSetup s = on_vsyncs(rig, clock, vblank_us.value_or(0), drawing, 8, static_cast<double>(period_us));
  if (!vblank_us) rig.live->set_vsync(0, 0);
  const std::int64_t now = host_now_us();
  if (service_us > 0) {
    rig.live->auto_expect(1'000, 2, 0);
    rig.live->auto_written(1'000, now - 2 * service_us, now - service_us);
    rig.live->auto_written(1'000, now - service_us, now);
  }
  const bool cut = after == After::Cut;
  rig.backend.score(SourceId{kLastMoving}, SourceId{kLastMoving + 1}, cut ? 0.5 : 0.0, cut ? 1000 : 0);
  for (std::uint32_t id = kLastMoving + 1; id < kLastMoving + 4; ++id)
    rig.backend.score(SourceId{id}, SourceId{id + 1}, 0.0, 0);
  rig.start(std::move(s), &clock);
  feed_film(rig, 1, kLastMoving + 4);
  rig.stage->post(StreamEnd{.epoch = 0});
  REQUIRE(drained(rig));
  rig.stage.reset();
  return rig.sink.frames();
}

// The first frame that shows the last drawing of the movement: its source, or the one that repeats it.
const RingFrame* last_drawing(const std::vector<RingFrame>& frames, After after) {
  const auto found = std::ranges::find_if(frames, [&](const RingFrame& f) {
    return f.left == f.right && (f.right == SourceId{kLastMoving} ||
                                 (after == After::Held && f.right == SourceId{kLastMoving + 1}));
  });
  return found == frames.end() ? nullptr : &*found;
}

}  // namespace

TEST_CASE("gpu stage: Fast, the source shown before its pair keeps its own grain and pixel shape",
          "[app][stage][free][grain]") {
  // 8 closes a movement, 9 opens another shot: 8 is written during the pair (8, 9), when 9 is already there.
  bool before_pair = false;
  for (int phase = 0; phase < 8; ++phase) {
    CAPTURE(phase);
    Rig rig;
    const test::FakeClock clock = far_ahead();
    rig.backend.score(SourceId{kLastMoving}, SourceId{kLastMoving + 1}, 0.5, 1000);
    rig.start(on_vsyncs(rig, clock, kLastMoving * kFilmUs + std::int64_t{phase} * 2'000, Drawing::Rife),
              &clock);
    for (std::uint32_t id = 1; id <= kLastMoving + 1; ++id) {
      DecodedFrame frame = test::host_frame(id, kWidth, kHeight, static_cast<std::int64_t>(id) * kFilmUs);
      frame.grain = std::make_shared<Av1Grain>(Av1Grain{.seed = id, .num_y_points = 1});
      frame.sar_num = static_cast<int>(id);
      frame.sar_den = 100;
      const bool pushed = rig.push(std::move(frame));
      REQUIRE(pushed);
      rig.release_all();
    }
    rig.stage->post(StreamEnd{.epoch = 0});
    REQUIRE(drained(rig));
    rig.stage.reset();
    for (const RingFrame& f : rig.sink.frames()) {
      if (f.left != f.right) continue;
      CAPTURE(f.left.value, f.pair.value);
      before_pair = before_pair || (f.left == SourceId{kLastMoving} && f.pts_us > kLastMoving * kFilmUs);
      REQUIRE(f.grain);
      CHECK(f.grain->seed == f.left.value);
      CHECK(f.sample_aspect == f.left.value / 100.0);
    }
  }
  CHECK(before_pair);
}

TEST_CASE("gpu stage: Fast, the last drawing of a movement is shown at the next vsync",
          "[app][stage][free][vsync]") {
  const After after = GENERATE(After::Held, After::Cut);
  const Drawing drawing = GENERATE(Drawing::Rife, Drawing::RifeBeforeSpan, Drawing::Drba);
  // The display period, and a card that keeps up, one that does not, one not measured yet.
  const std::int64_t period_us = GENERATE(16'683, 8'342, 6'944, 6'061);
  const std::int64_t service_us = GENERATE(2'000, 25'000, 0);
  for (int phase = 0; phase < 20; ++phase) {
    INFO("after " << static_cast<int>(after) << ", engine " << static_cast<int>(drawing) << ", display "
                  << period_us << " us, phase " << phase << "/20, a frame takes " << service_us << " us");
    const std::vector<RingFrame> frames =
        movement_ends(after, drawing, period_us, kLastMoving * kFilmUs + phase * period_us / 20, service_us);
    const RingFrame* last = last_drawing(frames, after);
    REQUIRE(last != nullptr);
    // At the latest at the first vsync after its instant. The grid rounds its vsyncs to the microsecond.
    CHECK(last->pts_us < kLastMoving * kFilmUs + period_us + 2);
    // Never two frames at the same vsync, nor one out of order.
    for (std::size_t k = 1; k < frames.size(); ++k)
      CHECK(frames[k].pts_us - frames[k - 1].pts_us >= period_us - 2);
    const auto cut =
        std::ranges::find_if(frames, [](const RingFrame& f) { return f.right == SourceId{kLastMoving + 1}; });
    if (after == After::Cut) {
      REQUIRE(cut != frames.end());
      CHECK(cut->left == cut->right);
      CHECK(std::abs(cut->pts_us - (kLastMoving + 1) * kFilmUs) <= period_us / 2 + 2);
    }
    // Each source shown as is carries its own instant: the subtitles, the shot and the flash gain follow it.
    for (const RingFrame& f : frames)
      if (f.left == f.right) CHECK(content_us(f) == f.right.value * kFilmUs);
  }
}

TEST_CASE("gpu stage: Fast with VRR, the last drawing of a movement is shown within a spacing",
          "[app][stage][free]") {
  const After after = GENERATE(After::Held, After::Cut);
  const std::int64_t service_us = GENERATE(2'000, 9'000, 25'000, 0);
  // The phase of the instants on the last source follows the spacing.
  for (std::int64_t gap_us = 6'000; gap_us <= 17'000; gap_us += 500) {
    INFO("after " << static_cast<int>(after) << ", spacing " << gap_us << " us, a frame takes " << service_us
                  << " us");
    const std::vector<RingFrame> frames =
        movement_ends(after, Drawing::Rife, gap_us, std::nullopt, service_us);
    const RingFrame* last = last_drawing(frames, after);
    REQUIRE(last != nullptr);
    CHECK(last->pts_us < kLastMoving * kFilmUs + gap_us + 2);
  }
}

TEST_CASE("gpu stage: Fast, the last drawing before a cut is left once its instant is past",
          "[app][stage][free]") {
  // Pair (1, 2) moves and has one instant, short of 2; 3 opens a shot. 2 is then due before 3: on time, it is
  // shown; past while it waits for the slot, it is neither written nor upscaled, and 3 follows.
  const Drawing drawing = GENERATE(Drawing::Rife, Drawing::RifeBeforeSpan);
  const bool past = GENERATE(false, true);
  INFO("engine " << static_cast<int>(drawing) << ", past " << past);
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.backend.score(SourceId{2}, SourceId{3}, 0.5, 1000);
  rig.start(on_vsyncs(rig, clock, kFilmUs + 18'000, drawing, 1), &clock);
  REQUIRE(rig.push(test::host_frame(1, kWidth, kHeight, kFilmUs)));  // not feed_film, which returns the slots
  REQUIRE(rig.collect(1, false));
  feed_film(rig, 2, 2);
  REQUIRE(rig.collect(2, false));  // the instant of (1, 2) holds the only slot
  REQUIRE(rig.push(test::host_frame(3, kWidth, kHeight, 3 * kFilmUs)));
  REQUIRE(logged(rig, "scores_now 2 3"));
  const std::size_t spans = rig.backend.count("engine span");
  if (past) clock.jump(3 * kFilmUs - 5'000);
  rig.release_all();
  REQUIRE(drained(rig));
  rig.stage.reset();
  const std::vector<std::string> shown = shape_of(rig.sink.frames());
  CHECK(shown ==
        (past ? std::vector<std::string>{"1", "1-2", "3"} : std::vector<std::string>{"1", "1-2", "2", "3"}));
  // Warps after SPAN, 2 already had its own; otherwise it takes one more.
  const std::size_t more = drawing == Drawing::RifeBeforeSpan && !past ? 2 : 1;
  CHECK(rig.backend.count("engine span") == spans + more);
}

// --- What a pair that loses instants counts for ---

namespace {

// RIFE's motion in Fast mode with VRR, one instant after the other.
UpscaleSetup one_by_one(Rig& rig, const MasterClock& clock, std::int64_t min_gap_us, std::uint32_t slots) {
  rig.live->set_free(true, min_gap_us, host_now_us());
  UpscaleSetup s = rig.setup(true, Factor{.num = 2, .den = 1}, slots);
  s.clock = &clock;
  s.late_fate = true;
  s.rife = nullptr;
  s.rife_motion = &rig.motion;
  s.warp_after_span = true;
  return s;
}

}  // namespace

TEST_CASE("gpu stage: Fast, a late instant does not count as made", "[app][stage][free]") {
  const bool overloaded = GENERATE(false, true);
  INFO("late " << overloaded);
  // Far apart, so that the instants of a pair and its source leave the clock wide margins.
  constexpr std::int64_t kGapUs = 240'000;
  constexpr std::uint32_t kLast = 9;
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.start(one_by_one(rig, clock, 6'060, 1), &clock);
  REQUIRE(rig.push(test::host_frame(1, kWidth, kHeight, kGapUs)));
  REQUIRE(rig.collect(1, false));
  for (std::uint32_t id = 2; id <= kLast; ++id) {
    // The pair is planned on time, then waits for the only slot; its instants pass meanwhile, not its source.
    clock.jump((id - 1) * kGapUs - 1'000'000);
    REQUIRE(rig.push(test::host_frame(id, kWidth, kHeight, id * kGapUs)));
    REQUIRE(logged(rig, "rife_input", id - 1));
    if (overloaded) clock.jump(id * kGapUs - 100'000);
    // Until its source, which keeps the slot for the next pair: only the frames before it return theirs.
    const auto until = std::chrono::steady_clock::now() + 5s;
    std::vector<RingFrame> shown = rig.sink.frames();
    while (shown.back().left != SourceId{id} && std::chrono::steady_clock::now() < until) {
      rig.release_first(shown.size());
      std::this_thread::sleep_for(1ms);
      shown = rig.sink.frames();
    }
    REQUIRE(shown.back().left == SourceId{id});
  }
  rig.stage.reset();
  const MotionTally tally = rig.live->motion_tally();
  const std::size_t warps = rig.backend.warp_pairs().size();
  CHECK(tally.owed == kLast - 1);
  CHECK(tally.made == warps);
  if (overloaded) CHECK(warps == 0);
  if (!overloaded) CHECK(warps >= kLast - 1);
}

TEST_CASE("gpu stage: Fast, a pair that the clock reduces to its source owes its interpolated frame",
          "[app][stage][free]") {
  const bool behind = GENERATE(false, true);
  INFO("behind " << behind);
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  rig.start(one_by_one(rig, clock, 6'060, 8), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1));
  for (std::uint32_t id = 2; id <= 6; ++id) {
    if (behind) clock.jump(id * kPeriodUs - 3'000);  // less than one spacing before the source
    rig.feed(id, id);
    REQUIRE(drained(rig));
  }
  rig.stage.reset();
  const MotionTally tally = rig.live->motion_tally();
  CHECK(tally.owed == 5);
  if (behind) CHECK(tally.made == 0);
  if (!behind) CHECK(tally.made >= 5);
}

TEST_CASE("gpu stage: Fast, a held drawing or a cut that the clock reduces to its source owes nothing",
          "[app][stage][free]") {
  // The card interpolates each new drawing: the pairs in between must not turn interpolation off.
  const bool cut = GENERATE(false, true);
  INFO("cut " << cut);
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  for (std::uint32_t id = 1; id < 6; ++id)
    rig.backend.score(SourceId{id}, SourceId{id + 1}, cut ? 0.5 : 0.0, cut ? 1000 : 0);
  rig.start(one_by_one(rig, clock, 6'060, 8), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1));
  for (std::uint32_t id = 2; id <= 6; ++id) {
    clock.jump(id * kPeriodUs - 3'000);  // less than one spacing before the source
    rig.feed(id, id);
    REQUIRE(drained(rig));
  }
  rig.stage.reset();
  CHECK(rig.live->motion_tally().owed == 0);
}

TEST_CASE("gpu stage: Fast, a pair that the vsyncs reduce to its source owes nothing", "[app][stage][free]") {
  // 30 fps at 50 Hz: five vsyncs for three sources, so that one pair in three only has the vsync that shows
  // its source. The clock is far back: the card is not late, and must not lose interpolation over it.
  Rig rig;
  const test::FakeClock clock = far_ahead();
  rig.start(on_vsyncs(rig, clock, 100'000, Drawing::Rife, 8, 20'000.0), &clock);
  for (std::uint32_t id = 1; id <= 12; ++id) {
    REQUIRE(rig.push(test::host_frame(id, kWidth, kHeight, id * std::int64_t{100'000} / 3)));
    REQUIRE(drained(rig));
  }
  rig.stage.reset();
  std::set<std::uint32_t> interpolated;
  for (const RingFrame& f : rig.sink.frames())
    if (f.left != f.right) interpolated.insert(f.right.value);
  CHECK(interpolated == std::set<std::uint32_t>{3, 4, 6, 7, 9, 10, 12});
  CHECK(rig.live->motion_tally().owed == interpolated.size());
}

TEST_CASE("gpu stage: Fast, a pair that loses its source still measures its interpolated frame",
          "[app][stage][free]") {
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  UpscaleSetup s = one_by_one(rig, clock, 20'000, 1);
  s.warp_after_span = false;  // the only order that leaves a late source: its SPAN is then saved
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));
  rig.feed(2, 2);  // an instant at 1/2, then the source
  rig.release_all();
  REQUIRE(rig.collect(2, false));  // the interpolated frame holds the slot
  const RingFrame made = rig.sink.frames().back();
  REQUIRE(made.left != made.right);
  clock.jump(10'000'000);
  rig.release_all();
  REQUIRE(drained(rig));
  REQUIRE(rig.sink.frames().size() == 2);  // the source is late
  CHECK(rig.live->free_info(made.submitted_us).service_us == 0);
  rig.live->auto_written(made.pair.value, made.submitted_us, made.submitted_us + 15'000);
  CHECK(rig.live->free_info(made.submitted_us).service_us >= 15'000);
}

// --- A chain slower than the video ---

TEST_CASE("gpu stage: Fast, a chain slower than the video still shows its sources", "[app][stage][free]") {
  // Each source reaches the stage just after its pts, long before the next one is due: it is the newest image
  // there is, and nothing else would come to the screen.
  const Drawing drawing = GENERATE(Drawing::Rife, Drawing::RifeBeforeSpan, Drawing::Drba);
  INFO("engine " << static_cast<int>(drawing));
  constexpr std::int64_t kGapUs = 240'000;
  constexpr std::uint32_t kLast = 9;
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = 0, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  UpscaleSetup s = one_by_one(rig, clock, 8'333, 4);
  s.warp_after_span = drawing != Drawing::RifeBeforeSpan;
  if (drawing == Drawing::Drba) {
    s.rife_motion = nullptr;
    s.distil_drba = &rig.drba_motion;
    s.drba_motion = true;
  }
  rig.start(std::move(s), &clock);
  for (std::uint32_t id = 1; id <= kLast; ++id) {
    // DistilDRBA only shows a source once the next one is there.
    clock.jump((drawing == Drawing::Drba ? id - 1 : id) * kGapUs + 20'000);
    REQUIRE(rig.push(test::host_frame(id, kWidth, kHeight, id * kGapUs)));
    REQUIRE(drained(rig));
  }
  rig.stage.reset();
  const std::vector<std::string> shape = shape_of(rig.sink.frames());
  const std::size_t sources = drawing == Drawing::Drba ? kLast - 1 : kLast;
  REQUIRE(shape.size() == sources);
  for (std::size_t k = 0; k < sources; ++k) CHECK(shape[k] == std::to_string(k + 1));
  CHECK(rig.backend.count("engine span") == sources);
}

TEST_CASE("gpu stage: Fast, after an interpolated frame a late source is only left to save its SPAN",
          "[app][stage][free]") {
  const bool after = GENERATE(false, true);
  INFO("warp after SPAN " << after);
  Rig rig;
  MovingClock clock;
  clock.value =
      ClockSnapshot{.media_us = -1'000'000, .host_us = host_now_us(), .rate = 1.0, .epoch = 0, .valid = true};
  UpscaleSetup s = one_by_one(rig, clock, 20'000, 1);
  s.warp_after_span = after;
  rig.start(std::move(s), &clock);
  rig.feed(1, 1);
  REQUIRE(rig.collect(1, false));
  rig.feed(2, 2);  // an instant at 1/2, then the source
  rig.release_all();
  REQUIRE(rig.collect(2, false));  // the interpolated frame holds the slot
  clock.jump(10'000'000);
  rig.release_all();
  REQUIRE(drained(rig));
  rig.stage.reset();
  const std::vector<std::string> shown =
      after ? std::vector<std::string>{"1", "1-2", "2"} : std::vector<std::string>{"1", "1-2"};
  CHECK(shape_of(rig.sink.frames()) == shown);
  // Before SPAN: the first source's and the interpolated frame's. After: one per source, needed anyway.
  CHECK(rig.backend.count("engine span") == 2);
}

}  // namespace kirari::app::play
