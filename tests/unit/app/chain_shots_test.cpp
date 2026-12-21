#include "app/play/live/chain_shots.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {

TEST_CASE("Pre-analysis: no shots to read for an HDR source without native grade, limiter or interpolation",
          "[app][shots]") {
  PlaySettings settings;
  settings.grade = true;
  settings.hdr_native = false;
  settings.flash_guard = false;
  settings.rife_factor = 0;
  ShotWork work;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{.source_hdr = true});
  CHECK(work.current.probe == nullptr);
  CHECK(work.current.timeline == nullptr);
}

TEST_CASE("Pre-analysis: nothing without grade, limiter or interpolation", "[app][shots]") {
  PlaySettings settings;
  settings.grade = false;
  settings.flash_guard = false;
  settings.rife_factor = 0;
  ShotWork work;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{});
  CHECK(work.current.probe == nullptr);
  CHECK(work.current.timeline == nullptr);
}

// Interpolation always takes its cuts from the shots (--no-shot-cuts is removed, docs/interpolation.md): a
// player's ShotWork starts the analysis for it alone.
TEST_CASE("Pre-analysis: without grade, it starts when interpolation reads the shot cuts (A42-09)",
          "[app][shots]") {
  PlaySettings settings;
  settings.grade = false;
  settings.flash_guard = false;
  settings.rife_factor = 2;
  ShotWork work;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{.source_hdr = true});
  REQUIRE(work.current.probe != nullptr);  // it will fail on this file, without disturbing playback
  CHECK(work.current.timeline != nullptr);
  // Neither grade nor interpolation: it stops.
  settings.rife_factor = 0;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{.source_hdr = true});
  CHECK(work.current.probe == nullptr);
}

// The flash limiter applies to every source and every output (docs/flash-limiter.md): the analysis starts.
TEST_CASE("Pre-analysis: the limiter starts it everywhere", "[app][shots]") {
  PlaySettings settings;
  settings.grade = false;
  settings.flash_guard = true;
  ShotWork hdr_source;
  open_shots(hdr_source, "nonexistent.mkv", settings, 0, ShotOutput{.source_hdr = true, .hdr_output = true});
  CHECK(hdr_source.current.probe != nullptr);
}

// In HDR output, the grade drops per-shot exposure and the headroom by scene; it only reads dangerous flashes
// from the shots. Without the limiter or interpolation, the second decode of the whole file does not start.
TEST_CASE("Pre-analysis: with HDR output, only with the flash limiter", "[app][shots]") {
  PlaySettings settings;
  settings.grade = true;
  settings.hdr_native = true;
  settings.flash_guard = false;
  settings.rife_factor = 0;
  ShotWork work;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{.hdr_output = true});
  CHECK(work.current.probe == nullptr);
  settings.flash_guard = true;
  open_shots(work, "nonexistent.mkv", settings, 0, ShotOutput{.hdr_output = true});
  CHECK(work.current.probe != nullptr);
  // In SDR output, the curve follows the shot: the analysis starts without the limiter.
  settings.flash_guard = false;
  ShotWork sdr;
  open_shots(sdr, "nonexistent.mkv", settings, 0, ShotOutput{.hdr_output = false});
  CHECK(sdr.current.probe != nullptr);
}

// At an analysis's resume point (a seek, a resume), the next shot starts without a real cut where the
// followed shot ended. Before, each new shot number was a cut: the light jumped in the middle of a real shot.
TEST_CASE("Grade: a shot cut at the analysis's resume point is not a cut", "[app][shots]") {
  const ShotScene resumed{.start_us = 5'000'000, .end_us = 9'000'000, .cut_before = false, .planned = true};
  CHECK(continues_shot(resumed, 5'000'000));
  CHECK(continues_shot(resumed, 4'960'000));  // the resume frame lands within 0.1 s
  // A real cut, a shot far from the previous one, nothing followed before, a scene seen at ingestion: cuts.
  ShotScene cut = resumed;
  cut.cut_before = true;
  CHECK_FALSE(continues_shot(cut, 5'000'000));
  CHECK_FALSE(continues_shot(resumed, 3'000'000));
  CHECK_FALSE(continues_shot(resumed, -1));
  ShotScene live = resumed;
  live.planned = false;
  CHECK_FALSE(continues_shot(live, 5'000'000));
}

}  // namespace kirari::app::play

namespace kirari::app::play {

// A shot only enters the timeline at its end, its flash gains as they come: the gains of a shot still open
// were ignored for the ingestion's, without lead and without red (F30-03).
TEST_CASE("Flashes: the gains of a shot still open are used", "[app][shots]") {
  media::ShotTimeline timeline;
  const media::FlashDim pre{.pts_us = 0, .w = 1, .h = 1, .gains = {0.3F}};
  timeline.add_dims(std::span(&pre, 1));
  const auto chosen = chosen_dim(&timeline, 0, std::nullopt);
  REQUIRE(chosen);
  CHECK(chosen->gains.at(0) == Catch::Approx(0.3F));
  // With the ingestion's gains too: the lower of the two.
  const media::FlashDim live{.pts_us = 0, .w = 1, .h = 1, .gains = {0.6F}};
  CHECK(chosen_dim(&timeline, 0, live)->gains.at(0) == Catch::Approx(0.3F));
  // No timeline for this video: the ingestion.
  CHECK(chosen_dim(nullptr, 0, live)->gains.at(0) == Catch::Approx(0.6F));
}

}  // namespace kirari::app::play
