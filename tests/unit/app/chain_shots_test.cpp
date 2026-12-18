#include "app/play/live/chain_shots.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {

TEST_CASE("Pré-analyse : aucun plan à lire pour une source HDR sans grade natif ni limiteur",
          "[app][shots]") {
  PlaySettings settings;
  settings.grade = true;
  settings.hdr_native = false;
  settings.flash_guard = false;
  ShotWork work;
  open_shots(work, "inexistant.mkv", settings, 0, ShotOutput{.source_hdr = true});
  CHECK(work.current.probe == nullptr);
  CHECK(work.current.timeline == nullptr);
}

TEST_CASE("Pré-analyse : rien sans grade ni limiteur", "[app][shots]") {
  PlaySettings settings;
  settings.grade = false;
  settings.flash_guard = false;
  ShotWork work;
  open_shots(work, "inexistant.mkv", settings, 0, ShotOutput{});
  CHECK(work.current.probe == nullptr);
  CHECK(work.current.timeline == nullptr);
}

TEST_CASE("Pré-analyse : sans grade, elle part quand l'interpolation lit les coupes des plans (A42-09)",
          "[app][shots]") {
  PlaySettings settings;
  settings.grade = false;
  settings.flash_guard = false;
  settings.rife_factor = 2;
  ShotWork work;
  work.shot_cuts = true;
  open_shots(work, "inexistant.mkv", settings, 0, ShotOutput{.source_hdr = true});
  REQUIRE(work.current.probe != nullptr);  // it will fail on this file, without disturbing playback
  CHECK(work.current.timeline != nullptr);
  // Neither grade nor interpolation: it stops.
  settings.rife_factor = 0;
  open_shots(work, "inexistant.mkv", settings, 0, ShotOutput{.source_hdr = true});
  CHECK(work.current.probe == nullptr);
}

// The flash limiter applies to every source and every output (docs/flash-limiter.md): the analysis starts.
TEST_CASE("Pré-analyse : le limiteur la lance partout", "[app][shots]") {
  PlaySettings settings;
  settings.grade = false;
  settings.flash_guard = true;
  ShotWork hdr_source;
  open_shots(hdr_source, "inexistant.mkv", settings, 0, ShotOutput{.source_hdr = true, .hdr_output = true});
  CHECK(hdr_source.current.probe != nullptr);
}

// In HDR output, the grade drops per-shot exposure and the headroom by scene; it only reads dangerous flashes
// from the shots. Without the limiter, the second decode of the whole file does not start.
TEST_CASE("Pré-analyse : en sortie HDR, seulement avec le limiteur de flashs", "[app][shots]") {
  PlaySettings settings;
  settings.grade = true;
  settings.hdr_native = true;
  settings.flash_guard = false;
  ShotWork work;
  open_shots(work, "inexistant.mkv", settings, 0, ShotOutput{.hdr_output = true});
  CHECK(work.current.probe == nullptr);
  settings.flash_guard = true;
  open_shots(work, "inexistant.mkv", settings, 0, ShotOutput{.hdr_output = true});
  CHECK(work.current.probe != nullptr);
  // In SDR output, the curve follows the shot: the analysis starts without the limiter.
  settings.flash_guard = false;
  ShotWork sdr;
  open_shots(sdr, "inexistant.mkv", settings, 0, ShotOutput{.hdr_output = false});
  CHECK(sdr.current.probe != nullptr);
}

// At an analysis's resume point (a seek, a resume), the next shot starts without a real cut where the
// followed shot ended. Before, each new shot number was a cut: the light jumped in the middle of a real shot.
TEST_CASE("Grade : un plan coupé au point de reprise de l'analyse n'est pas une coupe", "[app][shots]") {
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
