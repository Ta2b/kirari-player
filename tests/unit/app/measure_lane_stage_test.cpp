// L'essai --measure-lane sur le banc sans GPU (stage_rig.h) : à une seule voie, les mesures de la paire que
// l'hôte relit passent sur la voie de mesure, tout le reste sur Upscale, et l'étage rend les mêmes images
// que sans l'essai. RIFE ×3 (mesures en avance), puis SPAN seul sur un dessin tenu (mesure contre l'ancre).
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "chain/run/upscale_stage.h"
#include "stage_rig.h"
#include "upscale_rig.h"

namespace kirari::app::play {
namespace {

using namespace upscale_test;

struct Played {
  std::vector<std::string> shapes;
  std::size_t measures = 0;  // scores_start et scores_now, sur la voie de mesure
};

// Range chaque travail du journal : une mesure relue par l'hôte sur la voie de mesure, le reste sur Upscale.
std::size_t check_lanes(const std::vector<std::string>& laned, bool measure_lane) {
  std::size_t measures = 0;
  for (const std::string& line : laned) {
    const std::size_t space = line.find(' ');
    const std::string_view lane = std::string_view(line).substr(0, space);
    const std::string_view work = std::string_view(line).substr(space + 1);
    INFO(line);
    if (work.starts_with("scores_start") || work.starts_with("scores_now")) {
      CHECK(lane == (measure_lane ? "measure" : "upscale"));
      ++measures;
    } else if (!work.starts_with("alloc")) {
      CHECK(lane == "upscale");
    }
  }
  return measures;
}

Played play_rife(bool measure_lane) {
  Rig rig;
  rig.backend.offer_lanes(3);  // le backend en a plusieurs, l'étage n'en prend qu'une
  UpscaleSetup s = rig.setup(true, Factor{.num = 3, .den = 1});
  s.one_lane = true;
  s.measure_lane = measure_lane;
  rig.start(std::move(s));
  rig.feed(1, 3);
  REQUIRE(rig.collect(7));
  rig.stage.reset();
  return {.shapes = shape_of(rig.sink.frames()), .measures = check_lanes(rig.backend.laned(), measure_lane)};
}

// SPAN seul : 2 à 5 tiennent le dessin de 1, mesurés contre l'ancre.
Played play_held(bool measure_lane) {
  Rig rig;
  rig.backend.offer_lanes(3);
  for (std::uint32_t k = 2; k <= 5; ++k) {
    rig.backend.score(SourceId{1}, SourceId{k}, 0.0, 10);
    rig.backend.score(SourceId{k - 1}, SourceId{k}, 0.0, 10);
  }
  UpscaleSetup s = rig.setup(false);
  s.one_lane = true;
  s.measure_lane = measure_lane;
  rig.start(std::move(s));
  rig.feed(1, 5);
  REQUIRE(rig.collect(5));
  rig.stage.reset();
  CHECK(rig.backend.count("engine span") == 1);  // 2 à 5 reprennent celui de 1
  return {.shapes = shape_of(rig.sink.frames()), .measures = check_lanes(rig.backend.laned(), measure_lane)};
}

}  // namespace

TEST_CASE("Étage gpu : --measure-lane, les mesures relues sur leur voie, les mêmes images", "[app][stage]") {
  SECTION("RIFE ×3") {
    const Played plain = play_rife(false);
    const Played measured = play_rife(true);
    CHECK(measured.shapes == plain.shapes);
    CHECK(measured.measures > 0);
  }
  SECTION("SPAN seul, dessin tenu") {
    const Played plain = play_held(false);
    const Played measured = play_held(true);
    CHECK(measured.shapes == plain.shapes);
    CHECK(measured.measures > 0);
  }
}

}  // namespace kirari::app::play
