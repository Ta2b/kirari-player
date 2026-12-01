// Un transport rigide local, sans toucher la classe globale ni la plaque ; preuves et invalidations.
#include "kernels/ref/scene_secondary.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/scene_camera.h"
using namespace kirari::kernels;
namespace {
constexpr int kWidth = 256, kHeight = 144;
float texture(int x, int y) {
  return 128.F + 35.F * std::sin(.23F * x + .17F * y) + 25.F * std::sin(.053F * x - .113F * y) +
         20.F * std::cos(.47F * x + .37F * y);
}
Plane<std::uint8_t> image(int time, bool deformed = false) {
  Plane<std::uint8_t> out(kWidth, kHeight);
  for (int y = 0; y < kHeight; ++y)
    for (int x = 0; x < kWidth; ++x) {
      float v = texture(x, y);
      if (x >= 64 + 3 * time && x < 192 + 3 * time && y >= 32 && y < 128)
        v = texture(x - 3 * time, y) + 15.F * std::sin(y * .31F);
      if (deformed && x >= 112 && x < 144 && y >= 64 && y < 96) v = 255.F - v;
      out.at(x, y) = static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.F, 255.F)));
    }
  return out;
}
SceneFlowTiles tiles_of(int time, const Plane<std::uint8_t>& a, const Plane<std::uint8_t>& b) {
  Plane<ref::FlowVector> flow(scene_flow_cells(kWidth), scene_flow_cells(kHeight));
  Plane<std::uint8_t> cost(flow.width, flow.height, 10);
  for (int y = 0; y < flow.height; ++y)
    for (int x = 0; x < flow.width; ++x)
      if (x * 4 + 2 >= 64 + 3 * time && x * 4 + 2 < 192 + 3 * time && y * 4 + 2 >= 32 && y * 4 + 2 < 128)
        flow.at(x, y).x = 96;
  const auto t = ref::scene_tile_sums(a, b, flow, cost, 2);
  REQUIRE(t);
  return *t;
}
ref::SceneSecondaryCandidate known(const SceneFlowTiles& tiles) {
  ref::SceneSecondaryCandidate c;
  c.flow_width = kWidth;
  c.flow_height = kHeight;
  c.divisor = 2;
  c.request.model = {3, 0, 0, 0, 0, 0};
  c.request.decor.assign(tiles.tiles.size(), 0);
  for (int y = 3; y < 7; ++y)
    for (int x = 5; x < 11; ++x) c.request.decor[static_cast<std::size_t>(y * tiles.cols + x)] = 1;
  return c;
}
}  // namespace
TEST_CASE("preuve du transport rigide secondaire", "[scene_flow][scene_secondary]") {
  const auto a = image(0), b = image(1), c = image(2);
  const auto first = tiles_of(0, a, b), second = tiles_of(1, b, c);
  ref::SceneSecondaryHistory history;
  SECTION("mesure indépendante, deux paires et repère travail") {
    auto candidate = known(first);
    const auto measure = ref::scene_camera_refine(a, b, candidate.request);
    REQUIRE(measure);
    CHECK_FALSE(ref::scene_secondary_verify(first, candidate, *measure, history));
    REQUIRE(history.camera.refined);
    auto primary = ref::scene_camera_of(second);
    const auto request = ref::scene_camera_request(primary);
    REQUIRE(request);
    const auto refined = ref::scene_camera_refine(b, c, *request);
    REQUIRE(refined);
    ref::scene_camera_apply(primary, *refined);
    ref::SceneHistory global_history;
    const auto global = ref::scene_motion_of(second, global_history, primary);
    const auto next = ref::scene_secondary_request(second, primary, global, history);
    REQUIRE(next);
    CHECK(next->tracked);
    const auto own = ref::scene_camera_refine(b, c, next->request);
    REQUIRE(own);
    const auto plane = ref::scene_secondary_verify(second, *next, *own, history);
    REQUIRE(plane);
    CHECK(std::abs(plane->camera[0] - 6.) < .1);
    CHECK(plane->residual < .1F);
    CHECK(plane->decor.size() == second.tiles.size());
    CHECK(plane->decor[5 * second.cols + 8] != 0);
    CHECK(plane->decor[0] == 0);  // Le fond tenu ne suit pas les trois pixels de l'objet.
  }
  SECTION("les résidus image sèment un candidat sans reprendre les alias NVOF") {
    auto primary = ref::scene_camera_of(first);
    const auto request = ref::scene_camera_request(primary);
    REQUIRE(request);
    const auto refined = ref::scene_camera_refine(a, b, *request);
    REQUIRE(refined);
    ref::scene_camera_apply(primary, *refined);
    ref::SceneHistory gh;
    const auto global = ref::scene_motion_of(first, gh, primary);
    const auto candidate = ref::scene_secondary_request(first, primary, global, history);
    REQUIRE(candidate);
    CHECK_FALSE(candidate->tracked);
  }
  SECTION("une déformation locale ne fait pas partie du masque vérifié") {
    const auto seed = known(first);
    const auto measure = ref::scene_camera_refine(a, b, seed.request);
    REQUIRE(measure);
    CHECK_FALSE(ref::scene_secondary_verify(first, seed, *measure, history));
    const auto changed = image(2, true);
    const auto tiles = tiles_of(1, b, changed);
    auto next = known(tiles);
    next.tracked = true;
    const auto own = ref::scene_camera_refine(b, changed, next.request);
    REQUIRE(own);
    const auto plane = ref::scene_secondary_verify(tiles, next, *own, history);
    // Une déformation peut faire refuser le plan entier ; si un plan subsiste, aucun pixel de son cœur.
    CHECK_FALSE((plane && plane->decor[4 * tiles.cols + 7] != 0));
    CHECK_FALSE((plane && plane->decor[5 * tiles.cols + 8] != 0));
  }
  SECTION("coupes, fondus, forme incompatible et preuve absente vident l'historique") {
    ref::SceneCamera primary;
    primary.fit = true;
    primary.refined = true;
    primary.checks.resize(first.tiles.size());
    SceneMotion global;
    global.cols = first.cols;
    global.rows = first.rows;
    for (int reason = 0; reason < 4; ++reason) {
      const auto seed = known(first);
      const auto m = ref::scene_camera_refine(a, b, seed.request);
      REQUIRE(m);
      CHECK_FALSE(ref::scene_secondary_verify(first, seed, *m, history));
      REQUIRE(history.camera.refined);
      auto t = first;
      auto g = global;
      auto p = primary;
      if (reason == 0) g.cut_likely = true;
      if (reason == 1) g.fade = true;
      if (reason == 2) t.flow_width -= 1;
      if (reason == 3) p.refined = false;
      CHECK_FALSE(ref::scene_secondary_request(t, p, g, history));
      CHECK_FALSE(history.camera.refined);
    }
  }
}
