// La carte de la scène (kernels/spec/scene_flow.h) sur des flux synthétiques : caméra seule, dessin qui
// bouge sur un décor qui défile, aplat, coupe, fondu, image tenue, et le lissage des classes d'une paire à
// l'autre (animation en deux comprise, effet tenu sur une image fixe).
// Un seul cas, comme le veut la consigne des tests groupés.
#include "kernels/ref/scene_flow.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

using namespace kirari::kernels;
using Catch::Matchers::WithinAbs;

namespace {

constexpr int kWidth = 256;  // image du flux : 64 × 36 vecteurs, 16 × 9 tuiles
constexpr int kHeight = 144;
constexpr int kDivisor = 2;  // travail 512 × 288

std::uint8_t texture(int x, int y) {
  return static_cast<std::uint8_t>(20 + (x * 37 + y * 91 + (x * y) % 23 * 7) % 200);
}

Plane<std::uint8_t> textured(int shift_x = 0, int shift_y = 0) {
  Plane<std::uint8_t> p(kWidth, kHeight);
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) p.at(x, y) = texture(x - shift_x, y - shift_y);
  }
  return p;
}

struct Pair {
  Plane<std::uint8_t> a = textured();
  Plane<std::uint8_t> b = textured();
  Plane<ref::FlowVector> flow{scene_flow_cells(kWidth), scene_flow_cells(kHeight)};
  Plane<std::uint8_t> cost{scene_flow_cells(kWidth), scene_flow_cells(kHeight), 20};

  // Le flux en pixels du flux, sur les vecteurs [x0, x1) × [y0, y1).
  void move(float dx, float dy, int x0 = 0, int y0 = 0, int x1 = 1 << 20, int y1 = 1 << 20) {
    for (int j = y0; j < std::min(y1, flow.height); ++j) {
      for (int i = x0; i < std::min(x1, flow.width); ++i) {
        flow.at(i, j) = {.x = static_cast<std::int16_t>(dx * 32.0F),
                         .y = static_cast<std::int16_t>(dy * 32.0F)};
      }
    }
  }

  // Vecteurs [x0, x1) × [y0, y1) sans correspondance, et leurs pixels changés dans b (un effet).
  void unmatch(int x0, int y0, int x1, int y1) {
    for (int j = y0; j < y1; ++j) {
      for (int i = x0; i < x1; ++i) cost.at(i, j) = 250;
    }
    for (int y = y0 * kSceneFlowGrid; y < y1 * kSceneFlowGrid; ++y) {
      for (int x = x0 * kSceneFlowGrid; x < x1 * kSceneFlowGrid; ++x)
        b.at(x, y) = static_cast<std::uint8_t>(255 - b.at(x, y));
    }
  }

  SceneMotion map(ref::SceneHistory& history) const {
    const auto tiles = ref::scene_tile_sums(a, b, flow, cost, kDivisor);
    REQUIRE(tiles);
    return ref::scene_motion_of(*tiles, history);
  }
};

int count(const SceneMotion& m, SceneClass kind) {
  int n = 0;
  for (const SceneTile& t : m.tiles) n += t.kind == kind ? 1 : 0;
  return n;
}

}  // namespace

TEST_CASE("carte de la scène sur des flux synthétiques", "[scene_flow]") {
  ref::SceneHistory history;

  SECTION("la luma du flux et la grille") {
    RgbImage rgb(kWidth * kDivisor, kHeight * kDivisor, 0.5F);
    const auto luma = ref::scene_luma(rgb, kDivisor);
    REQUIRE(luma);
    CHECK(luma->width == kWidth);
    CHECK(luma->height == kHeight);
    CHECK(luma->at(10, 10) == 128);
    CHECK_FALSE(ref::scene_luma(RgbImage(60, 60, 0.0F), 2));
    CHECK(scene_flow_divisor(1080) == 2);
    CHECK(scene_flow_divisor(720) == 1);
    CHECK(scene_flow_divisor(2160) == 3);
    const auto tiles = ref::scene_tile_sums(textured(), textured(), Pair{}.flow, Pair{}.cost, kDivisor);
    REQUIRE(tiles);
    CHECK(tiles->cols == 16);
    CHECK(tiles->rows == 9);
    CHECK(tiles->tiles[0].cells == 16.0F);
    CHECK(tiles->tiles[0].pixels == 256.0F);
  }

  SECTION("image tenue : rien ne bouge") {
    const Pair pair;
    const SceneMotion m = pair.map(history);
    CHECK(m.camera_fit);
    CHECK(m.background_held);
    CHECK(m.drawing_held);
    CHECK_FALSE(m.cut_likely);
    CHECK_FALSE(m.fade);
    CHECK(m.tile_px == 32);
    for (const SceneTile& t : m.tiles) CHECK_FALSE(t.changed);
  }

  SECTION("panoramique : la caméra seule, en pixels de travail") {
    Pair pair;
    pair.b = textured(3, -1);
    pair.move(3.0F, -1.0F);
    const SceneMotion m = pair.map(history);
    REQUIRE(m.camera_fit);
    CHECK_THAT(m.camera[0], WithinAbs(6.0, 1e-3));
    CHECK_THAT(m.camera[3], WithinAbs(-2.0, 1e-3));
    CHECK_THAT(m.camera[1], WithinAbs(1.0, 1e-6));
    CHECK_THAT(m.camera[5], WithinAbs(1.0, 1e-6));
    CHECK(m.residual < 0.01);
    CHECK_FALSE(m.background_held);
    CHECK(m.drawing_held);  // le dessin suit la caméra
    CHECK(count(m, SceneClass::Background) == static_cast<int>(m.tiles.size()));
    CHECK_THAT(m.at(5, 5).dx, WithinAbs(6.0, 1e-3));
    CHECK(m.at(5, 5).changed);
  }

  SECTION("un décor vérifié sous caméra reste décor malgré un appariement ambigu") {
    Pair pair;
    pair.b = textured(3, -1);
    pair.move(3.0F, -1.0F);
    // Un motif répétitif peut coûter à NVOF sans changer après la vraie caméra.
    for (int y = 8; y < 20; ++y)
      for (int x = 16; x < 32; ++x) pair.cost.at(x, y) = 250;
    const auto tiles = ref::scene_tile_sums(pair.a, pair.b, pair.flow, pair.cost, kDivisor);
    REQUIRE(tiles);
    ref::SceneCamera camera = ref::scene_camera_of(*tiles);
    REQUIRE(camera.fit);
    camera.refined = true;
    camera.checks.resize(tiles->tiles.size());
    for (auto& check : camera.checks) check.pixels = 256.0F;
    const SceneMotion decor = ref::scene_motion_of(*tiles, history, camera);
    CHECK(decor.at(5, 3).kind == SceneClass::Background);
    CHECK(decor.at(5, 3).confidence >= 0.5F);
    // Une mesure absente ou trop peu couverte ne certifie pas le décor.
    for (const float cover : {0.0F, 1.0F}) {
      history.clear();
      camera.checks[3 * tiles->cols + 5].pixels = cover;
      CHECK(ref::scene_motion_of(*tiles, history, camera).at(5, 3).kind != SceneClass::Background);
    }
    // Des pixels qui bougent gardent le traitement prudent des non-appariés.
    history.clear();
    auto& check = camera.checks[3 * tiles->cols + 5];
    check.pixels = 256.0F;
    check.moving = 0.5F;
    CHECK(ref::scene_motion_of(*tiles, history, camera).at(5, 3).kind != SceneClass::Background);
  }

  SECTION("un dessin qui bouge sur le décor qui défile") {
    Pair pair;
    pair.b = textured(2, 0);
    pair.move(2.0F, 0.0F);
    pair.move(10.0F, 5.0F, 16, 8, 32, 20);  // tuiles 4 à 7, 2 à 4
    const SceneMotion m = pair.map(history);
    REQUIRE(m.camera_fit);
    CHECK_THAT(m.camera[0], WithinAbs(4.0, 1e-3));
    CHECK(m.at(5, 3).kind == SceneClass::Drawing);
    CHECK(m.at(0, 0).kind == SceneClass::Background);
    CHECK(m.at(12, 7).kind == SceneClass::Background);
    CHECK(count(m, SceneClass::Drawing) == 12);
    CHECK_FALSE(m.drawing_held);
  }

  SECTION("un effet sur un dessin tenu : ce n'est pas tenu") {
    Pair pair;
    pair.unmatch(16, 8, 32, 20);  // tuiles 4 à 7, 2 à 4
    const SceneMotion m = pair.map(history);
    REQUIRE(m.camera_fit);
    CHECK(m.background_held);
    CHECK(m.at(5, 3).kind == SceneClass::Effect);
    CHECK_FALSE(m.cut_likely);
    CHECK_FALSE(m.drawing_held);
  }

  SECTION("la preuve HDR suit l'éclaircie actuelle, pas l'historique de classe ni le delta brut") {
    const Pair pair;
    const auto tiles = ref::scene_tile_sums(pair.a, pair.b, pair.flow, pair.cost, kDivisor);
    REQUIRE(tiles);
    ref::SceneCamera camera = ref::scene_camera_of(*tiles);
    REQUIRE(camera.fit);
    camera.refined = true;
    camera.check = 0.0;
    camera.check_tiles = 10;
    camera.checks.resize(tiles->tiles.size());
    for (auto& check : camera.checks) check.pixels = 256.0F;
    const std::size_t target = 3U * static_cast<std::size_t>(tiles->cols) + 5U;
    auto& check = camera.checks[target];
    check.moving = 0.5F;
    check.brighter = 0.5F;
    check.error = 20.0F;
    check.settled = 20.0F;
    std::vector<std::uint8_t> proof;
    const auto pulse = ref::scene_motion_of(*tiles, history, camera, &proof);
    REQUIRE_FALSE(pulse.cut_likely);
    REQUIRE(pulse.at(5, 3).kind == SceneClass::Effect);
    CHECK(pulse.at(5, 3).shift == 0.0F);  // la preuve vient de la mesure recalée, pas du delta brut
    REQUIRE(proof.size() == tiles->tiles.size());
    CHECK(proof[target] == 1U);
    // Extinction : une lumière qui s'assombrit est toujours un effet, mais pas une preuve de guide en b.
    check.brighter = 0.0F;
    const auto dark = ref::scene_motion_of(*tiles, history, camera, &proof);
    CHECK(dark.at(5, 3).kind == SceneClass::Effect);
    CHECK(proof[target] == 0U);
    check.moving = 0.0F;
    const auto idle = ref::scene_motion_of(*tiles, history, camera, &proof);
    CHECK(idle.at(5, 3).kind == SceneClass::Effect);  // l'historique retient encore cette classe
    CHECK(proof[target] == 0U);
    // Dans le doute sur la géométrie ou la mesure, pas de supplément.
    check.brighter = 0.5F;
    check.moving = 0.5F;
    camera.refined = false;
    ref::scene_motion_of(*tiles, history, camera, &proof);
    CHECK(proof[target] == 0U);
    camera.refined = true;
    check.pixels = 1.0F;
    ref::scene_motion_of(*tiles, history, camera, &proof);
    CHECK(proof[target] == 0U);
    check.pixels = 256.0F;
    camera.check = 1.0;
    ref::scene_motion_of(*tiles, history, camera, &proof);
    CHECK(proof[target] == 0U);
    camera.check = 0.0;
    camera.check_tiles = 0;
    ref::scene_motion_of(*tiles, history, camera, &proof);
    CHECK(proof[target] == 0U);
  }

  SECTION("une éclaircie après caméra mobile admissible est ramenée sur b, sinon rien") {
    for (const int dx : {3, 12}) {
      Pair pair;
      pair.b = textured(dx, 0);
      pair.move(static_cast<float>(dx), 0.0F);
      const auto tiles = ref::scene_tile_sums(pair.a, pair.b, pair.flow, pair.cost, kDivisor);
      REQUIRE(tiles);
      ref::SceneCamera camera = ref::scene_camera_of(*tiles);
      REQUIRE(camera.fit);
      camera.refined = true;
      camera.check = 0.0;
      camera.check_tiles = 10;
      camera.checks.resize(tiles->tiles.size());
      for (auto& check : camera.checks) check.pixels = 256.0F;
      const std::size_t target = 3U * static_cast<std::size_t>(tiles->cols) + 5U;
      auto& check = camera.checks[target];
      check.moving = check.brighter = 0.5F;
      check.error = check.settled = 20.0F;
      std::vector<std::uint8_t> proof;
      history.clear();
      const auto light = ref::scene_motion_of(*tiles, history, camera, &proof);
      REQUIRE_FALSE(light.cut_likely);
      REQUIRE(light.camera_refined);
      CHECK_FALSE(light.background_held);
      CHECK(light.at(5, 3).kind == SceneClass::Effect);
      REQUIRE(proof.size() == tiles->tiles.size());
      CHECK(proof[target] == (dx == 3 ? 1U : 0U));
      CHECK(std::ranges::count(proof, 1U) == (dx == 3 ? 1 : 0));
    }
  }

  SECTION("sans caméra ajustée (aplat), ce qui bouge n'est pas tenu") {
    Pair pair;
    for (std::uint8_t& v : pair.a.data) v = 128;
    pair.b = pair.a;
    const SceneMotion still = pair.map(history);
    CHECK_FALSE(still.camera_fit);
    CHECK(still.drawing_held);  // rien n'a changé
    pair.move(3.0F, 0.0F, 16, 8, 32, 20);
    const SceneMotion moved = pair.map(history);
    CHECK_FALSE(moved.camera_fit);
    CHECK(moved.at(5, 3).changed);
    CHECK_FALSE(moved.drawing_held);
  }

  SECTION("coupe : rien ne correspond") {
    Pair pair;
    for (std::uint8_t& v : pair.b.data) v = static_cast<std::uint8_t>(255 - v);
    for (std::uint8_t& c : pair.cost.data) c = 250;
    history.cols = 16;  // une coupe vide l'historique
    const SceneMotion m = pair.map(history);
    CHECK(m.cut_likely);
    CHECK_FALSE(m.fade);
    CHECK_FALSE(m.camera_fit);
    CHECK_FALSE(m.drawing_held);
    CHECK(history.cols == 0);
    // La paire qui enjambe la coupe ne dit rien des deux plans : ni effet ni dessin.
    CHECK(count(m, SceneClass::Uncertain) == static_cast<int>(m.tiles.size()));
    for (const SceneTile& t : m.tiles) CHECK(t.changed);
  }

  SECTION("un saut de luminosité sur une seule paire est une coupe, pas un fondu") {
    Pair pair;  // vecteurs qui correspondent : seul le saut le dit
    for (std::uint8_t& v : pair.b.data) v = static_cast<std::uint8_t>(std::max(0, v - 50));
    history.cols = 16;
    const SceneMotion m = pair.map(history);
    CHECK(m.cut_likely);
    CHECK_FALSE(m.fade);
    CHECK_FALSE(m.camera_fit);
    CHECK(history.cols == 0);
    CHECK(count(m, SceneClass::Uncertain) == static_cast<int>(m.tiles.size()));
    SceneMotion marked = Pair{}.map(history);  // une coupe dite par le lecteur
    REQUIRE(marked.camera_fit);
    marked.secondary_decor = SceneDecorPlane{};
    ref::mark_cut(marked);
    CHECK_FALSE(marked.secondary_decor);
    CHECK(marked.cut_likely);
    CHECK_FALSE(marked.camera_fit);
    CHECK_FALSE(marked.drawing_held);
    CHECK(count(marked, SceneClass::Uncertain) == static_cast<int>(marked.tiles.size()));
  }

  SECTION("fondu : la luminosité glisse partout, ce n'est pas une coupe") {
    Pair pair;
    for (std::uint8_t& v : pair.b.data) v = static_cast<std::uint8_t>(v + 20);
    for (std::uint8_t& c : pair.cost.data) c = 200;  // le coût monte partout
    const SceneMotion m = pair.map(history);
    CHECK(m.fade);
    CHECK_FALSE(m.cut_likely);
  }

  SECTION("une tuile ne change de classe que vue deux paires de suite") {
    Pair still;
    still.b = textured(2, 0);
    still.move(2.0F, 0.0F);
    Pair drawn = still;
    drawn.move(10.0F, 5.0F, 16, 8, 32, 20);
    CHECK(still.map(history).at(5, 3).kind == SceneClass::Background);
    const SceneMotion once = drawn.map(history);
    CHECK(once.at(5, 3).kind == SceneClass::Background);
    CHECK(once.at(5, 3).confidence < 0.5F);  // contredite : plus sûre pour les clients
    CHECK(once.at(5, 3).changed);            // brut, non lissé
    CHECK(drawn.map(history).at(5, 3).kind == SceneClass::Drawing);
  }

  SECTION("animation en deux : l'image doublée ne compte pas, le dessin reste dessin") {
    const Pair held;
    Pair moved;
    moved.move(10.0F, 5.0F, 16, 8, 32, 20);
    CHECK(held.map(history).at(5, 3).kind == SceneClass::Background);
    CHECK(moved.map(history).at(5, 3).kind == SceneClass::Background);
    CHECK(held.map(history).at(5, 3).kind == SceneClass::Background);
    CHECK(moved.map(history).at(5, 3).kind == SceneClass::Drawing);
    const SceneMotion again = held.map(history);
    CHECK(again.at(5, 3).kind == SceneClass::Drawing);
    CHECK_FALSE(again.at(5, 3).changed);
    CHECK(again.drawing_held);  // brut : rien ne bouge à cette paire
  }

  SECTION("un effet ne tient que deux images fixes, puis la tuile reprend sa classe brute") {
    Pair lit;
    lit.unmatch(16, 8, 32, 20);
    const Pair held;
    CHECK(lit.map(history).at(5, 3).kind == SceneClass::Effect);
    for (int k = 0; k < scene::kEffectIdlePairs; ++k) {
      CAPTURE(k);
      const SceneMotion still = held.map(history);
      CHECK_FALSE(still.at(5, 3).changed);
      CHECK(still.at(5, 3).kind == SceneClass::Effect);  // une animation en trois : l'effet tient
    }
    CHECK(held.map(history).at(5, 3).kind == SceneClass::Background);
    CHECK(lit.map(history).at(5, 3).kind == SceneClass::Effect);  // vu deux paires de suite
  }

  SECTION("aplat : décor s'il suit la caméra et ne change pas, sinon incertain") {
    Pair pair;
    pair.b = textured(2, 0);
    pair.move(2.0F, 0.0F);
    for (int y = 32; y < 80; ++y) {
      for (int x = 64; x < 128; ++x) pair.a.at(x, y) = pair.b.at(x, y) = 128;  // tuiles 4 à 7, 2 à 4
    }
    ref::SceneHistory fresh;
    const SceneMotion follows = pair.map(fresh);
    REQUIRE(follows.camera_fit);
    CHECK(follows.at(5, 3).kind == SceneClass::Background);
    CHECK(follows.at(5, 3).confidence >= 0.5F);
    pair.move(-6.0F, 0.0F, 16, 8, 32, 20);
    fresh.clear();
    CHECK(pair.map(fresh).at(5, 3).kind == SceneClass::Uncertain);  // un vecteur d'aplat ne prouve rien
    pair.move(2.0F, 0.0F);
    for (int y = 32; y < 80; ++y) {
      for (int x = 64; x < 128; ++x) pair.b.at(x, y) = 160;
    }
    fresh.clear();
    CHECK(pair.map(fresh).at(5, 3).kind == SceneClass::Uncertain);  // l'aplat change
  }
}
