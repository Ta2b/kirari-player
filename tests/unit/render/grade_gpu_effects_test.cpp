// Éclats HDR locaux détectés dans l'image, indépendamment de NVOF.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "grade_chain_support.h"
#include "grade_gpu_support.h"

namespace kirari::render {

using namespace gpu_test;

namespace {

// Un halo clair de 48 colonnes (195 nits par défaut) sur un fond sombre (3 nits par défaut), comme
// grade_gpu_anime_test.cpp.
std::vector<std::uint16_t> halo(double level = 195.0, double ground = 3.0) {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (std::size_t y = 0; y < static_cast<std::size_t>(kSide); ++y) {
    for (std::size_t x = 0; x < static_cast<std::size_t>(kSide); ++x) {
      const double nits = x >= 104 && x < 152 ? level : ground;
      const auto code =
          static_cast<std::uint16_t>(std::lround(std::clamp(nits_to_pq(nits), 0.0, 1.0) * 65535.0));
      std::uint16_t* px = &pixels[(y * static_cast<std::size_t>(kSide) + x) * 4];
      px[0] = px[1] = px[2] = code;
      px[3] = 65535;
    }
  }
  return pixels;
}

GradeParams params() {
  GradeParams p;
  p.peak = kPeak;
  p.shadows = 0.0;
  return p;
}

}  // namespace

TEST_CASE("Éclats des effets : une lueur vue dans l'image monte sans la carte", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const std::vector<std::uint16_t> source = halo();
  GradeParams p = params();
  const std::vector<Rgb> flat = graded_rgb(gpu, source, p);
  p.fx_glow = 1.0;
  const std::vector<Rgb> glow = graded_rgb(gpu, source, p);
  CHECK(glow[128][0] > 1.05 * flat[128][0]);
  CHECK(glow[16][0] == Catch::Approx(flat[16][0]).epsilon(0.001));
  // Un halo à peine plus clair que sa zone (fond à 120 nits) : pas une lueur, rien ne change.
  std::vector<std::uint16_t> bright = source;
  const auto code = static_cast<std::uint16_t>(std::lround(nits_to_pq(120.0) * 65535.0));
  for (std::size_t i = 0; i < bright.size(); i += 4)
    if (bright[i] < code) bright[i] = bright[i + 1] = bright[i + 2] = code;
  // Chaque mesure part d'une image noire : la mémoire des émetteurs (2-hold.hook) oublie la lueur d'avant.
  p.fx_glow = 0.0;
  static_cast<void>(graded_rgb(gpu, uniform(0.0), p));
  const std::vector<Rgb> dull = graded_rgb(gpu, bright, p);
  p.fx_glow = 1.0;
  static_cast<void>(graded_rgb(gpu, uniform(0.0), p));
  const std::vector<Rgb> dull_glow = graded_rgb(gpu, bright, p);
  CHECK(dull_glow[128][0] == Catch::Approx(dull[128][0]).epsilon(0.001));
  // La vue : le halo en jaune (lumière d'effet), le fond sans vert.
  p.fx_view = 1.0;
  const std::vector<Rgb> view = graded_rgb(gpu, source, p);
  CHECK(view[128][1] > 2.0 * view[128][2]);
  CHECK(view[16][1] == Catch::Approx(view[16][0]).epsilon(0.05));
}

// S1-03 : le lissage temporel de la zone (2-area.hook) mélange l'historique avec 1 − 0,7^(48/video_fps). Le
// même enchaînement, un fond plus clair (moins de 0,12 en PQ d'écart, pas une coupe) puis le fond d'arrivée,
// rendu à 1 i/s (l'historique est oublié) et à 1000 i/s (il est gardé) : seule la passe de zone lit la
// cadence, l'écart vient d'elle (43 nits sur le halo à l'essai).
TEST_CASE("Zone du grade : le lissage temporel suit la cadence vidéo", "[render][gpu]") {
  const auto after = [](double fps) {
    Gpu gpu;
    require_device(gpu);
    REQUIRE(gpu.grade);
    gpu.grade->set_video_fps(fps);
    static_cast<void>(graded_rgb(gpu, halo(150.0, 40.0), params()));
    return graded_rgb(gpu, halo(150.0, 20.0), params());
  };
  const std::vector<Rgb> slow = after(1.0);
  const std::vector<Rgb> fast = after(1000.0);
  double worst = 0.0;
  for (std::size_t x = 0; x < slow.size(); ++x) worst = std::max(worst, std::abs(slow[x][0] - fast[x][0]));
  CAPTURE(worst, slow[128][0], fast[128][0]);
  CHECK(worst > 0.5);
}

TEST_CASE("Éclats des effets : extinction sans trace dans les images suivantes", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const std::vector<std::uint16_t> source = halo();
  std::vector<std::uint16_t> dark = source;
  for (std::size_t i = 0; i < dark.size(); i += 4) {
    dark[i] = source[0];
    dark[i + 1] = source[1];
    dark[i + 2] = source[2];
  }
  GradeParams p = params();
  const std::vector<Rgb> inactive = graded_rgb(gpu, source, p);
  p.fx_glow = 1.0;
  const auto before = graded_image(gpu, dark, p);
  const std::vector<Rgb> active = graded_rgb(gpu, source, p);
  REQUIRE(active[128][0] > 1.05 * inactive[128][0]);
  // Le même renderer et le même grade restent vivants. La lueur disparue ne doit plus influencer
  // le rendu, ni sur l'image immédiatement suivante ni sur celles qui la suivent.
  const auto after = graded_image(gpu, dark, p);
  CHECK(after == before);
  CHECK(graded_image(gpu, dark, p) == before);
  CHECK(graded_image(gpu, dark, p) == before);
}

TEST_CASE("Suivi des émetteurs : une lumière allumée ne s'éteint pas à la première baisse", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const GradeParams p = params();
  // 150 nits : au milieu de la porte (55 à 95 % du blanc). Vue seule, la lumière y est à moitié ouverte ;
  // juste après la même lumière à 195 nits (porte pleine), la mémoire du bloc la garde presque entière.
  static_cast<void>(graded_rgb(gpu, uniform(0.0), p));
  const std::vector<Rgb> fresh = graded_rgb(gpu, halo(150.0), p);
  static_cast<void>(graded_rgb(gpu, uniform(0.0), p));
  static_cast<void>(graded_rgb(gpu, halo(), p));
  const std::vector<Rgb> held = graded_rgb(gpu, halo(150.0), p);
  CHECK(held[128][0] > 1.05 * fresh[128][0]);
  CHECK(held[16][0] == Catch::Approx(fresh[16][0]).epsilon(0.001));  // le fond ne bouge pas
  // Une coupe (le niveau du bloc saute) efface la mémoire : la même image rend comme vue seule.
  static_cast<void>(graded_rgb(gpu, uniform(0.0), p));
  const std::vector<Rgb> again = graded_rgb(gpu, halo(150.0), p);
  CHECK(again[128][0] == Catch::Approx(fresh[128][0]).epsilon(0.001));
}

TEST_CASE("Suivi des émetteurs : un bloc fixe à mi-porte ne monte pas d'image en image", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  const GradeParams p = params();
  // Une peau ou un blanc stable, à mi-porte : avec les portes baissées seules, la mémoire le faisait monter à
  // chaque image (150 nits : 281 puis 363 nits après 30 images). La capture, sans mémoire, rendait la
  // première valeur : l'éclat ne se voyait qu'à l'écran.
  for (const double level : {135.0, 150.0, 170.0}) {
    INFO("halo à " << level << " nits");
    static_cast<void>(graded_rgb(gpu, uniform(0.0), p));
    const std::vector<Rgb> first = graded_rgb(gpu, halo(level), p);
    std::vector<Rgb> later;
    for (int k = 0; k < 30; ++k) later = graded_rgb(gpu, halo(level), p);
    CHECK(later[128][0] == Catch::Approx(first[128][0]).epsilon(0.001));
  }
}

}  // namespace kirari::render
