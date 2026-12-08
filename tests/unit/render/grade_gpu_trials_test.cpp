// Les essais de détection des émetteurs (docs/hdr-anime.md, « Essais de détection ») : chacun éteint ne
// change rien, et allumé fait ce qu'il dit sur une mire synthétique.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "grade_gpu_support.h"

namespace kirari::render {

using namespace gpu_test;

namespace {

// Le fond des mires : 10 nits, au-dessus du noir d'un trait (1,5 % du blanc, que l'essai « cœur + lueur »
// écarte de ses bords).
constexpr double kGround = 10.0;

void put(std::vector<std::uint16_t>& pixels, int x, int y, double nits) {
  const auto code = static_cast<std::uint16_t>(std::lround(std::clamp(nits_to_pq(nits), 0.0, 1.0) * 65535.0));
  std::uint16_t* px = &pixels[((static_cast<std::size_t>(y) * kSide) + static_cast<std::size_t>(x)) * 4];
  px[0] = px[1] = px[2] = code;
  px[3] = 65535;
}

// Une plaque blanche franche de 48 colonnes (six blocs), bords nets : une surface blanche cernée.
std::vector<std::uint16_t> plate() {
  std::vector<std::uint16_t> pixels = uniform(kGround);
  for (int y = 0; y < kSide; ++y)
    for (int x = 104; x < 152; ++x) put(pixels, x, y, 195.0);
  return pixels;
}

// Le même cœur, entouré d'une couronne qui décroît sur 24 colonnes de chaque côté : une lueur d'anime.
std::vector<std::uint16_t> glow() {
  std::vector<std::uint16_t> pixels = uniform(kGround);
  for (int y = 0; y < kSide; ++y) {
    for (int x = 0; x < kSide; ++x) {
      const double from_core = std::max({0.0, 104.0 - x, x - 151.0});
      const double t = std::clamp(1.0 - (from_core / 24.0), 0.0, 1.0);
      put(pixels, x, y, kGround + ((195.0 - kGround) * t * t));
    }
  }
  return pixels;
}

// Des points blancs de 2 × 2 sur un fond gris (20 nits) : un seul en (40, 40), un groupe de quatre autour de
// (180, 180).
std::vector<std::uint16_t> sparks(bool lone, bool group) {
  std::vector<std::uint16_t> pixels = uniform(20.0);
  const auto dot = [&](int x, int y) {
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 2; ++i) put(pixels, x + i, y + j, 203.0);
  };
  if (lone) dot(40, 40);
  if (group)
    for (const auto& [x, y] : {std::pair{172, 172}, {184, 174}, {176, 186}, {188, 188}}) dot(x, y);
  return pixels;
}

// Des carrés clairs de 16 × 16 tous les 32 pixels (un quart de l'image) : des surfaces claires répétées.
std::vector<std::uint16_t> squares(int count_side) {
  std::vector<std::uint16_t> pixels = uniform(kGround);
  for (int sy = 0; sy < count_side; ++sy)
    for (int sx = 0; sx < count_side; ++sx)
      for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x) put(pixels, 8 + (32 * sx) + x, 8 + (32 * sy) + y, 195.0);
  return pixels;
}

GradeParams params() {
  GradeParams p;
  p.peak = kPeak;
  p.shadows = 0.0;
  return p;
}

// La lumière R en nits du pixel (x, y) d'une image passée par le grade.
double nits_at(const std::vector<std::uint16_t>& pixels, int x, int y) {
  return pq_to_nits(pixels[((static_cast<std::size_t>(y) * kSide) + static_cast<std::size_t>(x)) * 4] /
                    65535.0);
}

// L'image gradée vue seule : une image noire d'abord efface la mémoire des blocs et de la part de lumière.
std::vector<std::uint16_t> fresh(Gpu& gpu, const std::vector<std::uint16_t>& source, const GradeParams& p) {
  static_cast<void>(graded_image(gpu, uniform(0.0), p));
  return graded_image(gpu, source, p);
}

}  // namespace

TEST_CASE("Essai cœur + lueur : un bord franc monte moins qu'une lueur", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  GradeParams p = params();
  const std::vector<std::uint16_t> plate_off = fresh(gpu, plate(), p);
  const std::vector<std::uint16_t> glow_off = fresh(gpu, glow(), p);
  p.fx_halo = 1.0;
  const std::vector<std::uint16_t> plate_on = fresh(gpu, plate(), p);
  const std::vector<std::uint16_t> glow_on = fresh(gpu, glow(), p);
  // La plaque au bord franc perd sa montée jusqu'au milieu, à trois blocs de ses bords ; le cœur de la lueur
  // la garde ; le fond ne bouge pas.
  CAPTURE(nits_at(plate_off, 128, 128), nits_at(plate_on, 128, 128), nits_at(glow_off, 128, 128),
          nits_at(glow_on, 128, 128));
  CHECK(nits_at(plate_off, 128, 128) > 1.3 * nits_at(fresh(gpu, uniform(195.0), params()), 128, 128));
  CHECK(nits_at(plate_on, 128, 128) < 0.8 * nits_at(plate_off, 128, 128));
  CHECK(nits_at(glow_on, 128, 128) == Catch::Approx(nits_at(glow_off, 128, 128)).epsilon(0.02));
  CHECK(nits_at(plate_on, 16, 128) == nits_at(plate_off, 16, 128));
  // Éteint de nouveau : l'image d'avant, au bit près (l'essai ne laisse rien dans la mémoire du grade).
  p.fx_halo = 0.0;
  CHECK(fresh(gpu, plate(), p) == plate_off);
}

TEST_CASE("Essai étincelle en contexte : un point blanc seul ne monte plus, un groupe si", "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  GradeParams p = params();
  const std::vector<std::uint16_t> source = sparks(true, true);
  const std::vector<std::uint16_t> off = fresh(gpu, source, p);
  const double ground = nits_at(fresh(gpu, sparks(false, false), p), 40, 40);  // le fond gradé
  const double plain = nits_at(fresh(gpu, uniform(203.0), p), 40, 40);         // le blanc sans montée
  // Éteint : l'étincelle seule monte au-dessus du blanc, comme le groupe.
  CAPTURE(ground, plain, nits_at(off, 40, 40), nits_at(off, 188, 188));
  REQUIRE(nits_at(off, 40, 40) > 1.3 * plain);
  REQUIRE(nits_at(off, 188, 188) > 1.3 * plain);
  p.fx_spark_ctx = 1.0;
  const std::vector<std::uint16_t> on = fresh(gpu, source, p);
  CAPTURE(nits_at(on, 40, 40), nits_at(on, 188, 188));
  CHECK(nits_at(on, 40, 40) == Catch::Approx(plain).epsilon(0.02));
  for (const auto& [x, y] : {std::pair{172, 172}, {184, 174}, {176, 186}, {188, 188}})
    CHECK(nits_at(on, x, y) == Catch::Approx(nits_at(off, x, y)).epsilon(0.001));
  CHECK(nits_at(on, 100, 100) == nits_at(off, 100, 100));
  p.fx_spark_ctx = 0.0;
  CHECK(fresh(gpu, source, p) == off);
}

TEST_CASE("Essai plafond par plan : une image pleine de « lumières » est faite de surfaces",
          "[render][gpu]") {
  Gpu gpu;
  require_device(gpu);
  REQUIRE(gpu.grade);
  GradeParams p = params();
  const std::vector<std::uint16_t> many = squares(8);  // un quart de l'image
  const std::vector<std::uint16_t> few = squares(1);   // un seul carré, 0,4 % de l'image
  const std::vector<std::uint16_t> many_off = fresh(gpu, many, p);
  const std::vector<std::uint16_t> few_off = fresh(gpu, few, p);
  const double plain = nits_at(fresh(gpu, uniform(195.0), p), 16, 16);
  CAPTURE(plain, nits_at(many_off, 16, 16), nits_at(few_off, 16, 16));
  REQUIRE(nits_at(many_off, 16, 16) > 1.3 * plain);
  REQUIRE(nits_at(few_off, 16, 16) > 1.3 * plain);
  p.fx_cap = 1.0;
  const std::vector<std::uint16_t> many_on = fresh(gpu, many, p);
  const std::vector<std::uint16_t> few_on = fresh(gpu, few, p);
  CAPTURE(nits_at(many_on, 16, 16), nits_at(few_on, 16, 16));
  CHECK(nits_at(many_on, 16, 16) == Catch::Approx(plain).epsilon(0.02));
  CHECK(nits_at(few_on, 16, 16) == Catch::Approx(nits_at(few_off, 16, 16)).epsilon(0.001));
  // La part est lissée dans le temps : 36 carrés (14 % de l'image) juste après les 64, sans saut du niveau
  // moyen, gardent le plafond du plan d'avant ; vus seuls, ils montent encore.
  const std::vector<std::uint16_t> some = squares(6);
  const double some_alone = nits_at(fresh(gpu, some, p), 16, 16);
  static_cast<void>(fresh(gpu, many, p));
  const double some_after = nits_at(graded_image(gpu, some, p), 16, 16);
  p.fx_cap = 0.0;
  static_cast<void>(fresh(gpu, many, p));
  const double some_after_off = nits_at(graded_image(gpu, some, p), 16, 16);
  CAPTURE(some_alone, some_after, some_after_off);
  CHECK(some_alone > 1.3 * plain);
  CHECK(some_after < 1.15 * plain);
  CHECK(some_after_off > 1.3 * plain);
  CHECK(fresh(gpu, many, p) == many_off);
}

}  // namespace kirari::render
