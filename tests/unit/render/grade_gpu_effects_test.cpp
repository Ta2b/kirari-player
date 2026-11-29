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

// Un halo clair de 48 colonnes (195 nits) sur un fond sombre (3 nits), comme grade_gpu_anime_test.cpp.
std::vector<std::uint16_t> halo() {
  std::vector<std::uint16_t> pixels(static_cast<std::size_t>(kSide) * kSide * 4);
  for (std::size_t y = 0; y < static_cast<std::size_t>(kSide); ++y) {
    for (std::size_t x = 0; x < static_cast<std::size_t>(kSide); ++x) {
      const double nits = x >= 104 && x < 152 ? 195.0 : 3.0;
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
  p.fx_glow = 0.0;
  const std::vector<Rgb> dull = graded_rgb(gpu, bright, p);
  p.fx_glow = 1.0;
  const std::vector<Rgb> dull_glow = graded_rgb(gpu, bright, p);
  CHECK(dull_glow[128][0] == Catch::Approx(dull[128][0]).epsilon(0.001));
  // La vue : le halo en jaune (lumière d'effet), le fond sans vert.
  p.fx_view = 1.0;
  const std::vector<Rgb> view = graded_rgb(gpu, source, p);
  CHECK(view[128][1] > 2.0 * view[128][2]);
  CHECK(view[16][1] == Catch::Approx(view[16][0]).epsilon(0.05));
}

}  // namespace kirari::render
