// Le Winograd F(2×2, 3×3) des convolutions natives (kernels/conv/wino.cuh) contre la référence en double, à
// côté de la convolution directe en sommes f16 : son arrondi n'est pas celui de la directe, mais son erreur
// reste du même ordre, sur des bords d'image et des tuiles incomplètes, avec ou sans PReLU de l'entrée.
// Sans GPU NVIDIA : SKIP.
#include <cmath>
#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_fixture.h"
#include "gpu/nvidia/kernels/conv/wino_check.h"

using namespace kirari::test;
namespace rn = kirari::gpu::cuda::rife_native;

TEST_CASE("Winograd 64→64 : même ordre d'erreur que la convolution directe",
          "[backend_tensorrt][cuda][parite]") {
  if (!has_cuda()) SKIP("pas de GPU NVIDIA");
  const int rows = GENERATE(1, 2);
  const float in_slope = GENERATE(1.F, 0.25F);
  std::string error;
  const auto gap = rn::wino_gap(37, 77, rows, in_slope, 7U, error);
  INFO(error);
  REQUIRE(gap);
  INFO("Rows " << rows << ", NMSE directe " << gap->direct_nmse << ", Winograd " << gap->wino_nmse
               << ", écart max " << gap->wino_worst << " pour un pic de " << gap->peak);
  REQUIRE(std::isfinite(gap->wino_nmse));
  // Un défaut de rangement ou de bord s'écarte de l'ordre du pic (NMSE proche de 1).
  CHECK(gap->wino_nmse < 4.0 * gap->direct_nmse + 1e-7);
  CHECK(gap->wino_worst < gap->peak / 16.0);
}
