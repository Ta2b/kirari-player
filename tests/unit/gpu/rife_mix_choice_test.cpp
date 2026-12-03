// La justesse de la chaîne du RIFE natif (nets/rife/mix_choice.h) : le PSNR groupe par groupe, le pire des
// groupes, une valeur non finie refusée, et le mélange de TensorRT seul.
#include <cstddef>
#include <limits>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "gpu/nvidia/nets/rife/mix_choice.h"

namespace mix = kirari::gpu::cuda::rife_mix;

namespace {

constexpr std::size_t kPlane = 64;

TEST_CASE("RIFE natif : PSNR de l'image, identique, bruitée, non finie", "[rife_mix]") {
  const std::vector<float> want(3 * kPlane, 0.5F);
  CHECK(mix::worst_psnr(want, want, kPlane, false) == Catch::Approx(200.0));
  std::vector<float> got = want;
  for (float& v : got) v += 0.01F;  // erreur 0,01 sur un pic de 1 : 40 dB
  CHECK(mix::worst_psnr(want, got, kPlane, false) == Catch::Approx(40.0).margin(1e-3));
  got[7] = std::numeric_limits<float>::quiet_NaN();
  CHECK(mix::worst_psnr(want, got, kPlane, false) == -std::numeric_limits<double>::infinity());
}

TEST_CASE("RIFE natif : variante mouvement, le flot et le masque jugés à part", "[rife_mix]") {
  const std::vector<float> want(5 * kPlane, 0.5F);
  std::vector<float> got = want;
  for (std::size_t i = 4 * kPlane; i < 5 * kPlane; ++i) got[i] += 0.1F;  // seul le masque : 20 dB
  const auto db = mix::group_db(want, got, kPlane, true);
  REQUIRE(db.size() == 2);
  CHECK(db[0] == Catch::Approx(200.0));
  CHECK(db[1] == Catch::Approx(20.0).margin(1e-3));
  CHECK(mix::worst_psnr(want, got, kPlane, true) == Catch::Approx(20.0).margin(1e-3));
}

TEST_CASE("RIFE natif : le mélange de TensorRT seul", "[rife_mix]") {
  CHECK(mix::all_trt({0, 0, 0}));
  CHECK_FALSE(mix::all_trt({0, 2, 0}));
}

}  // namespace
