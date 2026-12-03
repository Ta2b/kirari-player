// Les formes gardées des convolutions du GMFSS natif (nets/gmfss/mix.h), sans CUDA, puis les tolérances du
// banc du réglage (kernels/conv/sums.h).
#include <cmath>
#include <expected>
#include <limits>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/nvidia/kernels/conv/sums.h"
#include "gpu/nvidia/nets/gmfss/mix.h"

namespace kirari::gpu::cuda {
namespace {

TEST_CASE("GMFSS : formes gardées, format borné et ordonné", "[gpu][gmfss_mix]") {
  const std::string text = "kirari-gmfss-conv 1\n0 0 64 32 1 1 8 0 0 0\n7 2 16 16 2 2 0 1 0 0\n";
  const auto parsed = gmfss_mix::parse_conv_hints(text);
  REQUIRE(parsed);
  const std::vector<GmfssConvTuned> expected{
      {.layer = 0, .sums = 0, .kc = 64, .ct = 32, .rows = 1, .ksplit = 1, .bands = 8},
      {.layer = 7, .sums = 2, .kc = 16, .ct = 16, .rows = 2, .ksplit = 2, .ahead = true}};
  CHECK(*parsed == expected);
  CHECK(gmfss_mix::conv_hints_text(expected) == text);
}

TEST_CASE("GMFSS : une forme gardée tronquée, dupliquée ou hors contrat est refusée", "[gpu][gmfss_mix]") {
  const std::string header = "kirari-gmfss-conv 1\n";
  const std::string row = "0 0 64 32 1 1 8 0 0 0\n";
  for (const auto& invalid :
       {header, header + row + row, header + row + "\n", header + "0 0 64 32 1 1 8 0 0 0",
        header + "0 3 64 32 1 1 8 0 0 0\n", header + "0 0 65 32 1 1 8 0 0 0\n",
        header + "0 0 64 32 1 0 8 0 0 0\n", header + "0 0 64 32 1 1 8 2 0 0\n",
        header + "512 0 64 32 1 1 8 0 0 0\n", header + "1 2 64 32 1 1 8 0 0 0\n" + row,
        header + row + "0 1 64 32 1 1 8 0 0 0 1\n"})
    CHECK_FALSE(gmfss_mix::parse_conv_hints(invalid));
}

TEST_CASE("Banc du réglage natif : la tolérance suit l'ordre des sommes", "[gpu][native_mix]") {
  CHECK_FALSE(bench_differs(2.F, 2.F / 16.F, ConvSums::kF16));
  CHECK(bench_differs(2.F, 2.F / 15.F, ConvSums::kF16));
  CHECK_FALSE(bench_differs(2.F, 2.F / 32.F, ConvSums::kMixed));
  CHECK(bench_differs(2.F, 2.F / 31.F, ConvSums::kMixed));
  CHECK_FALSE(bench_differs(2.F, 2.F / 128.F, ConvSums::kF32));
  CHECK(bench_differs(2.F, 2.F / 127.F, ConvSums::kF32));
  // Une sortie nulle tolère l'écart d'un pic de 1e-3 ; une valeur non écrite (NaN) ou infinie ne passe pas.
  CHECK_FALSE(bench_differs(0.F, 1e-3F / 128.F, ConvSums::kF32));
  CHECK(bench_differs(1.F, std::numeric_limits<float>::quiet_NaN(), ConvSums::kF16));
  CHECK(bench_differs(1.F, std::numeric_limits<float>::infinity(), ConvSums::kF16));
}

}  // namespace
}  // namespace kirari::gpu::cuda
