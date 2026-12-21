// The weight layout of the native convolution kernels: the one permutation the five readers share.
#include "onnx/conv_weights.h"

#include <cstddef>
#include <numeric>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace kirari::onnx {
namespace {

std::vector<float> numbered(std::size_t count) {
  std::vector<float> values(count);
  std::iota(values.begin(), values.end(), 0.0F);
  return values;
}

TEST_CASE("conv weights: [cout][cin][k²] becomes [cout][k²][cin]", "[onnx][conv_weights]") {
  constexpr int kCout = 2, kCin = 3, kTaps = 9;
  const std::vector<float> in = numbered(kCout * kCin * kTaps);
  const std::vector<float> out = conv_weights_tap_major(in, kCout, kCin, kTaps);
  REQUIRE(out.size() == in.size());
  for (int o = 0; o < kCout; ++o)
    for (int t = 0; t < kTaps; ++t)
      for (int c = 0; c < kCin; ++c)
        CHECK(out[static_cast<std::size_t>((o * kTaps + t) * kCin + c)] ==
              in[static_cast<std::size_t>((o * kCin + c) * kTaps + t)]);
}

TEST_CASE("conv weights: ConvTranspose [cin][cout][k²] becomes [cout][k²][cin]", "[onnx][conv_weights]") {
  constexpr int kCout = 2, kCin = 3, kTaps = 16;
  const std::vector<float> in = numbered(kCout * kCin * kTaps);
  const std::vector<float> out = conv_weights_tap_major(in, kCout, kCin, kTaps, true);
  REQUIRE(out.size() == in.size());
  for (int o = 0; o < kCout; ++o)
    for (int t = 0; t < kTaps; ++t)
      for (int c = 0; c < kCin; ++c)
        CHECK(out[static_cast<std::size_t>((o * kTaps + t) * kCin + c)] ==
              in[static_cast<std::size_t>((c * kCout + o) * kTaps + t)]);
}

TEST_CASE("conv weights: a size that does not match the shape gives nothing", "[onnx][conv_weights]") {
  CHECK(conv_weights_tap_major(numbered(53), 2, 3, 9).empty());
  CHECK(conv_weights_tap_major(numbered(0), 0, 3, 9).empty());
}

}  // namespace
}  // namespace kirari::onnx
