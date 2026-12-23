// The convolutions of the native networks done directly, in double: what the tests of the resident kernels
// (resident_conv_test.cpp) and of GMFSS's whole networks (gmfss_native_test.cpp) compare the card with. The
// networks are lists of convolutions of onnx/gmfss_grid.h with random weights: no model file is needed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "onnx/gmfss_grid.h"

namespace kirari::test {

// A tensor, [row][column][channel].
struct Values {
  int height = 0, width = 0, channels = 0;
  std::vector<double> v;

  Values() = default;
  Values(int rows, int columns, int depth)
      : height(rows),
        width(columns),
        channels(depth),
        v(static_cast<std::size_t>(rows) * static_cast<std::size_t>(columns) *
          static_cast<std::size_t>(depth)) {}
  std::size_t place(int y, int x, int c) const {
    return (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)) *
               static_cast<std::size_t>(channels) +
           static_cast<std::size_t>(c);
  }
  double at(int y, int x, int c) const { return v[place(y, x, c)]; }
  double& at(int y, int x, int c) { return v[place(y, x, c)]; }
};

// How a tensor lies in the memory of the card: by pixels, by groups of eight channels, by planes.
enum class Layout : std::uint8_t { kPixels, kGroups, kPlanes };
// The halves of the tensor, zeros in the channels it does not have up to `channels`.
std::vector<std::uint16_t> packed(const Values& values, Layout layout, int channels);
Values unpacked(std::span<const std::uint16_t> halves, Layout layout, int height, int width, int channels);

// The convolution with its two PReLU and its residual (null: none), zeros around the image.
Values convolved(const onnx::GmfssGridConv& conv, const Values& in, const Values* more);
// The steps of the network over its tensors, inputs filled in.
void replay(const onnx::GmfssGrid& grid, std::vector<Values>& tensors);

// Random numbers that a half holds exactly.
class Draw {
 public:
  explicit Draw(unsigned seed) : random_(seed) {}
  // Uniform in [−reach, reach].
  std::vector<float> numbers(std::size_t count, float reach);
  Values values(int height, int width, int channels, float reach);
  // Weights such that the output varies as much as the input.
  onnx::GmfssGridConv conv(int cin, int cout, int stride = 1, bool transposed = false, float in_slope = 1.F,
                           float out_slope = 1.F);

 private:
  std::mt19937 random_;
};

}  // namespace kirari::test
