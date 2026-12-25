// What the native kernels of ArtCNN (gpu/nvidia/nets/artcnn, gpu/vulkan/backend/nets/artcnn) make of its
// weights before they lay them out: the linear layers folded two by two into 5×5 ones, and the points at
// which they multiply. On the processor, in f64.
#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace kirari::onnx {

// --- Folds ---

// A 3×3 Conv, whatever a backend keeps it in: weights [out][3][3][in], a bias by output.
struct ArtcnnLayer {
  int in = 0, out = 0;
  const float* weights = nullptr;
  const float* bias = nullptr;
};

// Two layers in one, `outer` after `inner`: 5×5 taps [out][5][5][in] and a bias.
struct ArtcnnFold {
  int in = 0, out = 0;
  std::vector<double> taps, bias;

  double tap(int o, int row, int column, int i) const {
    if (column < 0 || column > 4) return 0.;
    return taps[static_cast<std::size_t>(((o * 5 + row) * 5 + column) * in + i)];
  }
};

// row, column: 0 for all the taps of `outer`; 1 or 2 for those that look outside the image from a pixel of
// its first or last row or column, where the middle tensor is zero: what a border takes away.
inline ArtcnnFold artcnn_fold(const ArtcnnLayer& inner, const ArtcnnLayer& outer, int row = 0,
                              int column = 0) {
  const auto at = [](int i) { return static_cast<std::size_t>(i); };
  ArtcnnFold to{.in = inner.in, .out = outer.out, .taps = {}, .bias = {}};
  to.taps.resize(at(to.out) * 25 * at(to.in));
  to.bias.resize(at(to.out));
  for (int o = 0; o < to.out; ++o)
    for (int t = 0; t < 9; ++t) {
      if (row != 0 && t / 3 != 2 * (row - 1)) continue;
      if (column != 0 && t % 3 != 2 * (column - 1)) continue;
      for (int m = 0; m < inner.out; ++m) {
        const double w = double{outer.weights[at((o * 9 + t) * outer.in + m)]};
        to.bias[at(o)] += w * double{inner.bias[at(m)]};
        for (int u = 0; u < 9; ++u)
          for (int i = 0; i < to.in; ++i)
            to.taps[at(((o * 5 + t / 3 + u / 3) * 5 + t % 3 + u % 3) * to.in + i)] +=
                w * double{inner.weights[at((m * 9 + u) * inner.in + i)]};
      }
    }
  return to;
}

// --- Points ---

// Of the 3×3 layers of all the channels, by Winograd F(2,3): what the three taps of a row or of a column
// weigh at a point of a cell of two pixels.
inline constexpr int kArtcnnCellPoints = 4;
inline constexpr std::array<std::array<double, 3>, kArtcnnCellPoints> kArtcnnCell{
    {{1., 0., 0.}, {.5, .5, .5}, {.5, -.5, .5}, {0., 0., 1.}}};

// Of the last layer: two rows of activations and the five taps of a column are the coefficients of two
// polynomials, whose product has six. It is taken at 0, 1, −1, ½, −½ and at infinity, the coefficient of the
// highest degree; the weights are scaled to make the way back shorter.
inline constexpr int kArtcnnProductPoints = 6;

// The five rows of taps at the point p, tap(row): a row of the input gives to the outputs from two rows above
// it to two rows below, by the taps from the last one to the first.
template <class Tap>
double artcnn_product_at(int p, const Tap& tap) {
  struct Point {
    double at, scale;
  };
  constexpr std::array<Point, kArtcnnProductPoints - 1> kFinite{
      {{0., 1.}, {1., 2. / 3.}, {-1., 2. / 3.}, {.5, 8. / 3.}, {-.5, 8. / 3.}}};
  if (p == kArtcnnProductPoints - 1) return tap(0);
  const Point& point = kFinite[static_cast<std::size_t>(p)];
  double v = 0.;
  for (int row = 0; row < 5; ++row) v = v * point.at + tap(row);
  return point.scale * v;
}

}  // namespace kirari::onnx
