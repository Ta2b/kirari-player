// What the kernels of ArtCNN multiply, whatever the order in which each one reads it (pack.cpp,
// pack_matrix.cpp): the wide layers at the points of their transform, the layers of both ends folded two by
// two (onnx/artcnn_fold.h), and what the borders of the frame take away from these. On the processor, in f64.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/ref/half.h"
#include "onnx/artcnn_fold.h"
#include "onnx/artcnn_native.h"

namespace kirari::gpu::vk::artcnn {

inline std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}

// Two float16 in a word.
inline std::uint32_t halves(double low, double high) {
  const auto half = [](double v) {
    return std::uint32_t{kernels::ref::float_to_half(static_cast<float>(v))};
  };
  return half(low) | half(high) << 16U;
}

// A 3 × 3 layer at a point of the rows and at one of the columns (onnx::kArtcnnCell).
inline double wide_tap(const onnx::RifeNativeLayer& layer, int row_point, int column_point, int output,
                       int input) {
  const auto& vertical = onnx::kArtcnnCell[at(row_point)];
  const auto& horizontal = onnx::kArtcnnCell[at(column_point)];
  double v = 0.;
  for (int t = 0; t < 9; ++t)
    v += vertical[at(t / 3)] * horizontal[at(t % 3)] *
         double{layer.weights[at((output * 9 + t) * layer.cin + input)]};
  return v;
}

// The folded layers, and what the bias of each output is once the luma comes with 0.5 less. row, column: as
// for onnx::artcnn_fold.
struct Ends {
  onnx::ArtcnnFold first, last, skip;  // luma to channels; channels to phases; luma to phases
  std::vector<double> first_bias, skip_bias;

  explicit Ends(const onnx::ArtcnnNative& net, int row = 0, int column = 0)
      : first(folded(net, 0, 1, row, column)),
        last(folded(net, 5, 6, row, column)),
        skip(folded(net, 0, 6, row, column)),
        first_bias(first.bias),
        skip_bias(skip.bias) {
    for (std::size_t o = 0; o < skip_bias.size(); ++o) skip_bias[o] += last.bias[o];
    if (row != 0 || column != 0) return;
    for (std::size_t o = 0; o < first_bias.size(); ++o) first_bias[o] += double{net.layers[1].bias[o]};
    for (std::size_t o = 0; o < skip_bias.size(); ++o) skip_bias[o] += double{net.layers[6].bias[o]};
  }

 private:
  static onnx::ArtcnnFold folded(const onnx::ArtcnnNative& net, int inner, int outer, int row, int column) {
    const auto layer = [&](int i) {
      const onnx::RifeNativeLayer& l = net.layers[at(i)];
      return onnx::ArtcnnLayer{
          .in = l.cin, .out = l.cout, .weights = l.weights.data(), .bias = l.bias.data()};
    };
    return onnx::artcnn_fold(layer(inner), layer(outer), row, column);
  }
};

// What the 1 that comes with a 5 × 5 of the luma weighs.
inline double one_tap(const onnx::ArtcnnFold& fold, const std::vector<double>& bias, int output) {
  double one = bias[at(output)];
  for (int t = 0; t < 25; ++t) one += .5 * fold.tap(output, t / 5, t % 5, 0);
  return one;
}

// What a border takes away, by the pixels of the border itself: the middle tensor's rows and columns that are
// outside the frame see no others. A corner, taken away twice, is given back.
struct Border {
  int row = 0, column = 0;  // as for onnx::artcnn_fold, not both 0

  // The tap t of the five along a row or a column, the third one being the pixel; the corner is a pixel
  // alone.
  double tap(const onnx::ArtcnnFold& fold, int output, int t, int input = 0) const {
    if (row != 0 && column != 0) return t == 2 ? fold.tap(output, 2, 2, input) : 0.;
    return column == 0 ? -fold.tap(output, 2, t, input) : -fold.tap(output, t, 2, input);
  }
  double one_tap(const onnx::ArtcnnFold& fold, const std::vector<double>& bias, int output) const {
    double one = row != 0 && column != 0 ? bias[at(output)] : -bias[at(output)];
    for (int t = 0; t < 5; ++t) one += .5 * tap(fold, output, t);
    return one;
  }
};

// The folds of each border, by row then by column.
class Borders {
 public:
  explicit Borders(const onnx::ArtcnnNative& net) {
    folds_.reserve(9);
    for (int i = 0; i < 9; ++i) folds_.emplace_back(net, i / 3, i % 3);
  }
  const Ends& of(const Border& border) const { return folds_[at(3 * border.row + border.column)]; }

 private:
  std::vector<Ends> folds_;  // the first one, of no border, has everything
};

}  // namespace kirari::gpu::vk::artcnn
