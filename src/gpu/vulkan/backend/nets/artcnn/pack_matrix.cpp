// The weights of ArtCNN for its kernels of matrices (shaders/artcnn_matrix.glsl): matrices of eight outputs
// by sixteen inputs, one after the other, in the order of their numbers there. A Relu being z + |z|, the
// weights that lead to one are halved.
//
// Sections: Matrices; Wide layers; Windows of the luma; Last layer.
#include <array>
#include <cstddef>
#include <functional>

#include "gpu/vulkan/backend/nets/artcnn/pack.h"
#include "gpu/vulkan/backend/nets/artcnn/taps.h"
#include "onnx/artcnn_fold.h"

namespace kirari::gpu::vk::artcnn {
namespace {

using onnx::ArtcnnFold;

// --- Matrices ---

constexpr int kOutputs = 8, kInputs = 16;

// What an output takes from an input.
using Weight = std::function<double(int output, int input)>;

struct Matrices {
  std::vector<std::uint32_t> words;

  void add(const Weight& of) {
    for (int o = 0; o < kOutputs; ++o)
      for (int i = 0; i < kInputs; i += 2) words.push_back(halves(of(o, i), of(o, i + 1)));
  }
};

// The channel of an input: a lane stores four words of a pixel, whose channels are eight apart.
int channel_at(int input) {
  return 2 * (input >> 2) + (input & 1) + 8 * (input >> 1 & 1);
}

// --- Wide layers ---

// By point of the rows, then of the columns, eight outputs then eight others; then the bias, the same in
// every row of the sums. The sums at the points 1 and 2 of the rows go to both rows of the outputs, those at
// the points 0 and 3 to one of them, twice.
void pack_wide(const onnx::RifeNativeLayer& layer, Matrices& to) {
  for (int row = 0; row < 4; ++row)
    for (int column = 0; column < 4; ++column) {
      const bool twice = (row == 1 || row == 2) && (column == 0 || column == 3);
      for (int first = 0; first < 2 * kOutputs; first += kOutputs)
        to.add([&](int o, int i) {
          return (twice ? .25 : .5) * wide_tap(layer, row, column, first + o, channel_at(i));
        });
    }
  for (int half = 0; half < 2; ++half) to.add([&](int, int i) { return .25 * double{layer.bias[at(i)]}; });
}

// --- Windows of the luma ---

// Five rows of six columns, whose first five or last five go to an output by its column of a pair; and the 1.
// By eight inputs: one of the first four rows, then two columns of the last one, the first ones, the last
// ones and those in between; the 1 in their place at the end.
double window(const ArtcnnFold& fold, const std::vector<double>& bias, int output, int column, int input) {
  const int eighth = input / 8, pair = input / 2 % 4, odd = input % 2;
  const auto tap = [&](int row, int from) {
    const int t = from + odd - column;
    return t < 0 || t > 4 ? 0. : fold.tap(output, row, t, 0);
  };
  if (pair < 3) return tap(eighth, 2 * pair);
  constexpr std::array<int, 3> kFrom{0, 4, 2};
  if (eighth < 3) return tap(4, kFrom[at(eighth)]);
  return odd == 0 ? one_tap(fold, bias, output) : 0.;
}

// What the first row of the frame (kind 0) or the last one takes away: the six columns of the window in that
// row, and the 1. In the column of the pair that a side of the frame has, the corner and its 1, the five rows
// of the side and theirs.
double edge(const Borders& borders, bool skip, int output, int side, int kind, int column, int input) {
  const auto of = [&](const Border& border, int t) {
    const Ends& ends = borders.of(border);
    const ArtcnnFold& fold = skip ? ends.skip : ends.first;
    if (t < 0) return border.one_tap(fold, skip ? ends.skip_bias : ends.first_bias, output);
    return t > 4 ? 0. : border.tap(fold, output, t);
  };
  const Border row{.row = kind + 1, .column = 0}, corner{.row = kind + 1, .column = side + 1},
      flank{.row = 0, .column = side + 1};
  if (input < 6) return input < column ? 0. : of(row, input - column);
  if (input == 6) return of(row, -1);
  if (column != side || input == 15) return 0.;
  if (input < 9) return of(corner, input == 7 ? 2 : -1);
  return of(flank, input == 14 ? -1 : input - 9);
}

void pack_first(const Borders& borders, int channels, Matrices& to) {
  const Ends& ends = borders.of({});
  for (int half = 0; half < 2; ++half)
    for (int column = 0; column < 2; ++column)
      for (int first = 0; first < channels; first += kOutputs)
        to.add([&](int o, int i) {
          return .5 * window(ends.first, ends.first_bias, first + o, column, kInputs * half + i);
        });
  for (int side = 0; side < 2; ++side)
    for (int kind = 0; kind < 2; ++kind)
      for (int column = 0; column < 2; ++column)
        for (int first = 0; first < channels; first += kOutputs)
          to.add([&](int o, int i) { return .5 * edge(borders, false, first + o, side, kind, column, i); });
}

// --- Last layer ---

// Its outputs: the four phases of a pixel, for each column of a pair.
constexpr int kPhases = 4;

void pack_last(const Borders& borders, Matrices& to) {
  const Ends& ends = borders.of({});
  const int points = onnx::kArtcnnProductPoints;
  // At a point of the rows, what `tap` gives for each of the five.
  const auto at_point = [&](int point, const std::function<double(int row)>& tap) {
    return onnx::artcnn_product_at(point, tap);
  };
  for (int column = 0; column < 6; ++column)
    for (int p = 0; p < points; ++p)
      to.add([&](int o, int i) {
        const int t = column - o / kPhases;
        if (t < 0 || t > 4) return 0.;
        return at_point(p, [&](int row) { return ends.last.tap(o % kPhases, row, t, channel_at(i)); });
      });
  for (int half = 0; half < 2; ++half)
    to.add([&](int o, int i) {
      return window(ends.skip, ends.skip_bias, o % kPhases, o / kPhases, kInputs * half + i);
    });
  for (int side = 0; side < 2; ++side)
    for (int kind = 0; kind < 2; ++kind)
      to.add([&](int o, int i) { return edge(borders, true, o % kPhases, side, kind, o / kPhases, i); });
  // The sides, at the points; the first and the last rows, by column of the window; the corners.
  for (int side = 0; side < 2; ++side) {
    const Border border{.row = 0, .column = side + 1};
    for (int p = 0; p < points; ++p)
      to.add([&](int o, int i) {
        if (o / kPhases != side) return 0.;
        return at_point(
            p, [&](int row) { return border.tap(borders.of(border).last, o % kPhases, row, channel_at(i)); });
      });
  }
  for (int kind = 0; kind < 2; ++kind) {
    const Border border{.row = kind + 1, .column = 0};
    for (int column = 0; column < 6; ++column)
      to.add([&](int o, int i) {
        const int t = column - o / kPhases;
        return t < 0 || t > 4 ? 0. : border.tap(borders.of(border).last, o % kPhases, t, channel_at(i));
      });
  }
  for (int side = 0; side < 2; ++side)
    for (int kind = 0; kind < 2; ++kind) {
      const Border border{.row = kind + 1, .column = side + 1};
      to.add([&](int o, int i) {
        return o / kPhases == side ? border.tap(borders.of(border).last, o % kPhases, 2, channel_at(i)) : 0.;
      });
    }
}

}  // namespace

std::vector<std::uint32_t> pack_matrix(const onnx::ArtcnnNative& net) {
  Matrices to;
  const Borders borders(net);
  for (int k = 0; k < 3; ++k) pack_wide(net.layers[at(2 + k)], to);
  pack_first(borders, net.channels, to);
  pack_last(borders, to);
  return to.words;
}

}  // namespace kirari::gpu::vk::artcnn
