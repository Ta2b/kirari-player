// Sections: Words; Wide layers; Layers of both ends; Borders.
#include "gpu/vulkan/backend/nets/artcnn/pack.h"

#include <array>
#include <bit>
#include <cstddef>
#include <functional>
#include <optional>

#include "kernels/ref/half.h"
#include "onnx/artcnn_fold.h"

namespace kirari::gpu::vk::artcnn {
namespace {

using onnx::ArtcnnFold;

std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}

// --- Words ---

std::uint32_t halves(double low, double high) {
  const auto half = [](double v) {
    return std::uint32_t{kernels::ref::float_to_half(static_cast<float>(v))};
  };
  return half(low) | half(high) << 16U;
}

// What an output takes from the two channels of a word of activations.
using Weight = std::function<double(int output, int input)>;

struct Words {
  std::vector<std::uint32_t> all;
  bool half_sums = false;

  // The weights of one word of activations for `outputs` outputs, 16 or 4. By output, its two inputs; with
  // sums in float16, by input, the outputs two by two.
  void product(int outputs, const Weight& of) {
    if (!half_sums) {
      for (int o = 0; o < outputs; ++o) all.push_back(halves(of(o, 0), of(o, 1)));
      return;
    }
    for (int input = 0; input < 2; ++input)
      for (int o = 0; o < outputs; o += 2) all.push_back(halves(of(o, input), of(o + 1, input)));
  }
  // The weights of a matrix product (artcnn_tiles.glsl), sixteen outputs by sixteen inputs: line by line,
  // those of an input, or by columns, those of an output.
  void tile(bool by_columns, const Weight& of) {
    for (int line = 0; line < 16; ++line)
      for (int i = 0; i < 16; i += 2)
        all.push_back(by_columns ? halves(of(line, i), of(line, i + 1))
                                 : halves(of(i, line), of(i + 1, line)));
  }
  void padding(int words) { all.insert(all.end(), at(words), 0U); }
};

// --- Wide layers ---

// A 3 × 3 layer for a role: its two vertical points, the four horizontal ones in the order of the kernel
// (artcnn_lanes.glsl, wide_sums; artcnn_tiles.glsl), the channels, by words or by tiles; then the bias, which
// only the first lanes of the pairs add, at a point that counts for the four pixels.
void pack_wide(const onnx::RifeNativeLayer& layer, int side, int part, const std::optional<Tiles>& tiles,
               Words& to) {
  for (int r = 0; r < 2; ++r) {
    const auto& vertical = onnx::kArtcnnCell[at(side == 0 ? 1 + r : 3 * r)];
    for (const int point : {1, 2, 0, 3}) {
      const auto& horizontal = onnx::kArtcnnCell[at(point)];
      const auto weight = [&](int output, int input) {
        double v = 0.;
        for (int t = 0; t < 9; ++t)
          v += vertical[at(t / 3)] * horizontal[at(t % 3)] *
               double{layer.weights[at(((16 * part + output) * 9 + t) * layer.cin + input)]};
        return v;
      };
      if (tiles)
        for (int from = 0; from < layer.cin; from += 16)
          to.tile(tiles->by_columns, [&](int o, int input) { return weight(o, from + input); });
      else
        for (int from = 0; from < layer.cin; from += 2)
          to.product(16, [&](int o, int input) { return weight(o, from + input); });
    }
  }
  const auto bias = [&](int o) { return side == 0 ? layer.bias[at(16 * part + o)] : 0.F; };
  if (tiles || to.half_sums) {
    for (int o = 0; o < 16; o += 2) to.all.push_back(halves(double{bias(o)}, double{bias(o + 1)}));
    to.padding(8);
  } else {
    for (int o = 0; o < 16; ++o) to.all.push_back(std::bit_cast<std::uint32_t>(bias(o)));
  }
}

// --- Layers of both ends ---

// The folded layers, and what the bias of each output is once the luma comes with 0.5 less.
struct Ends {
  ArtcnnFold first, last, skip;  // the luma to the channels; those to the phases; the luma to the phases
  std::vector<double> first_bias, skip_bias;

  Ends(const onnx::ArtcnnNative& net, int row, int column)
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
  static ArtcnnFold folded(const onnx::ArtcnnNative& net, int inner, int outer, int row, int column) {
    const auto layer = [&](int i) {
      const onnx::RifeNativeLayer& l = net.layers[at(i)];
      return onnx::ArtcnnLayer{
          .in = l.cin, .out = l.cout, .weights = l.weights.data(), .bias = l.bias.data()};
    };
    return onnx::artcnn_fold(layer(inner), layer(outer), row, column);
  }
};

// The thirteen words of a 5 × 5 of the luma (artcnn_luma.glsl, tap): by row, two words of the four columns
// that are pairs, from the first one (odd) or the second; then the column left, by two rows; the last one has
// the bias, for the 1 that comes with it.
void pack_luma(const ArtcnnFold& fold, const std::vector<double>& bias, int first, int outputs, int odd,
               Words& to) {
  for (int word = 0; word < 13; ++word)
    to.product(outputs, [&](int o, int input) {
      const int out = first + o;
      if (word < 10) return fold.tap(out, word / 2, 2 * (word % 2) + input + (1 - odd), 0);
      if (word < 12 || input == 0) return fold.tap(out, 2 * (word - 10) + input, odd == 1 ? 4 : 0, 0);
      double one = bias[at(out)];
      for (int t = 0; t < 25; ++t) one += .5 * fold.tap(out, t / 5, t % 5, 0);
      return one;
    });
}

void pack_last(const ArtcnnFold& fold, int part, Words& to) {
  for (int column = 0; column < 5; ++column)
    for (int p = 0; p < onnx::kArtcnnProductPoints; ++p)
      for (int word = 0; word < 8; ++word)
        to.product(4, [&](int phase, int input) {
          return onnx::artcnn_product_at(
              p, [&](int row) { return fold.tap(phase, row, column, 16 * part + 2 * word + input); });
        });
}

// --- Borders ---

// What a border takes away (artcnn_border.glsl), by the pixels of the border itself: the middle tensor's rows
// and columns that are outside the frame see no others. A corner, taken away twice, is given back.
struct Taken {
  int row, column;  // as for artcnn_fold()
  double sign;
  explicit Taken(int border)
      : row((border + 1) / 3), column((border + 1) % 3), sign(row != 0 && column != 0 ? 1. : -1.) {}

  // The three words of the luma that a border reads (artcnn_luma.glsl, border_taps): the row of the pixel,
  // or its column for a border that is one, or the pixel alone; and the 1.
  void luma(const ArtcnnFold& fold, const std::vector<double>& bias, int first, int outputs, int odd,
            Words& to) const {
    // The five taps along the border, the pixel in the middle.
    const auto tap = [&](int out, int t) {
      if (row != 0 && column != 0 && t != 2) return 0.;
      return column == 0 ? fold.tap(out, 2, t, 0) : fold.tap(out, row == 0 ? t : 2, 2, 0);
    };
    for (int word = 0; word < 3; ++word)
      to.product(outputs, [&](int o, int input) {
        const int out = first + o;
        if (word == 2 && input == 1) {
          double one = bias[at(out)];
          for (int t = 0; t < 5; ++t) one += .5 * tap(out, t);
          return sign * one;
        }
        int t = 2 * word + input;
        // In a row, the words are the pairs of the window: its first column is the one left if it is even.
        if (column == 0 && odd == 0) t = word == 2 ? 0 : t + 1;
        return sign * tap(out, t);
      });
  }

  // 48 products of the last activations (artcnn_last.glsl, last_borders): of a column, at the six points; of
  // a row, by the five columns around the pixel.
  void last(const ArtcnnFold& fold, int part, Words& to) const {
    const int runs = row == 0 ? onnx::kArtcnnProductPoints : 5;
    for (int run = 0; run < runs; ++run)
      for (int word = 0; word < 8; ++word)
        to.product(4, [&](int phase, int input) {
          const int channel = 16 * part + 2 * word + input;
          if (row == 0)
            return sign * onnx::artcnn_product_at(run, [&](int t) { return fold.tap(phase, t, 2, channel); });
          return column == 0 || run == 2 ? sign * fold.tap(phase, 2, run, channel) : 0.;
        });
    to.padding((onnx::kArtcnnProductPoints - runs) * 8 * 4);
  }
};

}  // namespace

std::vector<std::uint32_t> pack(const onnx::ArtcnnNative& net, const Form& form) {
  Words to{.all = {}, .half_sums = form.sums == Sums::Half};
  const int parts = net.channels / 16;
  const Ends ends(net, 0, 0);
  for (int role = 0; role < 2 * parts; ++role) {
    const int side = role % 2, part = role / 2;
    for (int k = 0; k < 3; ++k) pack_wide(net.layers[at(2 + k)], side, part, form.tiles, to);
    pack_luma(ends.first, ends.first_bias, 16 * part, 16, side, to);
    pack_luma(ends.skip, ends.skip_bias, 0, 4, 1 - side, to);
    to.padding(12);
  }
  for (int part = 0; part < parts; ++part) pack_last(ends.last, part, to);
  constexpr int kBorders = 8;
  std::vector<Ends> outside;
  outside.reserve(at(kBorders));
  for (int i = 0; i < kBorders; ++i) outside.emplace_back(net, Taken(i).row, Taken(i).column);
  for (int role = 0; role < 2 * parts; ++role) {
    const int side = role % 2, part = role / 2;
    for (int i = 0; i < kBorders; ++i) {
      const Ends& e = outside[at(i)];
      Taken(i).luma(e.first, e.first_bias, 16 * part, 16, side, to);
      Taken(i).luma(e.skip, e.skip_bias, 0, 4, 1 - side, to);
    }
  }
  for (int part = 0; part < parts; ++part)
    for (int i = 0; i < kBorders; ++i) Taken(i).last(outside[at(i)].last, part, to);
  return to.all;
}

}  // namespace kirari::gpu::vk::artcnn
