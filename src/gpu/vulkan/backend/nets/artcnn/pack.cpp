// Sections: Words; Wide layers; Layers of both ends; Borders.
#include "gpu/vulkan/backend/nets/artcnn/pack.h"

#include <bit>
#include <cstddef>
#include <functional>

#include "gpu/vulkan/backend/nets/artcnn/taps.h"
#include "onnx/artcnn_fold.h"

namespace kirari::gpu::vk::artcnn {
namespace {

using onnx::ArtcnnFold;

// --- Words ---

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
  void padding(int words) { all.insert(all.end(), at(words), 0U); }
};

// --- Wide layers ---

// A 3 × 3 layer for a role: its two vertical points, the four horizontal ones in the order of the kernel
// (artcnn_lanes.glsl, wide_sums), the channels by words; then the bias, which only the first lanes of the
// pairs add, at a point that counts for the four pixels.
void pack_wide(const onnx::RifeNativeLayer& layer, int side, int part, Words& to) {
  for (int r = 0; r < 2; ++r)
    for (const int point : {1, 2, 0, 3})
      for (int from = 0; from < layer.cin; from += 2)
        to.product(16, [&](int o, int input) {
          return wide_tap(layer, side == 0 ? 1 + r : 3 * r, point, 16 * part + o, from + input);
        });
  const auto bias = [&](int o) { return side == 0 ? layer.bias[at(16 * part + o)] : 0.F; };
  if (to.half_sums) {
    for (int o = 0; o < 16; o += 2) to.all.push_back(halves(double{bias(o)}, double{bias(o + 1)}));
    to.padding(8);
  } else {
    for (int o = 0; o < 16; ++o) to.all.push_back(std::bit_cast<std::uint32_t>(bias(o)));
  }
}

// --- Layers of both ends ---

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
      return one_tap(fold, bias, out);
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

constexpr int kBorders = 8;
Border border_of(int number) {
  return {.row = (number + 1) / 3, .column = (number + 1) % 3};
}

// The three words of the luma that a border reads (artcnn_luma.glsl, border_taps): the row of the pixel, or
// its column for a border that is one, or the pixel alone; and the 1.
void pack_border_luma(const Border& border, const ArtcnnFold& fold, const std::vector<double>& bias,
                      int first, int outputs, int odd, Words& to) {
  for (int word = 0; word < 3; ++word)
    to.product(outputs, [&](int o, int input) {
      const int out = first + o;
      if (word == 2 && input == 1) return border.one_tap(fold, bias, out);
      int t = 2 * word + input;
      // In a row, the words are the pairs of the window: its first column is the one left if it is even.
      if (border.column == 0 && odd == 0) t = word == 2 ? 0 : t + 1;
      return border.tap(fold, out, t);
    });
}

// 48 products of the last activations (artcnn_last.glsl, last_borders): of a column, at the six points; of a
// row, by the five columns around the pixel.
void pack_border_last(const Border& border, const ArtcnnFold& fold, int part, Words& to) {
  const int runs = border.row == 0 ? onnx::kArtcnnProductPoints : 5;
  for (int run = 0; run < runs; ++run)
    for (int word = 0; word < 8; ++word)
      to.product(4, [&](int phase, int input) {
        const int channel = 16 * part + 2 * word + input;
        const auto tap = [&](int t) { return border.tap(fold, phase, t, channel); };
        return border.row == 0 ? onnx::artcnn_product_at(run, tap) : tap(run);
      });
  to.padding((onnx::kArtcnnProductPoints - runs) * 8 * 4);
}

}  // namespace

std::vector<std::uint32_t> pack(const onnx::ArtcnnNative& net, const Form& form) {
  if (form.inputs != 0) return pack_matrix(net);
  if (form.held) return pack_held(net);
  Words to{.all = {}, .half_sums = form.sums == Sums::Half};
  const int parts = net.channels / 16;
  const Borders borders(net);
  const Ends& ends = borders.of({});
  for (int role = 0; role < 2 * parts; ++role) {
    const int side = role % 2, part = role / 2;
    for (int k = 0; k < 3; ++k) pack_wide(net.layers[at(2 + k)], side, part, to);
    pack_luma(ends.first, ends.first_bias, 16 * part, 16, side, to);
    pack_luma(ends.skip, ends.skip_bias, 0, 4, 1 - side, to);
    to.padding(12);
  }
  for (int part = 0; part < parts; ++part) pack_last(ends.last, part, to);
  for (int role = 0; role < 2 * parts; ++role) {
    const int side = role % 2, part = role / 2;
    for (int i = 0; i < kBorders; ++i) {
      const Border border = border_of(i);
      const Ends& e = borders.of(border);
      pack_border_luma(border, e.first, e.first_bias, 16 * part, 16, side, to);
      pack_border_luma(border, e.skip, e.skip_bias, 0, 4, 1 - side, to);
    }
  }
  for (int part = 0; part < parts; ++part)
    for (int i = 0; i < kBorders; ++i)
      pack_border_last(border_of(i), borders.of(border_of(i)).last, part, to);
  return to.all;
}

}  // namespace kirari::gpu::vk::artcnn
