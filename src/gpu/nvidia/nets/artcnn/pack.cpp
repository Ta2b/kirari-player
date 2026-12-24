// Sections: Folds; Points; Words of the lanes; Layers; Borders.
#include "gpu/nvidia/nets/artcnn/pack.h"

#include <array>
#include <cmath>
#include <cstddef>

#include "gpu/nvidia/nets/artcnn/stream.h"
#include "kernels/ref/half.h"

namespace kirari::gpu::cuda::artcnn {

namespace {
constexpr std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}
}  // namespace

// --- Folds ---

Fold fold(const RifeNativeConv& inner, const RifeNativeConv& outer, int row, int column) {
  Fold to{.in = inner.cin, .out = outer.cout, .taps = {}, .bias = {}};
  to.taps.resize(at(to.out) * 25 * at(to.in));
  to.bias.resize(at(to.out));
  for (int o = 0; o < to.out; ++o)
    for (int t = 0; t < 9; ++t) {
      if (row != 0 && t / 3 != 2 * (row - 1)) continue;
      if (column != 0 && t % 3 != 2 * (column - 1)) continue;
      for (int m = 0; m < inner.cout; ++m) {
        const double w = double{outer.weights[at((o * 9 + t) * outer.cin + m)]};
        to.bias[at(o)] += w * double{inner.bias[at(m)]};
        for (int u = 0; u < 9; ++u)
          for (int i = 0; i < to.in; ++i)
            to.taps[at(((o * 5 + t / 3 + u / 3) * 5 + t % 3 + u % 3) * to.in + i)] +=
                w * double{inner.weights[at((m * 9 + u) * inner.cin + i)]};
      }
    }
  return to;
}

namespace {

// --- Points ---

// What the three taps of a row or of a column weigh at a point of a cell of two pixels.
constexpr std::array<std::array<double, 3>, kPoints> kCell{
    {{1., 0., 0.}, {.5, .5, .5}, {.5, -.5, .5}, {0., 0., 1.}}};

// The points of the last layer, and what its weights are scaled by to make the way back shorter
// (EndsWorker::interpolate). A point at infinity: the coefficient of the highest degree.
struct Point {
  double at, scale;
};
constexpr std::array<Point, kSums> kProduct{
    {{0., 1.}, {1., 2. / 3.}, {-1., 2. / 3.}, {.5, 8. / 3.}, {-.5, 8. / 3.}, {HUGE_VAL, 1.}}};
// The five rows of taps at a point: a row of the input gives to the outputs from two rows above it to two
// rows below, by the taps from the last one to the first.
template <class Tap>
double product_at(const Point& p, const Tap& tap) {
  if (std::isinf(p.at)) return p.scale * tap(0);
  double v = 0.;
  for (int row = 0; row < 5; ++row) v = v * p.at + tap(row);
  return p.scale * v;
}

// --- Words of the lanes ---

std::uint32_t half(double v) {
  return kernels::ref::float_to_half(static_cast<float>(v));
}

// The operand B of a tile: of(output, input), for its eight outputs and sixteen inputs. A lane has an output
// and four inputs, in two words.
struct Lane {
  int output, k;
  explicit Lane(int lane) : output(lane >> 2), k(lane & 3) {}
  template <class Of>
  std::uint32_t word(int which, const Of& of) const {
    const int input = 8 * which + 2 * k;
    return half(of(output, input)) | half(of(output, input + 1)) << 16U;
  }
};
// The output of a tile among the sixteen of a warp, so that a lane finds four in a row in its two tiles.
constexpr int channel(int tile, int output) {
  return 4 * (output >> 1) + 2 * tile + (output & 1);
}

// Words of the lanes of a warp, by four (Params::weights).
struct Fours {
  std::vector<std::uint32_t>& to;
  std::size_t first;  // uint4
  void put(int word, int lane, std::uint32_t v) const {
    to[(first + at(word / 4) * 32 + at(lane)) * 4 + at(word % 4)] = v;
  }
};

// --- Layers ---

// Of the weights whose sums go through an activation, which doubles them (positive()).
constexpr double kActivated = .5;

// The 32 inputs of a pair of pixels: five rows of six columns of the luma, a one, nothing. The kernel takes
// half from the luma: `one` has it back.
struct Window {
  const Fold& fold;
  std::vector<double> one;
  Window(const Fold& of, const std::vector<double>& more) : fold(of), one(of.bias) {
    for (std::size_t o = 0; o < one.size(); ++o) {
      if (!more.empty()) one[o] += more[o];
      for (int t = 0; t < 25; ++t) one[o] += .5 * fold.taps[o * 25 + at(t)];
    }
  }
  double operator()(int output, int side, int input) const {
    const int word = input / 2;
    if (word == 15) return input % 2 == 0 ? one[at(output)] : 0.;
    return fold.tap(output, word / 3, 2 * (word % 3) + input % 2 - side, 0);
  }
};

template <class S>
void pack_wide(const RifeNativeConv& conv, int half_of, const Fours& to) {
  constexpr int C = S::kChannels;
  const int first = S::kGroups == 1 ? 16 * half_of : 0;
  for (int lane = 0; lane < 32; ++lane) {
    const Lane l(lane);
    int word = 0;
    for (int y = 0; y < kPoints; ++y)
      for (int x = 0; x < 4; ++x)
        for (int c = 0; c < S::kChunks; ++c)
          for (int tile = 0; tile < 2; ++tile)
            for (int k = 0; k < 2; ++k)
              to.put(word++, lane, l.word(k, [&](int output, int input) {
                const int o = first + channel(tile, output);
                double v = 0.;
                for (int t = 0; t < 9; ++t) {
                  const float w = conv.weights[at((o * 9 + t) * C + 16 * c + input)];
                  v += kCell[at(y)][at(t / 3)] * kCell[at(x)][at(t % 3)] * double{w};
                }
                return kActivated * ((y == 1 || y == 2) && (x == 0 || x == 3) ? .5 * v : v);
              }));
    for (int tile = 0; tile < 2; ++tile) {
      const auto bias = [&](int i) {
        return kActivated * .5 * double{conv.bias[at(first + channel(tile, 2 * l.k + i))]};
      };
      to.put(word++, lane, half(bias(0)) | half(bias(1)) << 16U);
    }
  }
}

// With the help of others (Shape::kFollowed), a warp has all the outputs, at two points of the rows: the
// first one brings to both rows, and its sums go on with the second one. Those of the point −1 are the
// opposite ones, for both warps to do the same.
template <class S>
void pack_points(const RifeNativeConv& conv, int half_of, const Fours& to) {
  constexpr int C = S::kChannels;
  constexpr std::array<std::array<int, kPoints / 2>, 2> kRowsOf{{{1, 0}, {2, 3}}};
  constexpr std::array<int, kPoints> kColumnsOf{0, 1, 3, 2};
  const auto output_of = [](int tile, int output) { return 16 * (tile / 2) + channel(tile % 2, output); };
  for (int lane = 0; lane < 32; ++lane) {
    const Lane l(lane);
    int word = 0;
    for (const int y : kRowsOf[at(half_of)])
      for (const int x : kColumnsOf)
        for (int c = 0; c < S::kChunks; ++c)
          for (int tile = 0; tile < C / 8; ++tile)
            for (int k = 0; k < 2; ++k)
              to.put(word++, lane, l.word(k, [&](int output, int input) {
                double v = 0.;
                for (int t = 0; t < 9; ++t) {
                  const float w = conv.weights[at((output_of(tile, output) * 9 + t) * C + 16 * c + input)];
                  v += kCell[at(y)][at(t / 3)] * kCell[at(x)][at(t % 3)] * double{w};
                }
                return kActivated * (y == 2 ? -v : v) * ((y == 1 || y == 2) && (x == 0 || x == 3) ? .5 : 1.);
              }));
    for (int tile = 0; tile < C / 8; ++tile) {
      const auto bias = [&](int i) {
        return half_of == 0 ? kActivated * double{conv.bias[at(output_of(tile, 2 * l.k + i))]} : 0.;
      };
      to.put(word++, lane, half(bias(0)) | half(bias(1)) << 16U);
    }
  }
}

// The folded layers of both ends.
struct Folded {
  Fold first, last, light;    // the luma to C channels; those to the phases; the luma to the phases
  std::vector<double> outer;  // what the biases of the last wide layer's residual and of the phases add
  Folded(const std::array<RifeNativeConv, 7>& conv, int row, int column)
      : first(fold(conv[0], conv[1], row, column)),
        last(fold(conv[5], conv[6], row, column)),
        light(fold(conv[0], conv[6], row, column)),
        outer(last.bias) {
    if (row != 0 || column != 0) return;
    for (std::size_t o = 0; o < first.bias.size(); ++o) first.bias[o] += double{conv[1].bias[o]};
    for (std::size_t o = 0; o < outer.size(); ++o) outer[o] += double{conv[6].bias[o]};
  }
};

template <class S>
void pack_ends(const Folded& net, int half_of, const Fours& to) {
  const int first = S::kGroups == 1 ? 16 * half_of : 0;
  const Window window(net.first, {}), light(net.light, net.outer);
  for (int lane = 0; lane < 32; ++lane) {
    const Lane l(lane);
    int word = 0;
    for (int c = 0; c < 2; ++c)
      for (int tile = 0; tile < 4; ++tile)
        for (int k = 0; k < 2; ++k)
          to.put(word++, lane, l.word(k, [&](int output, int input) {
            return kActivated * window(first + channel(tile % 2, output), tile / 2, 16 * c + input);
          }));
    for (const Point& p : kProduct)
      for (int c = 0; c < S::kTaps; ++c)
        for (int k = 0; k < 2; ++k)
          to.put(word++, lane, l.word(k, [&](int output, int input) {
            return product_at(
                p, [&](int row) { return net.last.tap(output % 4, row, c - output / 4, first + input); });
          }));
    for (int c = 0; c < S::kGroups; ++c)
      for (int k = 0; k < 2; ++k)
        to.put(word++, lane, l.word(k, [&](int output, int input) {
          return light(output % 4, output / 4, 16 * (S::kGroups == 1 ? half_of : c) + input);
        }));
  }
}

// --- Borders ---

// What a border takes away, by the pixels of the border itself: the middle tensor's rows and columns that are
// outside the image see no others. A corner is on two borders, and would lose its share twice.
struct Taken {
  int row, column;  // as for fold()
  int side;         // of the column of the border in its pair; those of the first layer start on odd columns
  double sign;
  Taken(int border, int width)
      : row((border + 1) / 3),
        column((border + 1) % 3),
        side(column == 1 ? 0 : (width - 1) & 1),
        sign(row != 0 && column != 0 ? 1. : -1.) {}

  // By the eight inputs that a border reads of the luma (Luma::border), for the pixel e of a pair whose pixel
  // `own` is on the border.
  double light(const Fold& f, const std::vector<double>& more, int output, int e, int own, int input) const {
    if (column != 0 && e != own) return 0.;
    const int taps = row != 0 && column != 0 ? 1 : 5;
    const auto tap = [&](int t) { return f.tap(output, row == 0 ? t : 2, column == 0 ? t : 2, 0); };
    if (input == 6) {
      const auto o = at(output);
      double one = f.bias[o] + (more.empty() ? 0. : more[o]);
      for (int t = 0; t < taps; ++t) one += .5 * tap(t);
      return sign * one;
    }
    const int t = column == 0 ? input - e : input;
    return t < 0 || t >= taps ? 0. : sign * tap(t);
  }
  // By an input of the last activation: at a point of the product for a border that is a column, by a tap for
  // the others.
  double sum(const Fold& f, int i, int output, int input) const {
    const int e = output / 4;
    if (column != 0 && e != side) return 0.;
    if (row == 0)
      return sign * product_at(kProduct[at(i)], [&](int t) { return f.tap(output % 4, t, 2, input); });
    return sign * f.tap(output % 4, 2, column == 0 ? i - e : 2, input);
  }
  // The words that sum() makes.
  int sums() const { return row == 0 ? kSums : column == 0 ? Shape<16>::kTaps : 1; }
};

template <class S>
void pack_borders(const std::array<RifeNativeConv, 7>& conv, int width, int half_of,
                  std::vector<std::uint32_t>& all) {
  const int first = S::kGroups == 1 ? 16 * half_of : 0;
  for (int i = 0; i < S::kBorders; ++i) {
    const Taken taken(i, width);
    const Folded net(conv, taken.row, taken.column);
    const Fours to{all, at(S::kBordersAt + (half_of * S::kBorders + i) * S::kBorderFours) * 32};
    for (int lane = 0; lane < 32; ++lane) {
      const Lane l(lane);
      for (int tile = 0; tile < 4; ++tile)
        to.put(tile, lane, l.word(0, [&](int output, int input) {
          return kActivated * taken.light(net.first, {}, first + channel(tile % 2, output), tile / 2,
                                          1 - taken.side, input);
        }));
      for (int j = 0; j < 2 * taken.sums(); ++j)
        to.put(S::kBorderSums + j, lane, l.word(j % 2, [&](int output, int input) {
          return taken.sum(net.last, j / 2, output, first + input);
        }));
      to.put(S::kBorderLight, lane, l.word(0, [&](int output, int input) {
        return taken.light(net.light, net.outer, output % 4, output / 4, taken.side, input);
      }));
    }
  }
}

}  // namespace

template <class S>
std::vector<std::uint32_t> pack(const std::array<RifeNativeConv, 7>& conv, int width) {
  std::vector<std::uint32_t> to(at(S::kFours) * 32 * 4);
  const Folded net(conv, 0, 0);
  for (int half_of = 0; half_of < 2; ++half_of) {
    for (int layer = 0; layer < kWide; ++layer) {
      const Fours words{to, at((2 * layer + half_of) * S::kWideFours) * 32};
      if constexpr (S::kFollowed)
        pack_points<S>(conv[at(2 + layer)], half_of, words);
      else
        pack_wide<S>(conv[at(2 + layer)], half_of, words);
    }
    pack_ends<S>(net, half_of, {to, at(S::kEndsAt + half_of * S::kEndFours) * 32});
    pack_borders<S>(conv, width, half_of, to);
  }
  return to;
}

template std::vector<std::uint32_t> pack<Shape<16>>(const std::array<RifeNativeConv, 7>&, int);
template std::vector<std::uint32_t> pack<Shape<32>>(const std::array<RifeNativeConv, 7>&, int);
template std::vector<std::uint32_t> pack<Shape<32, kFull, false>>(const std::array<RifeNativeConv, 7>&, int);
template std::vector<std::uint32_t> pack<Shape<16, kTuring>>(const std::array<RifeNativeConv, 7>&, int);
template std::vector<std::uint32_t> pack<Shape<32, kTuring>>(const std::array<RifeNativeConv, 7>&, int);

}  // namespace kirari::gpu::cuda::artcnn
