// The weights of ArtCNN for the kernels whose lanes keep them in their registers (shaders/artcnn_held.comp):
// all those of a lane, then those of the next one, in the order in which it multiplies. A word has the
// weights of two outputs for an input, or of two phases. A Relu being z + |z|, the weights that lead to one
// are halved.
//
// Sections: Lanes; Wide layers; Last layer; Both ends.
#include <array>

#include "gpu/vulkan/backend/nets/artcnn/pack.h"
#include "gpu/vulkan/backend/nets/artcnn/taps.h"
#include "onnx/artcnn_fold.h"

namespace kirari::gpu::vk::artcnn {
namespace {

using onnx::ArtcnnFold;

// --- Lanes ---

struct Lanes {
  std::vector<std::uint32_t> words;

  // of(output): what the output, 0 or 1, takes.
  template <class Of>
  void add(const Of& of) {
    words.push_back(halves(of(0), of(1)));
  }
  // The shaders read four words at a time.
  void end_lane() {
    while (words.size() % 4 != 0) words.push_back(0U);
  }
};

// The inputs that a lane multiplies: all of them with 16 channels, a half with 32.
constexpr int kInputs = 16;

// The point of the rows that a lane has: the first lanes have the points 0 and 1, the others 3 and 2.
int row_point(int row, int second) {
  return row == 0 ? second : 3 - second;
}
// The kernels take the point at infinity with the other sign.
double sign_of(int point) {
  return point == 3 ? -1. : 1.;
}

// --- Wide layers ---

// Lanes by eight sums of two outputs, by input. The sums are ordered so that what a lane gives to another one
// is what that one adds: the number of a sum changes by the same bit as the number of the lane. With 32
// channels, the lanes have a half of the outputs, then a half of the inputs, each.
void pack_wide(const onnx::RifeNativeLayer& layer, Lanes& to) {
  constexpr int kOutputs = 16, kSums = 8;
  for (int part = 0; part < layer.cout; part += kOutputs)
    for (int inputs = 0; inputs < layer.cin; inputs += kInputs)
      for (int lane = 0; lane < 16; ++lane) {
        const int column = lane % 4, second = lane / 4 % 2, row = row_point(lane / 8, second);
        const int order = 4 * (layer.cin == kInputs ? second : inputs / kInputs) + column;
        const double scale = .5 * sign_of(row) * sign_of(column);
        for (int input = 0; input < kInputs; ++input)
          for (int k = 0; k < kSums; ++k)
            to.add([&](int o) {
              return scale * wide_tap(layer, row, column, part + 2 * (order ^ k) + o, inputs + input);
            });
        // At a point that goes to the four pixels of a cell.
        const bool bias = row == 1 && column == 1 && inputs == 0;
        for (int k = 0; k < kSums; ++k)
          to.add([&](int o) { return bias ? .5 * double{layer.bias[at(part + 2 * (order ^ k) + o)]} : 0.; });
        to.end_lane();
      }
}

// --- Last layer ---

constexpr int kLastLanes = 16;

// What a lane of the last layer has: the first three rows of the taps or the last two (kind), for one of the
// two sets of its sums; a point of the rows; three points of the columns; two of the four phases.
struct LastLane {
  int kind, row, odd, phases;
  explicit LastLane(int lane)
      : kind(lane % 2), row(row_point(lane / 2 % 2, kind)), odd(lane / 4 % 2), phases(lane / 8 * 2) {}

  // The points 0, 1 and −1 of the columns, or infinity, ½ and −½: tap(column).
  template <class Tap>
  double column(int z, const Tap& tap) const {
    constexpr std::array<std::array<int, 3>, 2> kPoints{{{0, 1, 2}, {5, 3, 4}}};
    return (odd == 1 && z != 0 ? -.5 : 1.) * onnx::artcnn_product_at(kPoints[at(odd)][at(z)], tap);
  }
  // Its point of the rows: tap(row), the taps of the set.
  template <class Tap>
  double rows(int set, const Tap& tap) const {
    const auto& cell = onnx::kArtcnnCell[at(row)];
    if ((kind ^ set) == 0) return cell[0] * tap(0) + cell[1] * tap(1) + sign_of(row) * cell[2] * tap(2);
    return cell[1] * tap(3) + sign_of(row) * cell[2] * tap(4);
  }
  // What a column at a side of the frame weighs at the points 1 and −1, or ½ and −½, in the kernel's scales.
  double side_scale(int side) const { return odd == 1 && side == 1 ? 1. / 3. : 2. / 3.; }
};

void pack_last(const Borders& borders, int channels, Lanes& to) {
  const ArtcnnFold& last = borders.of({}).last;
  const auto each = [&](const auto& add) {
    for (int inputs = 0; inputs < channels; inputs += kInputs)
      for (int lane = 0; lane < kLastLanes; ++lane) {
        add(LastLane(lane), inputs);
        to.end_lane();
      }
  };
  each([&](const LastLane& lane, int inputs) {
    for (int set = 0; set < 2; ++set)
      for (int z = 0; z < 3; ++z)
        for (int input = inputs; input < inputs + kInputs; ++input)
          to.add([&](int o) {
            return lane.rows(set, [&](int row) {
              return lane.column(z,
                                 [&](int column) { return last.tap(lane.phases + o, row, column, input); });
            });
          });
  });
}

// The sides of the frame, its first and last rows, its corners.
void pack_last_borders(const Borders& borders, int channels, Lanes& to) {
  const auto each = [&](const Border& border, const auto& add) {
    const ArtcnnFold& last = borders.of(border).last;
    for (int inputs = 0; inputs < channels; inputs += kInputs)
      for (int number = 0; number < kLastLanes; ++number) {
        const LastLane lane(number);
        const auto tap = [&](int o, int t, int input) {
          return border.tap(last, lane.phases + o, t, inputs + input);
        };
        add(lane, tap);
        to.end_lane();
      }
  };
  for (int side = 0; side < 2; ++side)
    each({.row = 0, .column = side + 1}, [&](const LastLane& lane, const auto& tap) {
      for (int set = 0; set < 2; ++set)
        for (int input = 0; input < kInputs; ++input)
          to.add([&](int o) {
            return lane.side_scale(side) * lane.rows(set, [&](int row) { return tap(o, row, input); });
          });
    });
  // A row weighs a half at two points of the rows.
  for (int end = 0; end < 2; ++end)
    each({.row = end + 1, .column = 0}, [&](const LastLane& lane, const auto& tap) {
      for (int z = 0; z < 3; ++z)
        for (int input = 0; input < kInputs; ++input)
          to.add(
              [&](int o) { return .5 * lane.column(z, [&](int column) { return tap(o, column, input); }); });
    });
  for (int end = 0; end < 2; ++end)
    for (int side = 0; side < 2; ++side)
      each({.row = end + 1, .column = side + 1}, [&](const LastLane& lane, const auto& tap) {
        for (int input = 0; input < kInputs; ++input)
          to.add([&](int o) { return .5 * lane.side_scale(side) * tap(o, 2, input); });
      });
}

// --- Both ends ---

// The five sums of a window of the luma: eight channels, and two phases of the skip, which the lanes of the
// second half of 32 channels have not. of(fold, bias, output): a tap or a one.
template <class Of>
void add_window(const Ends& ends, int part, const Of& of, Lanes& to) {
  for (int k = 0; k < 4; ++k)
    to.add([&](int o) { return .5 * of(ends.first, ends.first_bias, 8 * part + 2 * k + o); });
  to.add([&](int o) { return part < 2 ? of(ends.skip, ends.skip_bias, 2 * part + o) : 0.; });
}

// The column t of the window as a lane reads it: by pairs, from the first column for a pixel in the second
// column of its pair, from the second one for the other, whose first column comes last.
int window_column(int column, int t) {
  return column == 0 ? (t + 1) % 5 : t;
}

void pack_ends(const Borders& borders, int channels, Lanes& to) {
  const int parts = channels / 8;
  for (int part = 0; part < parts; ++part)
    for (int column = 0; column < 2; ++column) {
      const Ends& ends = borders.of({});
      for (int t = 0; t < 25; ++t)
        add_window(
            ends, part,
            [&](const ArtcnnFold& fold, const std::vector<double>&, int output) {
              return fold.tap(output, t / 5, window_column(column, t % 5), 0);
            },
            to);
      add_window(ends, part, one_tap, to);
      to.end_lane();
    }
  for (int number = 1; number < 9; ++number) {
    const Border border{.row = number / 3, .column = number % 3};
    for (int part = 0; part < parts; ++part)
      for (int column = 0; column < 2; ++column) {
        for (int t = 0; t < 5; ++t)
          add_window(
              borders.of(border), part,
              [&](const ArtcnnFold& fold, const std::vector<double>&, int output) {
                return border.tap(fold, output, border.column == 0 ? window_column(column, t) : t);
              },
              to);
        add_window(
            borders.of(border), part,
            [&](const ArtcnnFold& fold, const std::vector<double>& bias, int output) {
              return border.one_tap(fold, bias, output);
            },
            to);
        to.end_lane();
      }
  }
}

}  // namespace

std::vector<std::uint32_t> pack_held(const onnx::ArtcnnNative& net) {
  Lanes to;
  const Borders borders(net);
  for (int k = 0; k < 3; ++k) pack_wide(net.layers[at(2 + k)], to);
  pack_last(borders, net.channels, to);
  pack_ends(borders, net.channels, to);
  pack_last_borders(borders, net.channels, to);
  return to.words;
}

}  // namespace kirari::gpu::vk::artcnn
