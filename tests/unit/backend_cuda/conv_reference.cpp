#include "conv_reference.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/half.h"
#include "onnx/gmfss_grid.h"

namespace kirari::test {
namespace {

std::size_t index(Layout layout, const Values& t, int channels, int y, int x, int c) {
  const auto pixel =
      static_cast<std::size_t>(y) * static_cast<std::size_t>(t.width) + static_cast<std::size_t>(x);
  const std::size_t plane = static_cast<std::size_t>(t.height) * static_cast<std::size_t>(t.width);
  const auto channel = static_cast<std::size_t>(c);
  if (layout == Layout::kPixels) return pixel * static_cast<std::size_t>(channels) + channel;
  if (layout == Layout::kGroups) return (channel / 8 * plane + pixel) * 8 + channel % 8;
  return channel * plane + pixel;
}

template <class Do>
void each(const Values& t, const Do& todo) {
  for (int y = 0; y < t.height; ++y)
    for (int x = 0; x < t.width; ++x)
      for (int c = 0; c < t.channels; ++c) todo(y, x, c);
}

double rectified(double v, float slope) {
  return v < 0. ? static_cast<double>(slope) * v : v;
}

// Channel 4c + 2(y mod 2) + x mod 2 of a pixel is channel c of one of the four it becomes.
Values shuffled(const Values& in) {
  Values out(2 * in.height, 2 * in.width, in.channels / 4);
  each(out, [&](int y, int x, int c) { out.at(y, x, c) = in.at(y / 2, x / 2, 4 * c + 2 * (y % 2) + x % 2); });
  return out;
}

}  // namespace

std::vector<std::uint16_t> packed(const Values& values, Layout layout, int channels) {
  std::vector<std::uint16_t> halves(static_cast<std::size_t>(values.height) *
                                    static_cast<std::size_t>(values.width) *
                                    static_cast<std::size_t>(channels));
  each(values, [&](int y, int x, int c) {
    halves[index(layout, values, channels, y, x, c)] =
        kernels::ref::float_to_half(static_cast<float>(values.at(y, x, c)));
  });
  return halves;
}

Values unpacked(std::span<const std::uint16_t> halves, Layout layout, int height, int width, int channels) {
  Values values(height, width, channels);
  each(values, [&](int y, int x, int c) {
    values.at(y, x, c) =
        static_cast<double>(kernels::ref::half_to_float(halves[index(layout, values, channels, y, x, c)]));
  });
  return values;
}

Values convolved(const onnx::GmfssGridConv& conv, const Values& in, const Values* more) {
  const auto cin = static_cast<std::size_t>(conv.cin), cout = static_cast<std::size_t>(conv.cout);
  const int side = conv.transposed ? 4 : 3;
  const auto size = [&](int from) {
    return conv.transposed ? 2 * from : (from + conv.stride - 1) / conv.stride;
  };
  Values out(size(in.height), size(in.width), conv.cout);
  // By input then output: the inner loop adds to all the outputs of a pixel.
  const auto taps = static_cast<std::size_t>(side * side);
  std::vector<double> weights(taps * cin * cout);
  for (std::size_t o = 0; o < cout; ++o)
    for (std::size_t t = 0; t < taps; ++t)
      for (std::size_t i = 0; i < cin; ++i)
        weights[(t * cin + i) * cout + o] = static_cast<double>(conv.weights[(o * taps + t) * cin + i]);
  const auto add = [&](int y, int x, int from_y, int from_x, int tap) {
    double* const to = &out.v[out.place(y, x, 0)];
    const double* const from = &in.v[in.place(from_y, from_x, 0)];
    for (std::size_t i = 0; i < cin; ++i) {
      const double v = rectified(from[i], conv.in_slope);
      const double* const w = &weights[(static_cast<std::size_t>(tap) * cin + i) * cout];
      for (std::size_t o = 0; o < cout; ++o) to[o] += v * w[o];
    }
  };
  const auto inside = [](const Values& t, int y, int x) {
    return y >= 0 && y < t.height && x >= 0 && x < t.width;
  };
  for (int y = 0; y < (conv.transposed ? in : out).height; ++y)
    for (int x = 0; x < (conv.transposed ? in : out).width; ++x)
      for (int tap = 0; tap < side * side; ++tap) {
        const int dy = tap / side - 1, dx = tap % side - 1;
        if (conv.transposed) {
          if (inside(out, 2 * y + dy, 2 * x + dx)) add(2 * y + dy, 2 * x + dx, y, x, tap);
        } else if (inside(in, conv.stride * y + dy, conv.stride * x + dx)) {
          add(y, x, conv.stride * y + dy, conv.stride * x + dx, tap);
        }
      }
  each(out, [&](int y, int x, int c) {
    double& v = out.at(y, x, c);
    v += static_cast<double>(conv.bias[static_cast<std::size_t>(c)]);
    if (more != nullptr) v += more->at(y, x, c);
    v = rectified(v, conv.out_slope);
  });
  return out;
}

void replay(const onnx::GmfssGrid& grid, std::vector<Values>& tensors) {
  tensors.resize(grid.tensors.size());
  for (const onnx::GmfssGridStep& step : grid.steps) {
    const Values& from = tensors[static_cast<std::size_t>(step.from)];
    REQUIRE(from.channels >= step.conv.cin);
    Values out =
        convolved(step.conv, from, step.skip >= 0 ? &tensors[static_cast<std::size_t>(step.skip)] : nullptr);
    tensors[static_cast<std::size_t>(step.to)] = step.shuffle ? shuffled(out) : std::move(out);
  }
}

std::vector<float> Draw::numbers(std::size_t count, float reach) {
  std::uniform_real_distribution<float> spread(-reach, reach);
  std::vector<float> out(count);
  std::ranges::generate(out, [&] { return kernels::ref::round_to_half(spread(random_)); });
  return out;
}

Values Draw::values(int height, int width, int channels, float reach) {
  Values out(height, width, channels);
  const std::vector<float> drawn = numbers(out.v.size(), reach);
  std::ranges::copy(drawn, out.v.begin());
  return out;
}

onnx::GmfssGridConv Draw::conv(int cin, int cout, int stride, bool transposed, float in_slope,
                               float out_slope) {
  const int taps = transposed ? 16 : 9, sums = cin * (transposed ? 4 : 9);
  return {.transposed = transposed,
          .cin = cin,
          .cout = cout,
          .stride = transposed ? 2 : stride,
          .weights = numbers(
              static_cast<std::size_t>(cin) * static_cast<std::size_t>(cout) * static_cast<std::size_t>(taps),
              std::sqrt(3.F / static_cast<float>(sums))),
          .bias = numbers(static_cast<std::size_t>(cout), .25F),
          .in_slope = in_slope,
          .out_slope = out_slope};
}

}  // namespace kirari::test
