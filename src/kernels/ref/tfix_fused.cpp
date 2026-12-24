#include "kernels/ref/tfix_fused.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <span>

#include "kernels/ref/graph_ops.h"

namespace kirari::kernels::ref {
namespace {

using graph::Plane;

std::size_t area_of(const TfixDims& dims) {
  return static_cast<std::size_t>(dims.plane());
}

// A plane of several.
Plane plane_of(const std::vector<double>& planes, std::size_t plane, std::size_t area) {
  const auto from = planes.begin() + static_cast<std::ptrdiff_t>(plane * area);
  return {from, from + static_cast<std::ptrdiff_t>(area)};
}

Plane times(Plane plane, double factor) {
  for (double& v : plane) v *= factor;
  return plane;
}

void add(std::vector<double>& to, const Plane& plane) {
  to.insert(to.end(), plane.begin(), plane.end());
}

// The binomial of five taps in both directions, zeros around, then the Resize to a level.
Plane reduced(const double* plane, int height, int width, const TfixDims& to) {
  constexpr std::array kTaps{1. / 16, 4. / 16, 6. / 16, 4. / 16, 1. / 16};
  constexpr int kReach = static_cast<int>(kTaps.size()) / 2;
  const auto blurred = [&](const auto& value) {
    Plane out;
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) {
        double sum = 0.0;
        for (std::size_t i = 0; i < kTaps.size(); ++i)
          sum += kTaps[i] * value(y, x, static_cast<int>(i) - kReach);
        out.push_back(sum);
      }
    return out;
  };
  const Plane down = blurred([&](int y, int x, int i) {
    return y + i >= 0 && y + i < height ? plane[graph::at(y + i, x, width)] : 0.0;
  });
  const Plane both = blurred([&](int y, int x, int i) {
    return x + i >= 0 && x + i < width ? down[graph::at(y, x + i, width)] : 0.0;
  });
  return graph::resize(both.data(), height, width, to.height, to.width);
}

// The flow of a support in pixels, by its two planes.
struct Flow {
  Plane x, y;
};

// GridSample, bilinear, zeros outside, of a plane at the flow from each of its points.
Plane sampled(const double* plane, int height, int width, const Flow& flow) {
  Plane out;
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      const std::size_t i = graph::at(y, x, width);
      const double py = y + flow.y[i], px = x + flow.x[i];
      const double y0 = std::floor(py), x0 = std::floor(px);
      double sum = 0.0;
      for (const double row : {y0, y0 + 1.0})
        for (const double column : {x0, x0 + 1.0}) {
          if (!(row >= 0.0 && row < height && column >= 0.0 && column < width)) continue;
          sum += (1.0 - std::abs(py - row)) * (1.0 - std::abs(px - column)) *
                 plane[graph::at(static_cast<int>(row), static_cast<int>(column), width)];
        }
      out.push_back(sum);
    }
  return out;
}

// The eleven channels a block gives for a support, enlarged to its level: the flow added to that of its
// input, the mask, the features.
struct Given {
  Flow flow;
  std::vector<Plane> rest;
};

Given given(const TfixFusedState& s, int b, int support) {
  const TfixDims y = tfix_block_y(b, s.height, s.width), level = tfix_level(b, s.height, s.width);
  std::vector<Plane> planes;
  planes.reserve(static_cast<std::size_t>(kTfixY));
  for (int c = 0; c < kTfixY; ++c)
    planes.push_back(graph::resize(
        s.y[static_cast<std::size_t>(b)].data() + static_cast<std::size_t>(support * kTfixY + c) * area_of(y),
        y.height, y.width, level.height, level.width));
  if (b > 0) {
    // The flow of its input: that of the block before, twice larger.
    const TfixDims before = tfix_level(b - 1, s.height, s.width);
    const Flow flow = given(s, b - 1, support).flow;
    const auto doubled = [&](const Plane& plane) {
      return graph::resize(plane.data(), before.height, before.width, level.height, level.width);
    };
    std::ranges::transform(planes[0], doubled(flow.x), planes[0].begin(),
                           [](double a, double v) { return a + 2.0 * v; });
    std::ranges::transform(planes[1], doubled(flow.y), planes[1].begin(),
                           [](double a, double v) { return a + 2.0 * v; });
  }
  return {.flow = {.x = planes[0], .y = planes[1]}, .rest = {planes.begin() + 2, planes.end()}};
}

// The same, enlarged to a size twice larger, its flow in pixels of it.
Given doubled(const TfixFusedState& s, int b, int support, int height, int width) {
  const TfixDims level = tfix_level(b, s.height, s.width);
  Given from = given(s, b, support);
  const auto enlarged = [&](const Plane& plane) {
    return graph::resize(plane.data(), level.height, level.width, height, width);
  };
  from.flow = {.x = times(enlarged(from.flow.x), 2.0), .y = times(enlarged(from.flow.y), 2.0)};
  std::ranges::transform(from.rest, from.rest.begin(), enlarged);
  return from;
}

int frame_of(int support) {
  return kTfixSupportFrame[static_cast<std::size_t>(support)];
}

double sigmoid(double v) {
  return 1.0 / (1.0 + std::exp(-v));
}

}  // namespace

std::vector<double> tfix_fused_pyramid(const TfixFusedState& s, int frame, int level) {
  const auto r = static_cast<std::size_t>(frame);
  const TfixDims to = tfix_level(level, s.height, s.width);
  std::vector<double> out;
  for (const auto& [planes, count] : {std::pair{&s.images[r], kTfixImage}, {&s.traits[r], kTfixTraits}})
    for (int c = 0; c < count; ++c)
      add(out, reduced(planes->data() + static_cast<std::size_t>(c) * graph::at(s.height, 0, s.width),
                       s.height, s.width, to));
  return out;
}

std::vector<double> tfix_fused_block_input(const TfixFusedState& s, int b) {
  const TfixDims dims = tfix_level(b, s.height, s.width);
  const std::size_t area = area_of(dims);
  const std::vector<double> center = tfix_fused_pyramid(s, kTfixCenter, b);
  std::vector<double> out;
  for (int k = 0; k < kTfixSupports; ++k) {
    const std::vector<double> level = tfix_fused_pyramid(s, frame_of(k), b);
    std::vector<Plane> support;
    support.reserve(static_cast<std::size_t>(kTfixPyramid));
    Given before;
    if (b > 0) before = doubled(s, b - 1, k, dims.height, dims.width);
    for (std::size_t c = 0; c < static_cast<std::size_t>(kTfixPyramid); ++c)
      support.push_back(b == 0 ? plane_of(level, c, area)
                               : sampled(level.data() + c * area, dims.height, dims.width, before.flow));
    const auto image = static_cast<std::size_t>(kTfixImage);
    for (std::size_t c = 0; c < image; ++c) add(out, plane_of(center, c, area));
    for (std::size_t c = 0; c < image; ++c) add(out, support[c]);
    for (std::size_t c = image; c < support.size(); ++c) add(out, plane_of(center, c, area));
    for (std::size_t c = image; c < support.size(); ++c) add(out, support[c]);
    add(out, Plane(area, static_cast<double>(kTfixTime[static_cast<std::size_t>(k)])));
    if (b == 0) continue;
    for (const Plane& plane : before.rest) add(out, plane);
    add(out, before.flow.x);
    add(out, before.flow.y);
  }
  return out;
}

TfixFusedConfidence tfix_fused_confidence(const TfixFusedState& s) {
  constexpr int kLast = kTfixLevels - 1;
  const TfixDims dims = tfix_level(kLast, s.height, s.width);
  const std::size_t area = area_of(dims), whole = graph::at(s.height, 0, s.width);
  const auto image = static_cast<std::size_t>(kTfixImage), all = static_cast<std::size_t>(kTfixPyramid);
  const std::vector<double> center = tfix_fused_pyramid(s, kTfixCenter, kLast);
  const auto reduce = [&](const Plane& plane) { return reduced(plane.data(), s.height, s.width, dims); };
  TfixFusedConfidence out;
  for (int k = 0; k < kTfixSupports; ++k) {
    const Given last = doubled(s, kLast, k, s.height, s.width);
    const Flow flow{.x = times(reduce(last.flow.x), 0.5), .y = times(reduce(last.flow.y), 0.5)};
    const std::vector<double> level = tfix_fused_pyramid(s, frame_of(k), kLast);
    const std::vector<double>& from = s.images[static_cast<std::size_t>(frame_of(k))];
    std::vector<Plane> moved;
    moved.reserve(all);
    for (std::size_t c = 0; c < image; ++c)
      moved.push_back(reduce(sampled(from.data() + c * whole, s.height, s.width, last.flow)));
    for (std::size_t c = image; c < all; ++c)
      moved.push_back(sampled(level.data() + c * area, dims.height, dims.width, flow));
    // The centre, the support, how far apart they are: the image then the features.
    for (const auto& [first, end] : {std::pair{std::size_t{0}, image}, {image, all}}) {
      for (std::size_t c = first; c < end; ++c) add(out.input, plane_of(center, c, area));
      for (std::size_t c = first; c < end; ++c) add(out.input, moved[c]);
      for (std::size_t c = first; c < end; ++c)
        for (std::size_t i = 0; i < area; ++i)
          out.input.push_back(std::abs(moved[c][i] - center[c * area + i]));
    }
    add(out.input, flow.x);
    add(out.input, flow.y);
    for (std::size_t i = 0; i < area; ++i) out.input.push_back(std::hypot(flow.x[i], flow.y[i]));
    add(out.input, Plane(area, static_cast<double>(kTfixTime[static_cast<std::size_t>(k)])));
    add(out.mask, reduce(last.rest.front()));
  }
  return out;
}

std::vector<double> tfix_fused_image(const TfixFusedState& s, const std::vector<double>& confidence) {
  constexpr int kLast = kTfixLevels - 1;
  const TfixDims dims = tfix_level(kLast, s.height, s.width);
  const std::size_t area = graph::at(s.height, 0, s.width);
  const std::vector<double>& center = s.images[static_cast<std::size_t>(kTfixCenter)];
  std::vector<double> sums = center;
  Plane weights(area, 1.0), kept(area, 0.0);
  const Plane ones(area, 1.0);
  for (int k = 0; k < kTfixSupports; ++k) {
    const Flow flow = doubled(s, kLast, k, s.height, s.width).flow;
    const Plane sure = graph::resize(confidence.data() + static_cast<std::size_t>(k) * area_of(dims),
                                     dims.height, dims.width, s.height, s.width);
    const Plane inside = sampled(ones.data(), s.height, s.width, flow);
    Plane share;
    for (std::size_t i = 0; i < area; ++i) {
      const double w = sigmoid(sure[i]) * inside[i], keep = sigmoid((w - 0.60009765625) * 12.0);
      share.push_back(w * keep);
      weights[i] += w * keep;
      kept[i] += keep;
    }
    const std::vector<double>& from = s.images[static_cast<std::size_t>(frame_of(k))];
    for (std::size_t c = 0; c < static_cast<std::size_t>(kTfixImage); ++c) {
      const Plane moved = sampled(from.data() + c * area, s.height, s.width, flow);
      for (std::size_t i = 0; i < area; ++i) sums[c * area + i] += share[i] * moved[i];
    }
  }
  for (std::size_t j = 0; j < sums.size(); ++j) {
    const std::size_t i = j % area;
    sums[j] = center[j] + sigmoid((kept[i] - 0.5) * 4.0) * (sums[j] / weights[i] - center[j]);
  }
  return sums;
}

std::vector<double> tfix_fused_carried(const std::vector<double>& image, const std::vector<double>& reduced,
                                       const std::vector<double>& stabilized, int height, int width) {
  const std::size_t area = graph::at(height, 0, width);
  std::vector<double> out;
  for (std::size_t c = 0; c < static_cast<std::size_t>(kTfixImage); ++c) {
    Plane change = plane_of(stabilized, c, area);
    std::ranges::transform(change, plane_of(reduced, c, area), change.begin(), std::minus{});
    const Plane larger = graph::resize(change.data(), height, width, 2 * height, 2 * width);
    std::ranges::transform(larger, plane_of(image, c, 4 * area), std::back_inserter(out), std::plus{});
  }
  return out;
}

}  // namespace kirari::kernels::ref
