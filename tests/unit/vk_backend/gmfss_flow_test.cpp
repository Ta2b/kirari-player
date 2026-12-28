// The flow of GMFSS's pair on a Vulkan device (nets/gmfss/flow_steps.h), without a model: weights, features,
// masks and metrics drawn at random, against the same computation in double (backend_cuda/gmflow_reference.h
// and the loops below). The second half starts from what the first one left, read back: each is judged alone.
// The transformer and the matching at an eighth are those of every card, then, hidden, those on matrix units.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../backend_cuda/conv_reference.h"
#include "../backend_cuda/gmflow_reference.h"
#include "fused_rig.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_steps.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/ref/half.h"
#include "net_rig.h"
#include "onnx/gmflow_attention.h"
#include "onnx/gmflow_mlp_plan.h"

namespace kirari::gpu::vk::test {
namespace {

namespace exact = kirari::test::gmflow;
using kirari::test::Draw;

constexpr std::size_t kModel = exact::kModel;
constexpr std::size_t kLogits = std::size_t{exact::kNeighbours} * exact::kFine;

std::vector<float> floats(const std::vector<double>& v) {
  std::vector<float> out;
  out.reserve(v.size());
  for (const double value : v) out.push_back(static_cast<float>(value));
  return out;
}
std::vector<double> drawn(Draw& draw, std::size_t count, float reach) {
  const std::vector<float> v = draw.numbers(count, reach);
  return {v.begin(), v.end()};
}

// Windows as those of the model, 2 × 2 at an eighth and 8 × 8 at a quarter; norms that keep the tokens small:
// a matching then weighs many places, and its mean does not hang on one score.
GmflowNet random_net() {
  exact::Network network = exact::random_network({2, 8});
  const auto smaller = [](std::vector<float>& values) {
    for (float& v : values) v *= .25F;
  };
  for (onnx::GmflowAttentionLayer& layer : network.attention.layers)
    smaller(layer.gamma), smaller(layer.beta);
  for (onnx::GmflowMlpLayer& layer : network.mlp.layers) smaller(layer.gamma), smaller(layer.beta);
  GmflowNet net{.attention = std::move(network.attention), .mlp = std::move(network.mlp), .propagation = {}};
  Draw draw(61);
  for (onnx::GmflowProjection* p : {&net.propagation.query, &net.propagation.keys})
    *p = {.weights = draw.numbers(kModel * kModel, .15F), .bias = draw.numbers(kModel, .25F)};
  return net;
}

// --- From the features to the input of the mask ---

// Values between the pixels of planes, zero outside.
double between(const double* plane, exact::Size size, double x, double y) {
  const double left = std::floor(x), top = std::floor(y);
  double sum = 0.;
  for (const int down : {0, 1})
    for (const int right : {0, 1}) {
      const double column = left + right, row = top + down;
      if (column < 0. || column >= size.width || row < 0. || row >= size.height) continue;
      const double share = (right == 1 ? x - left : 1. - (x - left)) * (down == 1 ? y - top : 1. - (y - top));
      sum += share * plane[static_cast<std::size_t>(row * size.width + column)];
    }
  return sum;
}

// The sine positions of GMFlow (its position.py): 64 channels for the row in the window, 64 for the column.
double position(int row, int rows, int column, int columns, int channel) {
  const bool across = channel >= 64;
  const double place = across ? (column + 1.) / (columns + 1e-6) : (row + 1.) / (rows + 1e-6);
  const int c = channel % 64;
  const double angle = place * 2. * std::numbers::pi / std::pow(10000., 2. * (c / 2) / 64.);
  return c % 2 == 0 ? std::sin(angle) : std::cos(angle);
}

// The tokens of images given in planes, with their positions.
exact::Tokens tokens_of(const std::vector<double>& planes, const exact::Grid& grid) {
  const int rows = grid.height / grid.splits, columns = grid.width / grid.splits;
  const auto area = static_cast<std::size_t>(grid.height * grid.width);
  exact::Tokens tokens(static_cast<std::size_t>(grid.images) * area, exact::kModel);
  for (std::size_t token = 0; token < tokens.count(); ++token) {
    const std::size_t image = token / area, place = token % area;
    const int y = static_cast<int>(place) / grid.width, x = static_cast<int>(place) % grid.width;
    for (int c = 0; c < exact::kModel; ++c)
      tokens.row(token)[c] = planes[(image * kModel + static_cast<std::size_t>(c)) * area + place] +
                             position(y % rows, rows, x % columns, columns, c);
  }
  return tokens;
}

// What the convolutions of the mask read, in planes: the flow then the tokens of each image.
struct Left {
  std::vector<double> flow;    // [direction][2][row][column]
  std::vector<double> tokens;  // [direction][channel][row][column]
};

Left replayed(const GmflowNet& net, const GmflowScales& scales, const std::vector<double>& eighth,
              const std::vector<double>& quarter) {
  const exact::Network network{.attention = net.attention, .mlp = net.mlp};
  const auto grid = [](const GmflowScale& s) {
    return exact::Grid{.images = s.images, .height = s.height, .width = s.width, .splits = s.splits};
  };
  const exact::Size small{.height = scales[kEighth].height, .width = scales[kEighth].width};
  const std::vector<float> seen =
      floats(exact::replay(network, grid(scales[kEighth]), tokens_of(eighth, grid(scales[kEighth]))).v);
  std::vector<float> flow = floats(exact::among_all(small, seen, seen, {}, false));
  const std::vector<float> query = exact::projected(net.propagation.query, seen);
  flow = floats(exact::among_all(small, query, exact::projected(net.propagation.keys, query), flow, true));

  // The flow enlarged between aligned corners, and each image brought onto the other by it.
  const exact::Size large{.height = scales[kQuarter].height, .width = scales[kQuarter].width};
  const std::size_t area = large.area(), image = kModel * area;
  std::vector<double> images = quarter;
  images.resize(4 * image);
  std::vector<float> brought(2 * 2 * area);
  for (std::size_t direction = 0; direction < 2; ++direction)
    for (std::size_t place = 0; place < area; ++place) {
      const auto x = static_cast<double>(place % static_cast<std::size_t>(large.width)),
                 y = static_cast<double>(place / static_cast<std::size_t>(large.width));
      std::array<double, 2> by{};
      for (std::size_t axis = 0; axis < 2; ++axis) {
        std::vector<double> plane(small.area());
        for (std::size_t i = 0; i < plane.size(); ++i)
          plane[i] = static_cast<double>(flow[2 * (direction * plane.size() + i) + axis]);
        by[axis] = 2. * between(plane.data(), small, x * (small.width - 1) / (large.width - 1),
                                y * (small.height - 1) / (large.height - 1));
        brought[2 * (direction * area + place) + axis] = static_cast<float>(by[axis]);
      }
      for (std::size_t c = 0; c < kModel; ++c)
        images[(2 + direction) * image + c * area + place] =
            between(&quarter[(1 - direction) * image + c * area], large, x + by[0], y + by[1]);
    }
  const std::vector<float> tokens =
      floats(exact::replay(network, grid(scales[kQuarter]), tokens_of(images, grid(scales[kQuarter]))).v);
  const auto half = tokens.begin() + static_cast<std::ptrdiff_t>(2 * image);
  const std::vector<float> own(tokens.begin(), half), others(half, tokens.end());
  flow = floats(exact::among_neighbours(large, own, others, brought, 4, false));
  flow = floats(exact::among_neighbours(large, exact::projected(net.propagation.query, own),
                                        exact::projected(net.propagation.keys, own), flow, 1, true));
  Left left{.flow = std::vector<double>(flow.size()), .tokens = std::vector<double>(own.size())};
  for (std::size_t direction = 0; direction < 2; ++direction)
    for (std::size_t place = 0; place < area; ++place) {
      const std::size_t token = direction * area + place;
      for (std::size_t axis = 0; axis < 2; ++axis)
        left.flow[(2 * direction + axis) * area + place] = static_cast<double>(flow[2 * token + axis]);
      for (std::size_t c = 0; c < kModel; ++c)
        left.tokens[direction * image + c * area + place] = static_cast<double>(own[token * kModel + c]);
    }
  return left;
}

// --- From the mask to the motions and to what the MetricNet reads ---

// Fourteen planes: both images, less the mean error of each against the other brought onto it, both flows
// over half the image, and where the two flows disagree.
std::vector<double> metric_input(const std::vector<double>& images, const std::vector<double>& flows,
                                 exact::Size size) {
  const std::size_t area = size.area();
  std::vector<double> out(14 * area);
  std::ranges::copy(images, out.begin());
  for (std::size_t side = 0; side < 2; ++side)
    for (std::size_t place = 0; place < area; ++place) {
      const double* const own = &flows[2 * side * area];
      const double* const other = &flows[2 * (1 - side) * area];
      const double u = own[place], v = own[area + place];
      const double x = static_cast<double>(place % static_cast<std::size_t>(size.width)) + u,
                   y = static_cast<double>(place / static_cast<std::size_t>(size.width)) + v;
      double error = 0.;
      for (std::size_t c = 0; c < 3; ++c)
        error += std::abs(images[(3 * side + c) * area + place] -
                          between(&images[(3 * (1 - side) + c) * area], size, x, y));
      const double back_u = between(other, size, x, y), back_v = between(other + area, size, x, y);
      const double bound = .5 + .01 * (std::hypot(u, v) + std::hypot(other[place], other[area + place]));
      out[(6 + side) * area + place] = -error / 3.;
      out[(8 + 2 * side) * area + place] = u / ((size.width - 1) / 2.);
      out[(9 + 2 * side) * area + place] = v / ((size.height - 1) / 2.);
      out[(12 + side) * area + place] = std::hypot(u + back_u, v + back_v) > bound ? 1. : 0.;
    }
  return out;
}

// A plane at half its size or at a quarter of it: the middle of 2 × 2 or 4 × 4 pixels, rounded to float16.
std::vector<double> middles(const std::vector<double>& plane, exact::Size size, int reduced) {
  std::vector<double> out;
  for (int y = reduced / 2 - 1; y < size.height; y += reduced)
    for (int x = reduced / 2 - 1; x < size.width; x += reduced) {
      const auto at = [&](int down, int right) {
        return plane[static_cast<std::size_t>((y + down) * size.width + x + right)];
      };
      out.push_back(half_of((at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1)) / 4.));
    }
  return out;
}

// --- On the device ---

// Planes of `channels` channels by pixel, as the network leaves the features.
std::vector<double> by_pixels(const std::vector<double>& planes, std::size_t channels, std::size_t images) {
  const std::size_t area = planes.size() / channels / images;
  std::vector<double> out(planes.size());
  for (std::size_t i = 0; i < planes.size(); ++i) {
    const std::size_t plane = i / area;
    out[(plane / channels * area + i % area) * channels + plane % channels] = planes[i];
  }
  return out;
}

// The planes of a zone that its network reads by pixel, `channels` of them, those past `kept` being zeros.
std::vector<double> in_planes(const std::vector<double>& pixels, std::size_t channels, std::size_t kept,
                              std::size_t images) {
  const std::size_t area = pixels.size() / channels / images;
  std::vector<double> out(images * kept * area);
  double padding = 0.;
  for (std::size_t i = 0; i < pixels.size(); ++i) {
    const std::size_t channel = i % channels, pixel = i / channels;
    if (channel < kept)
      out[(pixel / area * kept + channel) * area + pixel % area] = pixels[i];
    else
      padding += std::abs(pixels[i]);
  }
  CHECK(padding == 0.);
  return out;
}

void check_db(const std::vector<double>& got, const std::vector<double>& want, double least,
              const std::string& what) {
  double worst = 0.;
  const double psnr = psnr_of(got, want, worst);
  INFO(what << ": " << psnr << " dB, largest gap " << worst);
  CHECK(psnr >= least);
}

// The gaps allowed, in dB of the largest value.
struct Bounds {
  double tokens = 0.;
  double flow = 0.;
};

void check_flow(NetRig& rig, exact::Size fusion, const Bounds& bounds, const DeviceProfile* matrices) {
  const GmflowNet net = random_net();
  const GmflowScales scales = require_value(gmflow_scales(net, fusion.height, fusion.width));
  const std::size_t quarter = static_cast<std::size_t>(scales[kQuarter].plane()), area = fusion.area();
  Draw draw(67);
  const std::vector<double> features_eighth = drawn(draw, 2 * kModel * quarter / 4, 1.5F),
                            features_quarter = drawn(draw, 2 * kModel * quarter, 1.5F),
                            images = drawn(draw, 6 * area, 1.F), metric = drawn(draw, 2 * area, 10.F);
  std::vector<double> mask = drawn(draw, 2 * kLogits * quarter, 2.F);
  // The first row of tokens looks above the image, at no motion: there, the two flows agree.
  for (std::size_t direction = 0; direction < 2; ++direction)
    for (std::size_t sub = 0; sub < exact::kFine; ++sub)
      for (std::size_t x = 0; x < static_cast<std::size_t>(scales[kQuarter].width); ++x)
        mask[(direction * kLogits + exact::kFine + sub) * quarter + x] = 20.;
  const Left want = replayed(net, scales, features_eighth, features_quarter);
  // The networks take their inputs in planes, or by pixel.
  for (const bool by_pixel : {false, true}) {
    INFO(std::format("fusion of {} × {}{}", fusion.height, fusion.width, by_pixel ? ", by pixel" : ""));
    const std::unique_ptr<GmfssFlow> flow =
        require_value(GmfssFlow::create(*rig.context, *rig.memory, net, fusion.height, fusion.width,
                                        {.mask = by_pixel, .metric = by_pixel}, matrices));
    write_half(rig, flow->features_eighth(), by_pixels(features_eighth, kModel, 2));
    write_half(rig, flow->features_quarter(), by_pixels(features_quarter, kModel, 2));
    for (std::size_t part = 0; part < GmfssFlow::kFlowParts; ++part)
      run_recorded(rig, [&](Recorder& r) { return flow->record_flow(r, *rig.pipelines, part); });
    std::vector<double> left = read_half(rig, flow->mask_input());
    if (by_pixel) left = in_planes(left, 144, 2 + kModel, 2);
    std::vector<double> found, tokens;
    for (std::size_t direction = 0; direction < 2; ++direction) {
      const auto first = left.begin() + static_cast<std::ptrdiff_t>(direction * (2 + kModel) * quarter);
      const auto between_them = first + static_cast<std::ptrdiff_t>(2 * quarter);
      found.insert(found.end(), first, between_them);
      tokens.insert(tokens.end(), between_them, between_them + static_cast<std::ptrdiff_t>(kModel * quarter));
    }
    check_db(tokens, want.tokens, bounds.tokens, "tokens at a quarter");
    check_db(found, want.flow, bounds.flow, "flow at a quarter");

    // The flow found, enlarged by a drawn mask.
    std::vector<double> logits(mask.size());
    std::vector<float> vectors(4 * quarter);
    for (std::size_t direction = 0; direction < 2; ++direction)
      for (std::size_t place = 0; place < quarter; ++place) {
        const std::size_t cell = direction * quarter + place;
        for (std::size_t c = 0; c < kLogits; ++c)
          logits[cell * kLogits + c] = mask[(direction * kLogits + c) * quarter + place];
        for (std::size_t axis = 0; axis < 2; ++axis)
          vectors[2 * cell + axis] = static_cast<float>(found[(2 * direction + axis) * quarter + place]);
      }
    const std::vector<double> fine = exact::enlarged(
        {.height = scales[kQuarter].height, .width = scales[kQuarter].width}, logits, vectors);
    std::vector<Buffer> made;
    const auto tensor = [&](const std::vector<double>& values) {
      made.push_back(upload_half(rig, values));
      return made.back().view();
    };
    const auto middle = images.begin() + static_cast<std::ptrdiff_t>(3 * area);
    GmfssFlow::Tensors tensors{.halves = {tensor({images.begin(), middle}), tensor({middle, images.end()})},
                               .motions = {}};
    for (auto& side : tensors.motions)
      for (std::size_t level = 0; level < side.size(); ++level)
        side[level] = tensor(std::vector<double>(3 * (area >> (2 * level)), 7.));
    write_half(rig, flow->mask(), mask);
    run_recorded(rig, [&](Recorder& r) { return flow->record_motion(r, *rig.pipelines, tensors); });
    std::vector<double> input = read_half(rig, flow->metric_input());
    if (by_pixel) input = in_planes(input, 16, 14, 1);
    write_half(rig, flow->metric(), metric);
    run_recorded(rig, [&](Recorder& r) { return flow->record_metric(r, *rig.pipelines, tensors); });

    std::vector<double> flows;
    for (std::size_t side = 0; side < 2; ++side) {
      const std::vector<double> full = read_half(rig, tensors.motions[side][0]);
      flows.insert(flows.end(), full.begin(), full.begin() + static_cast<std::ptrdiff_t>(2 * area));
      for (std::size_t plane = 0; plane < 3; ++plane) {
        const auto of = [&](const std::vector<double>& motion, std::size_t size) {
          const auto first = motion.begin() + static_cast<std::ptrdiff_t>(plane * size);
          return std::vector<double>(first, first + static_cast<std::ptrdiff_t>(size));
        };
        const std::vector<double> one = of(full, area);
        if (plane == 2) {
          const auto first = metric.begin() + static_cast<std::ptrdiff_t>(side * area);
          CHECK(std::ranges::equal(one,
                                   std::ranges::subrange(first, first + static_cast<std::ptrdiff_t>(area))));
        }
        for (const int level : {1, 2}) {
          INFO(std::format("side {}, plane {}, level {}", side, plane, level + 1));
          std::vector<double> reduced = middles(one, fusion, 1 << level);
          // A flow in pixels of its level.
          if (plane < 2)
            for (double& v : reduced) v = half_of(v / (1 << level));
          CHECK(of(read_half(rig, tensors.motions[side][static_cast<std::size_t>(level)]),
                   area >> (2 * level)) == reduced);
        }
      }
    }
    check_db(flows, fine, 75., "flow at the fusion's size");
    const std::vector<double> asked = metric_input(images, flows, fusion);
    const auto part = [&](const std::vector<double>& planes, std::size_t first, std::size_t last) {
      return std::vector<double>(planes.begin() + static_cast<std::ptrdiff_t>(first * area),
                                 planes.begin() + static_cast<std::ptrdiff_t>(last * area));
    };
    CHECK(part(input, 0, 6) == images);
    check_db(part(input, 6, 8), part(asked, 6, 8), 60., "errors of the images");
    check_db(part(input, 8, 12), part(asked, 8, 12), 75., "flows of the MetricNet");
    // On the bound, the roundings decide.
    const std::vector<double> met = part(input, 12, 14), wanted = part(asked, 12, 14);
    const auto apart = std::ranges::count(met, 1.);
    CHECK(apart > 0);
    CHECK(apart < static_cast<std::ptrdiff_t>(met.size()));
    std::size_t different = 0;
    for (std::size_t i = 0; i < met.size(); ++i)
      if (met[i] != wanted[i]) ++different;
    INFO(different << " places of " << met.size() << " where the two flows agree or not");
    CHECK(different * 200 <= met.size());
  }
}

}  // namespace

TEST_CASE("GMFSS: the flow of the pair at random weights against the same one in double",
          "[vk_backend][gmfss]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  if (!rig.context->caps().enabled.shader_float16) SKIP("no float16 compute");
  for (const exact::Size fusion : {exact::Size{64, 96}, exact::Size{96, 64}})
    check_flow(rig, fusion, {.tokens = 60., .flow = 45.}, nullptr);
}

TEST_CASE("GMFSS: the flow of the pair on matrix units against the same one in double",
          "[vk_backend][gmfss][.coopmat]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  const DeviceProfile profile = profile_device(*rig.context);
  if (!profile.matrix_lanes) SKIP("no matrix kernels for this card and this driver");
  for (const exact::Size fusion : {exact::Size{64, 96}, exact::Size{96, 160}, exact::Size{192, 128}})
    check_flow(rig, fusion, {.tokens = 40., .flow = 30.}, &profile);
}

TEST_CASE("GMFSS: the flow of the pair by the columns of matrix units against the same one in double",
          "[vk_backend][gmfss][.coopmat]") {
  NetRig rig = make_net_rig();
  require_f16(rig);
  DeviceProfile profile = profile_device(*rig.context);
  // The kernels run on any card with the products: on NVIDIA's, whose lanes hold no column, through shared
  // memory.
  if (profile.matrix_lanes) profile.matrix_columns = MatrixColumns::Stored;
  profile.matrix_lanes = false;
  if (profile.matrix_columns == MatrixColumns::None) SKIP("no matrix kernels for this card and this driver");
  const DeviceProfile offered = profile;
  const auto check = [&](MatrixColumns columns, bool bytes, const Bounds& bounds) {
    profile.matrix_columns = columns;
    profile.matrix_bytes = bytes;
    for (const exact::Size fusion : {exact::Size{64, 96}, exact::Size{96, 160}, exact::Size{192, 128}})
      check_flow(rig, fusion, bounds, &profile);
  };
  check(MatrixColumns::Stored, false, {.tokens = 55., .flow = 45.});
  check(offered.matrix_columns, false, {.tokens = 55., .flow = 45.});
  // Queries and keys in 8 bits: the floors of the lanes, which compare them so.
  if (offered.matrix_bytes) check(offered.matrix_columns, true, {.tokens = 40., .flow = 30.});
}

}  // namespace kirari::gpu::vk::test
