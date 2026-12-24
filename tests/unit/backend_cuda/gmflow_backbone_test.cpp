// GMFlow's CNN backbone on the card (nets/gmflow/net.h), without a model: the plan of GMFlow's encoder at
// random weights, against the same convolutions, InstanceNorms and residuals in double. Then the pair that
// follows, which keeps the features of the image they share.
#include "onnx/gmflow_backbone.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "conv_reference.h"
#include "fenced.h"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "node_parity.h"

namespace kirari::test {
namespace {

using gpu::cuda::GmflowBackboneNet;
using onnx::GmflowBackbone;
using onnx::GmflowConv;
using onnx::GmflowOp;
using onnx::GmflowOpKind;
using onnx::GmflowRead;

constexpr std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}

// --- Plan ---

// GMFlow's encoder: a 7 × 7, six residual blocks of 64, 96 and 128 channels, a 1 × 1, the trident.
class Encoder {
 public:
  GmflowBackbone b;

  Encoder() {
    b.stem_input = onnx::GmflowStemInput::kNormalizeF16;
    b.pad = {.485F, .456F, .406F};
    b.deviation = {.229F, .224F, .225F};
    for (std::array<float, 3>* const values : {&b.pad, &b.deviation})
      for (float& v : *values) v = kernels::ref::half_to_float(kernels::ref::float_to_half(v));
    b.image = tensor(0, 3);
    GmflowRead x = conv({.tensor = b.image}, 64, 7, 2, true);
    x = block(block(x, 64, 1), 64, 1);
    x = block(block(x, 96, 2), 96, 1);
    x = block(block(x, 128, 1), 128, 1);
    x = conv(x, 128, 1, 1, false);
    b.quarter = conv(x, 128, 3, 1, false).tensor;
    b.eighth = tensor(3, 128);
    GmflowOp second = b.ops.back();
    second.stride = 2;
    second.out = b.eighth;
    b.ops.push_back(second);
  }

 private:
  int tensor(int level, int channels) {
    b.tensors.push_back({.level = level, .channels = channels});
    return static_cast<int>(b.tensors.size()) - 1;
  }
  GmflowRead conv(GmflowRead in, int outputs, int kernel, int stride, bool normed) {
    const onnx::GmflowTensor from = b.tensors[at(in.tensor)];
    // Weights such that the output varies as much as the input.
    const int inputs = kernel * kernel * from.channels;
    GmflowConv& c = b.convs.emplace_back();
    c.kernel = kernel;
    c.cin = from.channels;
    c.cout = outputs;
    c.weights = draw_.numbers(at(inputs * outputs), static_cast<float>(std::sqrt(3. / inputs)));
    c.bias = draw_.numbers(at(outputs), .5F);
    const int out = tensor(from.level + stride - 1, outputs), stats = normed ? b.stats++ : -1;
    b.ops.push_back({.conv = static_cast<int>(b.convs.size()) - 1,
                     .stride = stride,
                     .in = in,
                     .out = out,
                     .stats = stats});
    return {.tensor = out, .stats = stats, .relu = normed};
  }
  GmflowRead block(GmflowRead x, int channels, int stride) {
    const GmflowRead in = conv(conv(x, channels, 3, stride, true), channels, 3, 1, true);
    GmflowRead skip = x;
    const onnx::GmflowTensor from = b.tensors[at(x.tensor)];
    if (from.channels != channels) {
      skip = conv(x, channels, 1, stride, true);
      skip.relu = false;
    }
    const int out = tensor(from.level + stride - 1, channels);
    b.ops.push_back({.kind = GmflowOpKind::kBlockEnd, .in = in, .skip = skip, .out = out});
    return {.tensor = out};
  }

  Draw draw_{51};
};

// --- Reference ---

Values convolved(const GmflowConv& c, int stride, const Values& in) {
  Values out(in.height / stride, in.width / stride, c.cout);
  const int border = c.kernel / 2, taps = c.kernel * c.kernel;
  // By input then output: the inner loop adds to all the outputs of a pixel.
  std::vector<double> w(at(taps * c.cin * c.cout));
  for (int o = 0; o < c.cout; ++o)
    for (int t = 0; t < taps; ++t)
      for (int i = 0; i < c.cin; ++i)
        w[at((t * c.cin + i) * c.cout + o)] = static_cast<double>(c.weights[at((o * taps + t) * c.cin + i)]);
  for (int y = 0; y < out.height; ++y)
    for (int x = 0; x < out.width; ++x) {
      double* const to = &out.at(y, x, 0);
      for (int o = 0; o < c.cout; ++o) to[o] = static_cast<double>(c.bias[at(o)]);
      for (int t = 0; t < taps; ++t) {
        const int row = y * stride + t / c.kernel - border, column = x * stride + t % c.kernel - border;
        if (row < 0 || row >= in.height || column < 0 || column >= in.width) continue;
        for (int i = 0; i < c.cin; ++i) {
          const double v = in.at(row, column, i);
          const double* const from = w.data() + at((t * c.cin + i) * c.cout);
          for (int o = 0; o < c.cout; ++o) to[o] += v * from[o];
        }
      }
    }
  return out;
}

// x as `read` asks for it.
Values seen(const GmflowBackbone& b, const std::vector<Values>& tensors, const GmflowRead& read) {
  Values x = tensors[at(read.tensor)];
  if (read.stats < 0) return x;
  const auto pixels = static_cast<double>(x.height * x.width);
  for (int c = 0; c < x.channels; ++c) {
    double mean = 0., variance = 0.;
    for (std::size_t i = at(c); i < x.v.size(); i += at(x.channels)) mean += x.v[i] / pixels;
    for (std::size_t i = at(c); i < x.v.size(); i += at(x.channels))
      variance += (x.v[i] - mean) * (x.v[i] - mean) / pixels;
    for (std::size_t i = at(c); i < x.v.size(); i += at(x.channels)) {
      x.v[i] = (x.v[i] - mean) / std::sqrt(variance + static_cast<double>(b.epsilon));
      if (read.relu) x.v[i] = std::max(x.v[i], 0.);
    }
  }
  return x;
}

// The two outputs for an image, [plane][row][column].
struct Features {
  Values quarter, eighth;
};
Features replay(const GmflowBackbone& b, const std::vector<float>& image, int height, int width) {
  std::vector<Values> tensors(b.tensors.size());
  Values& x = tensors[at(b.image)] = Values(height, width, 3);
  for (int y = 0; y < height; ++y)
    for (int column = 0; column < width; ++column)
      for (int c = 0; c < 3; ++c)
        x.at(y, column, c) = (static_cast<double>(image[at((c * height + y) * width + column)]) -
                              static_cast<double>(b.pad[at(c)])) /
                             static_cast<double>(b.deviation[at(c)]);
  for (const GmflowOp& op : b.ops) {
    Values in = seen(b, tensors, op.in);
    if (op.kind == GmflowOpKind::kConv) {
      tensors[at(op.out)] = convolved(b.convs[at(op.conv)], op.stride, in);
      continue;
    }
    const Values skip = seen(b, tensors, op.skip);
    for (std::size_t i = 0; i < in.v.size(); ++i) in.v[i] = std::max(in.v[i] + skip.v[i], 0.);
    tensors[at(op.out)] = std::move(in);
  }
  return {std::move(tensors[at(b.quarter)]), std::move(tensors[at(b.eighth)])};
}

// --- Card ---

struct Images {
  std::vector<float> first, second;
};

class Run {
 public:
  Run(const GmflowBackboneNet& net, int height, int width)
      : net_(&net), height_(height), width_(width), quarter_(kPair * area(4)), eighth_(kPair * area(8)) {}

  void pair(const Images& images, bool follows) {
    std::vector<float> both = images.first;
    both.insert(both.end(), images.second.begin(), images.second.end());
    const FencedHalves in(both);
    features_.quarter = quarter_.get();
    features_.eighth = eighth_.get();
    REQUIRE(net_->run(nullptr, in.get(), features_, follows) == cudaSuccess);
  }
  void check(const std::string& name, const Features& first, const Features& second, double most) const {
    const std::vector<std::uint16_t> quarter = quarter_.read(), eighth = eighth_.read();
    for (int image = 0; image < 2; ++image) {
      const Features& want = image == 0 ? first : second;
      const Values q = part(quarter, image ^ static_cast<int>(features_.quarter_swapped), 4);
      check_node(name + ".quarter", q.v, want.quarter.v, most);
      Values e(height_ / 8, width_ / 8, kChannels);
      if (features_.eighth_from_quarter)
        for (int y = 0; y < e.height; ++y)
          for (int x = 0; x < e.width; ++x)
            for (int c = 0; c < kChannels; ++c) e.at(y, x, c) = q.at(2 * y, 2 * x, c);
      else
        e = part(eighth, image, 8);
      check_node(name + ".eighth", e.v, want.eighth.v, most);
    }
  }

 private:
  static constexpr int kChannels = onnx::kGmflowMaxChannels;
  static constexpr std::size_t kPair = 2;

  std::size_t area(int down) const { return at(height_ / down * (width_ / down) * kChannels); }
  Values part(const std::vector<std::uint16_t>& pair, int image, int down) const {
    return unpacked(std::span(pair).subspan(at(image) * area(down), area(down)), Layout::kPixels,
                    height_ / down, width_ / down, kChannels);
  }

  const GmflowBackboneNet* net_;
  int height_, width_;
  FencedHalves quarter_, eighth_;
  gpu::cuda::GmflowFeatures features_;
};

}  // namespace

TEST_CASE("Native GMFlow: the backbone at random weights against its convolutions in double",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  const Encoder encoder;
  // Tiles cut by the borders on both sides, then whole ones, on more tiles than SMs.
  for (const auto& [height, width] : {std::pair{32, 32}, std::pair{64, 96}, std::pair{160, 256}}) {
    std::array<std::vector<float>, 3> images;
    std::array<Features, 3> want;
    Draw draw(52);
    for (std::size_t i = 0; i < images.size(); ++i) {
      images[i] = draw.numbers(at(3 * height * width), .5F);
      for (float& v : images[i]) v += .5F;
      want[i] = replay(encoder.b, images[i], height, width);
    }
    for (const bool direct : {false, true}) {
      // Measured at these weights: 5.0e-5 at most by Winograd on an L4, 1.2e-5 by direct sums on a T4.
      const double most = direct ? 3e-5 : 1e-4;
      std::string error;
      const auto net = GmflowBackboneNet::create(encoder.b, height, width, error, direct);
      INFO(error);
      REQUIRE(net != nullptr);
      const std::string name = std::string("gmflow.backbone") + (direct ? ".direct." : ".") +
                               std::to_string(height) + "x" + std::to_string(width);
      Run run(*net, height, width);
      run.pair({images[0], images[1]}, false);
      run.check(name, want[0], want[1], most);
      run.pair({images[1], images[2]}, true);
      run.check(name + ".follows", want[1], want[2], most);
      run.pair({images[2], images[0]}, true);
      run.check(name + ".again", want[2], want[0], most);
    }
  }
}

}  // namespace kirari::test
