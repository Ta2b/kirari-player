// The resident convolutions (kernels/conv/net.h) on the card, without a model: each kernel alone against the
// same convolution in double (conv_reference.h), at sizes that are not whole tiles; then a network that goes
// down the image by bands against itself layer by layer, to the bit. From the RTX 30 on.
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "node_parity.h"
#include "onnx/gmfss_grid.h"

namespace kirari::test {
namespace {

namespace resident = gpu::cuda::resident;
namespace bands = gpu::cuda::bands;
using resident::Form;
using resident::Kind;

// The sums in f16 of random numbers, the worst case: their rounding errors are as large, relative to the
// result, as they can be. A picture and trained weights stay ten to twenty times under.
constexpr double kNmse = 5e-5;

class Lane {
 public:
  Lane() { REQUIRE(cudaStreamCreate(&stream_) == cudaSuccess); }
  ~Lane() { static_cast<void>(cudaStreamDestroy(stream_)); }
  Lane(const Lane&) = delete;
  Lane& operator=(const Lane&) = delete;
  cudaStream_t get() const { return stream_; }
  void wait() const { REQUIRE(cudaStreamSynchronize(stream_) == cudaSuccess); }

 private:
  cudaStream_t stream_ = nullptr;
};

Layout layout_of(Form form) {
  return form == Form::kGroups ? Layout::kGroups : form == Form::kPlanes ? Layout::kPlanes : Layout::kPixels;
}

// --- A network on the card ---

struct Step {
  onnx::GmfssGridConv conv;
  int from = 0, skip = -1, to = 0;
};

// The outputs of a network whose first tensors are given, in halves as the card wrote them.
struct Ran {
  std::vector<std::vector<std::uint16_t>> outputs;
  std::size_t chains = 0, waves = 0;
};

Ran run(const bands::Card& card, const std::vector<resident::Tensor>& tensors, const std::vector<Step>& steps,
        const std::vector<Values>& inputs) {
  const Lane lane;
  std::string error;
  std::vector<resident::Layer> layers;
  for (const Step& s : steps) {
    const resident::Tensor &from = tensors[static_cast<std::size_t>(s.from)],
                           &to = tensors[static_cast<std::size_t>(s.to)];
    resident::Layer& layer = layers.emplace_back();
    layer.from = s.from, layer.skip = s.skip, layer.to = s.to;
    layer.unit = resident::make_unit({.kind = from.form == Form::kPlanes ? Kind::kImage
                                              : s.conv.transposed        ? Kind::kDouble
                                              : s.conv.stride == 2       ? Kind::kHalf
                                                                         : Kind::kSame,
                                      .cin = s.conv.cin,
                                      .cout = s.conv.cout,
                                      .weights = &s.conv.weights,
                                      .bias = &s.conv.bias,
                                      .in_slope = s.conv.in_slope,
                                      .out_slope = s.conv.out_slope,
                                      .more = s.skip >= 0,
                                      .ih = from.height,
                                      .iw = from.width,
                                      .ow = to.width},
                                     card, lane.get(), error);
    INFO(error);
    REQUIRE(layer.unit != nullptr);
  }
  resident::Net net;
  net.plan(tensors, std::move(layers), card);

  // What a kernel reads outside of its input would show: the area starts full of NaN.
  gpu::cuda::DeviceBuffer area;
  REQUIRE(area.allocate(static_cast<std::size_t>(net.bytes())) == cudaSuccess);
  REQUIRE(cudaMemset(area.as<void>(), 0xff, static_cast<std::size_t>(net.bytes())) == cudaSuccess);
  char* const base = area.as<char>();
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const std::vector<std::uint16_t> halves =
        packed(inputs[i], layout_of(tensors[i].form), tensors[i].channels);
    REQUIRE(cudaMemcpy(base + net.offset(static_cast<int>(i)), halves.data(), halves.size() * 2,
                       cudaMemcpyHostToDevice) == cudaSuccess);
  }
  net.run(lane.get(), base, {});
  REQUIRE(cudaGetLastError() == cudaSuccess);
  lane.wait();

  Ran ran{.outputs = {}, .chains = net.chains().size()};
  for (const bands::Plan& chain : net.chains()) ran.waves += chain.waves.size();
  for (std::size_t t = 0; t < tensors.size(); ++t) {
    if (!tensors[t].after) continue;
    std::vector<std::uint16_t>& halves = ran.outputs.emplace_back(
        static_cast<std::size_t>(tensors[t].height) * static_cast<std::size_t>(tensors[t].width) *
        static_cast<std::size_t>(tensors[t].channels));
    REQUIRE(cudaMemcpy(halves.data(), base + net.offset(static_cast<int>(t)), halves.size() * 2,
                       cudaMemcpyDeviceToHost) == cudaSuccess);
  }
  return ran;
}

// --- Each kernel ---

struct Layer {
  std::string name;
  int cin = 0, cout = 0, stride = 1;
  bool transposed = false;
  float in_slope = 1.F, out_slope = 1.F;
  bool more = false;
  Form form = Form::kPixels;  // of the input
};

// Every shape and every variant the networks take.
std::vector<Layer> layers() {
  std::vector<Layer> all;
  // The variants of the Winograd: activation of the input, residual, activation of the output.
  for (int v = 0; v < 8; ++v)
    all.push_back({.name = std::format("same.64.64.{}", v),
                   .cin = 64,
                   .cout = 64,
                   .in_slope = (v & 1) != 0 ? .25F : 1.F,
                   .out_slope = (v & 4) != 0 ? .125F : 1.F,
                   .more = (v & 2) != 0});
  // Several pieces of inputs, launched one after the other, and of outputs, side by side.
  all.push_back({.name = "same.64.128", .cin = 64, .cout = 128, .out_slope = .125F, .more = true});
  all.push_back({.name = "same.128.64.groups",
                 .cin = 128,
                 .cout = 64,
                 .in_slope = .25F,
                 .out_slope = .125F,
                 .form = Form::kGroups});
  all.push_back(
      {.name = "same.192.192", .cin = 192, .cout = 192, .in_slope = .25F, .out_slope = .125F, .more = true});
  // The strips: with both activations, and with none.
  for (const bool plain : {false, true}) {
    const float in = plain ? 1.F : .25F, out = plain ? 1.F : .125F;
    const auto strip = [&](std::string name, int cin, int cout, int stride, bool transposed) {
      all.push_back({.name = std::move(name) + (plain ? ".plain" : ""),
                     .cin = cin,
                     .cout = cout,
                     .stride = stride,
                     .transposed = transposed,
                     .in_slope = in,
                     .out_slope = out});
    };
    strip("same.14.64", 14, 64, 1, false);
    strip("same.64.2", 64, 2, 1, false);
    strip("half.64.128", 64, 128, 2, false);
    strip("half.128.192", 128, 192, 2, false);
    strip("double.128.64", 128, 64, 2, true);
    strip("double.192.128", 192, 128, 2, true);
    all.push_back({.name = std::string("image.3.64") + (plain ? ".plain" : ""),
                   .cin = 3,
                   .cout = 64,
                   .stride = 2,
                   .in_slope = in,
                   .out_slope = out,
                   .form = Form::kPlanes});
  }
  return all;
}

void check_layer(const bands::Card& card, const Layer& layer, int height, int width, unsigned seed) {
  Draw draw(seed);
  const onnx::GmfssGridConv conv =
      draw.conv(layer.cin, layer.cout, layer.stride, layer.transposed, layer.in_slope, layer.out_slope);
  const int ih = layer.transposed ? height / 2 : height * layer.stride,
            iw = layer.transposed ? width / 2 : width * layer.stride;
  std::vector<Values> inputs{draw.values(ih, iw, layer.cin, 1.F)};
  std::vector<resident::Tensor> tensors{
      {.height = ih,
       .width = iw,
       .channels = layer.form == Form::kPlanes ? layer.cin : resident::padded(layer.cin),
       .form = layer.form,
       .before = true}};
  if (layer.more) {
    inputs.push_back(draw.values(height, width, layer.cout, 1.F));
    tensors.push_back(
        {.height = height, .width = width, .channels = resident::padded(layer.cout), .before = true});
  }
  const auto to = static_cast<int>(tensors.size());
  tensors.push_back(
      {.height = height, .width = width, .channels = resident::padded(layer.cout), .after = true});

  const Ran got = run(card, tensors, {{.conv = conv, .skip = layer.more ? 1 : -1, .to = to}}, inputs);
  const Values want = convolved(conv, inputs[0], layer.more ? &inputs[1] : nullptr);
  const Values values = unpacked(got.outputs[0], Layout::kPixels, height, width,
                                 tensors[static_cast<std::size_t>(to)].channels);
  std::vector<double> kept;  // without the padding of the channels
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < layer.cout; ++c) kept.push_back(values.at(y, x, c));
  check_node(std::format("conv.resident.{}.{}x{}", layer.name, width, height), kept, want.v, kNmse);
}

}  // namespace

TEST_CASE("Resident convolutions: each kernel against the convolution in double",
          "[backend_cuda][cuda][resident][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  if (!resident::supported()) SKIP("before the RTX 30: other kernels");
  bands::Card card;
  std::string error;
  REQUIRE(resident::read_card(card, error));
  unsigned seed = 1;
  for (const Layer& layer : layers()) {
    CAPTURE(layer.name);
    check_layer(card, layer, 22, 150, seed++);  // several tiles, the last ones incomplete
    check_layer(card, layer, 8, 20, seed++);    // narrower than a tile
  }
}

TEST_CASE("Resident convolutions: a network by bands gives what its layers give one by one",
          "[backend_cuda][cuda][resident][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  if (!resident::supported()) SKIP("before the RTX 30: other kernels");
  // Two scales, every kind of layer, residuals from near and far.
  constexpr int kHeight = 104, kWidth = 160;
  Draw draw(7);
  std::vector<resident::Tensor> tensors;
  const auto tensor = [&](int level, int channels) {
    tensors.push_back({.height = kHeight >> level, .width = kWidth >> level, .channels = channels});
    return static_cast<int>(tensors.size()) - 1;
  };
  const int head = tensor(0, 16), side = tensor(1, 128);
  tensors[static_cast<std::size_t>(head)].before = tensors[static_cast<std::size_t>(side)].before = true;
  tensors[static_cast<std::size_t>(side)].form = Form::kGroups;
  std::vector<Step> steps;
  const auto then = [&](onnx::GmfssGridConv conv, int from, int skip, int level) {
    const int to = tensor(level, resident::padded(conv.cout));
    steps.push_back({.conv = std::move(conv), .from = from, .skip = skip, .to = to});
    return to;
  };
  const int a = then(draw.conv(9, 64, 1, false, 1.F, .25F), head, -1, 0);
  const int b = then(draw.conv(64, 64, 1, false, .25F, .125F), a, a, 0);
  const int c = then(draw.conv(64, 128, 2, false, .25F, .125F), b, -1, 1);
  const int d = then(draw.conv(128, 128, 1, false, .25F, .125F), side, c, 1);
  const int e = then(draw.conv(128, 128, 1, false, 1.F, .125F), d, c, 1);
  const int f = then(draw.conv(128, 64, 2, true, .25F), e, -1, 0);
  const int g = then(draw.conv(64, 64, 1, false, .25F, .125F), f, b, 0);
  const int h = then(draw.conv(64, 2), g, -1, 0);
  tensors[static_cast<std::size_t>(h)].after = tensors[static_cast<std::size_t>(d)].after = true;
  std::vector<Values> inputs{draw.values(kHeight, kWidth, 9, 1.F),
                             draw.values(kHeight / 2, kWidth / 2, 128, 1.F)};

  // Cards that would hold nothing in their L2, then a part of the network, with a slow memory.
  const Ran alone = run({.cache = 0, .sms = 4, .memory = 2.}, tensors, steps, inputs);
  CHECK(alone.chains == steps.size());
  CHECK(alone.waves == steps.size());
  for (const std::int64_t cache : {std::int64_t{1} << 20, std::int64_t{2} << 20}) {
    CAPTURE(cache);
    const Ran ran = run({.cache = cache, .sms = 4, .memory = 2.}, tensors, steps, inputs);
    CAPTURE(ran.chains, ran.waves);
    CHECK(ran.chains < steps.size());
    CHECK(ran.waves > ran.chains);
    CHECK(ran.outputs == alone.outputs);
  }

  onnx::GmfssGrid grid;
  grid.tensors.resize(tensors.size());
  for (Step& s : steps)
    grid.steps.push_back({.conv = std::move(s.conv), .from = s.from, .skip = s.skip, .to = s.to});
  replay(grid, inputs);
  const Values got = unpacked(alone.outputs.back(), Layout::kPixels, kHeight, kWidth, 8);
  std::vector<double> kept;
  for (int y = 0; y < kHeight; ++y)
    for (int x = 0; x < kWidth; ++x)
      for (int i = 0; i < 2; ++i) kept.push_back(got.at(y, x, i));
  check_node("conv.resident.network", kept, inputs.back().v, 4. * kNmse);
}

}  // namespace kirari::test
