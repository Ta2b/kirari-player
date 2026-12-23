// The kernels that link the blocks of RIFE in the CUDA backend (docs/engines.md, "RIFE's assembly", "Second
// convolutions and heads"), without a model, for the catalogue's two splits (4.25: 8, 8, 4, 2, 1; 4.22 lite:
// 8, 4, 2, 1): the encoder, the assembly of each block with the tables it reads, the heads with the tables
// they write, the end of the network. Random data, against the same steps in double
// (kernels/ref/rife_fused.h, conv_reference.h).
#include "kernels/ref/rife_fused.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <format>
#include <functional>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/nets/rife/encoder.h"
#include "gpu/nvidia/nets/rife/frames.h"
#include "gpu/nvidia/nets/rife/glue.h"
#include "gpu/nvidia/nets/rife/head.h"
#include "gpu/nvidia/nets/rife/image.h"
#include "gpu/nvidia/nets/rife/tables.h"
#include "kernels/ref/half.h"
#include "kernels/spec/rife_fused.h"
#include "kernels/spec/warp.h"
#include "node_parity.h"
#include "onnx/gmfss_grid.h"

namespace kirari::test {
namespace {

namespace cuda = gpu::cuda;
namespace rife = gpu::cuda::rife;
using kernels::RifeFusedPlan;
using kernels::ref::RifeFusedState;

constexpr RifeFusedPlan kV425{.blocks = 5, .reduce = {8, 8, 4, 2, 1}};
constexpr RifeFusedPlan kV422{.blocks = 4, .reduce = {8, 4, 2, 1}};
constexpr float kSlope = .2F;

// The largest NMSE of the output of an assembly: the texture units round positions to 1/256 of a texel, which
// leaves up to 9e-6 on white noise, the hardest image there is; f16 sums add less than 1e-6 to it.
constexpr double kAssembly = 1.2e-5;
// Of a head: by Winograd in f16, then of the direct products in f32, whose outputs are rounded to f16 anyway.
constexpr double head_tolerance(int inputs) {
  return inputs < 96 ? 2e-6 : 2e-7;
}
// Of the created image, warped on white noise by a flow rounded to f16: 74.5 dB on an L4.
constexpr double kImageDb = 70.0;

// --- Data ---

class Device {
 public:
  explicit Device(std::size_t bytes) { REQUIRE(cudaMalloc(&ptr_, bytes) == cudaSuccess); }
  ~Device() { cudaFree(ptr_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void* get() const { return ptr_; }

 private:
  void* ptr_ = nullptr;
};

template <class T>
void send(void* device, const std::vector<T>& values) {
  REQUIRE(cudaMemcpy(device, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice) ==
          cudaSuccess);
}
template <class T>
std::vector<T> read(const void* device, std::size_t count) {
  std::vector<T> values(count);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(values.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
  return values;
}

std::vector<double> download_half(const void* device, std::size_t count) {
  const std::vector<std::uint16_t> half = read<std::uint16_t>(device, count);
  std::vector<double> out(count);
  std::ranges::transform(half, out.begin(),
                         [](std::uint16_t v) { return static_cast<double>(kernels::ref::half_to_float(v)); });
  return out;
}

double as_half(double v) {
  return static_cast<double>(kernels::ref::round_to_half(static_cast<float>(v)));
}
void upload_half(void* device, const std::vector<double>& values) {
  std::vector<std::uint16_t> half(values.size());
  std::ranges::transform(values, half.begin(),
                         [](double v) { return kernels::ref::float_to_half(static_cast<float>(v)); });
  send(device, half);
}

double psnr_of(const std::vector<double>& got, const std::vector<double>& want) {
  REQUIRE(got.size() == want.size());
  double square = 0.0;
  double peak = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    square += (got[i] - want[i]) * (got[i] - want[i]);
    peak = std::max(peak, std::abs(want[i]));
  }
  return square == 0.0 ? 200.0 : 10.0 * std::log10(peak * peak * static_cast<double>(got.size()) / square);
}

// Planes to a tensor by pixels, and back.
Values by_pixels(const std::vector<double>& planes, int height, int width, int channels) {
  Values out(height, width, channels);
  std::size_t from = 0;
  for (int c = 0; c < channels; ++c)
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) out.at(y, x, c) = planes[from++];
  return out;
}
std::vector<double> by_planes(const Values& values) {
  std::vector<double> out;
  out.reserve(values.v.size());
  for (int c = 0; c < values.channels; ++c)
    for (int y = 0; y < values.height; ++y)
      for (int x = 0; x < values.width; ++x) out.push_back(values.at(y, x, c));
  return out;
}

cuda::RifeNativeConv native(const onnx::GmfssGridConv& conv) {
  cuda::RifeNativeConv out{.transposed = conv.transposed,
                           .cin = conv.cin,
                           .cout = conv.cout,
                           .stride = conv.stride,
                           .weights = conv.weights,
                           .bias = conv.bias,
                           .slope = {},
                           .scale = {}};
  if (conv.out_slope != 1.F) out.slope.assign(static_cast<std::size_t>(conv.cout), conv.out_slope);
  return out;
}

// --- A pass ---

// Random images and encodings, among the values the textures hold (ten bits, sixteen signed ones over the
// scale), and random outputs of the blocks: flows of a few pixels once multiplied by the reduction.
RifeFusedState random_state(const RifeFusedPlan& plan, int h, int w, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> colour(0, 1023), encoding(-4096, 4096);
  std::uniform_real_distribution<double> spread(-0.6, 0.6);
  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  RifeFusedState state{.plan = plan, .height = h, .width = w};
  state.input.assign(11 * area, 0.0);
  std::generate_n(state.input.begin(), 6 * area, [&] { return colour(rng) / 1023.0; });
  std::fill_n(state.input.begin() + static_cast<std::ptrdiff_t>(6 * area), area, 0.3125);
  state.encode.resize(8 * area);
  std::ranges::generate(state.encode,
                        [&] { return encoding(rng) / 32767.0 * static_cast<double>(rife::kEncodingScale); });
  for (int k = 0; k < plan.blocks; ++k) {
    std::vector<double>& y =
        state.y.emplace_back(static_cast<std::size_t>(kernels::rife_fused_y(plan, k, h, w).elements()));
    std::ranges::generate(y, [&] { return as_half(spread(rng)); });
  }
  return state;
}

// The texels of the image n of a state and of its encoding.
void store(const rife::Frame& frame, const RifeFusedState& s, std::size_t n) {
  const std::size_t area = static_cast<std::size_t>(s.height) * static_cast<std::size_t>(s.width);
  std::array<std::vector<std::uint32_t>, rife::kTextures> texels;
  for (auto& plane : texels) plane.resize(area);
  const auto sixteen = [&](std::size_t channel, std::size_t i) {
    const double v = s.encode[(4 * n + channel) * area + i] / static_cast<double>(rife::kEncodingScale);
    return static_cast<std::uint32_t>(std::lround(v * 32767.0)) & 0xffffU;
  };
  for (std::size_t i = 0; i < area; ++i) {
    texels[0][i] = 3U << 30U;
    for (std::size_t c = 0; c < 3; ++c)
      texels[0][i] |= static_cast<std::uint32_t>(std::lround(s.input[(3 * n + c) * area + i] * 1023.0))
                      << (10U * c);
    for (std::size_t k = 0; k < 2; ++k) texels[k + 1][i] = sixteen(2 * k, i) | sixteen(2 * k + 1, i) << 16U;
  }
  for (std::size_t k = 0; k < texels.size(); ++k) send(frame.texels[k], texels[k]);
}

// The output of a block as the ones after it read it, four texels to a pixel: the channel
// 4c + 2 (row & 1) + (column & 1) of the pixel is the channel c of the texel.
Values as_texels(const Values& y) {
  Values z(2 * y.height, 2 * y.width, y.channels / 4);
  for (int row = 0; row < z.height; ++row)
    for (int column = 0; column < z.width; ++column)
      for (int c = 0; c < z.channels; ++c)
        z.at(row, column, c) = y.at(row / 2, column / 2, 4 * c + 2 * (row & 1) + (column & 1));
  return z;
}
Values channels_of(const Values& from, int first, int count) {
  Values out(from.height, from.width, count);
  for (std::size_t i = 0; i < out.v.size(); ++i) {
    const std::size_t pixel = i / static_cast<std::size_t>(count), c = i % static_cast<std::size_t>(count);
    out.v[i] = from.v[pixel * static_cast<std::size_t>(from.channels) + static_cast<std::size_t>(first) + c];
  }
  return out;
}

// What the head of a block gives to the ones after it, in the order of its texels.
struct Given {
  Values flow, mask, features;
};
Given given(const Values& y) {
  const Values z = as_texels(y);
  return {.flow = channels_of(z, 0, 4), .mask = channels_of(z, 4, 1), .features = channels_of(z, 5, 8)};
}

// The tables of a pass on the card.
class TablesOnCard {
 public:
  TablesOnCard(int h, int w)
      : height_(h),
        width_(w),
        features_(points(2) * 8 * sizeof(std::uint16_t)),
        mask_(points(2) * sizeof(std::uint16_t)) {
    for (int j = 0; j < rife::kFlowTables; ++j) {
      const int scale = rife::table_scale(j);
      flows_.push_back(std::make_unique<Device>(points(scale) * 4 * sizeof(std::uint16_t)));
      tables_.flow[j] = {.data = flows_.back()->get(), .height = h / scale, .width = w / scale};
    }
    tables_.features = features_.get();
    tables_.mask = mask_.get();
  }

  const rife::Tables& get() const { return tables_; }

  // The output of the block k, as its head leaves it.
  void add(const RifeFusedState& s, int k) {
    const auto i = static_cast<std::size_t>(k);
    const kernels::FusedDims dims = kernels::rife_fused_y(s.plan, k, s.height, s.width);
    Given out = given(by_pixels(s.y[i], dims.height, dims.width, dims.channels));
    if (k > 0 && s.plan.reduce[i - 1] == s.plan.reduce[i])
      std::ranges::transform(out.flow.v, flow_.v, out.flow.v.begin(), std::plus{});
    write(s.plan.reduce[i], out);
    flow_ = std::move(out.flow);
  }
  void write(int reduce, const Given& values) {
    upload_half(tables_.flow[rife::table_of(reduce)].data, values.flow.v);
    upload_half(tables_.mask, values.mask.v);
    upload_half(tables_.features, values.features.v);
  }

 private:
  std::size_t points(int scale) const {
    return static_cast<std::size_t>(height_ / scale) * static_cast<std::size_t>(width_ / scale);
  }

  int height_, width_;
  std::vector<std::unique_ptr<Device>> flows_;
  Device features_, mask_;
  rife::Tables tables_;
  Values flow_;  // of the last block
};

// --- Assembly ---

// The first convolution of a block, its weights such that every channel of its input counts as much.
onnx::GmfssGridConv first_conv(Draw& draw, const Values& in, int outputs) {
  onnx::GmfssGridConv conv = draw.conv(in.channels, outputs, 2, false, 1.F, kSlope);
  std::vector<double> energy(static_cast<std::size_t>(in.channels), 1e-12);
  for (std::size_t i = 0; i < in.v.size(); ++i) energy[i % energy.size()] += in.v[i] * in.v[i];
  for (std::size_t i = 0; i < conv.weights.size(); ++i)
    conv.weights[i] *=
        static_cast<float>(.5 / std::sqrt(energy[i % energy.size()] * static_cast<double>(energy.size()) /
                                          static_cast<double>(in.v.size())));
  return conv;
}

void check_assembly(const RifeFusedPlan& plan, int h, int w, std::uint32_t seed) {
  constexpr std::array<int, kernels::kFusedMaxBlocks> k425{96, 64, 48, 32, 16}, k422{96, 64, 32, 16, 0};
  const RifeFusedState state = random_state(plan, h, w, seed);
  cudaError_t error = cudaSuccess;
  const auto frames = rife::Frames::create(h, w, error);
  REQUIRE(frames != nullptr);
  store(frames->at(0), state, 0);
  store(frames->at(1), state, 1);
  const Device time(sizeof(std::uint16_t));
  upload_half(time.get(), {state.input[6 * static_cast<std::size_t>(h) * static_cast<std::size_t>(w)]});
  TablesOnCard tables(h, w);
  Draw draw(seed);
  for (int k = 0; k < plan.blocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    const kernels::FusedDims dims = kernels::rife_fused_x(plan, k, h, w);
    const Values x =
        by_pixels(kernels::ref::rife_fused_block_input(state, k), dims.height, dims.width, dims.channels);
    const onnx::GmfssGridConv conv = first_conv(draw, x, (plan.blocks == 5 ? k425 : k422)[i]);
    const Values want = convolved(conv, x, nullptr);
    INFO(std::format("{} blocks, {}x{}, block {}", plan.blocks, w, h, k));
    const auto glue =
        rife::Glue::create(native(conv), plan.reduce[i], k == 0 ? 0 : plan.reduce[i - 1], nullptr, error);
    INFO(cudaGetErrorString(error));
    REQUIRE(glue != nullptr);
    const Device out(want.v.size() * sizeof(std::uint16_t));
    REQUIRE(glue->run(nullptr,
                      {.a = &frames->at(0), .b = &frames->at(1), .time = time.get(), .tables = tables.get()},
                      h, w, out.get()) == cudaSuccess);
    check_node(std::format("rife.assembly.{}.{}", plan.blocks, k), download_half(out.get(), want.v.size()),
               want.v, kAssembly);
    if (k + 1 < plan.blocks) tables.add(state, k);
  }
}

// --- Heads ---

// A chain that gives what it is given: its only layer adds nothing. A head reads the output of a chain.
std::unique_ptr<cuda::residual::Chain> carrying(const Values& values) {
  const auto channels = static_cast<std::size_t>(values.channels);
  const std::vector<cuda::RifeNativeConv> layer{{.cin = values.channels,
                                                 .cout = values.channels,
                                                 .weights = std::vector<float>(9 * channels * channels),
                                                 .bias = std::vector<float>(channels),
                                                 .slope = std::vector<float>(channels, 1.F),
                                                 .scale = std::vector<float>(channels)}};
  cudaError_t error = cudaSuccess;
  auto chain = cuda::residual::Chain::create(layer, values.height, values.width, nullptr, error);
  REQUIRE(chain != nullptr);
  const std::vector<std::uint16_t> halves = packed(values, Layout::kPixels, values.channels);
  const std::size_t row = static_cast<std::size_t>(values.width) * channels * sizeof(std::uint16_t);
  const std::size_t gap = static_cast<std::size_t>(chain->gap()) * channels * sizeof(std::uint16_t);
  REQUIRE(cudaMemcpy2D(chain->input(), row + gap, halves.data(), row, row,
                       static_cast<std::size_t>(values.height), cudaMemcpyHostToDevice) == cudaSuccess);
  REQUIRE(chain->run(nullptr) == cudaSuccess);
  return chain;
}

// A head between two blocks, of reduction reduce, on an image of h × w: what it writes in the tables.
void check_head(int inputs, int reduce, bool added, int h, int w, std::uint32_t seed) {
  INFO(std::format("{} inputs, {}x{} / {}, added {}", inputs, w, h, reduce, added));
  Draw draw(seed);
  const Values in = draw.values(h / (4 * reduce), w / (4 * reduce), inputs, 1.F);
  const onnx::GmfssGridConv conv = draw.conv(inputs, kernels::kFusedOutChannels, 2, true);
  Given want = given(convolved(conv, in, nullptr));
  TablesOnCard tables(h, w);
  const Given before{.flow = draw.values(want.flow.height, want.flow.width, 4, 1.F),
                     .mask = want.mask,
                     .features = want.features};
  tables.write(reduce, before);
  if (added) std::ranges::transform(want.flow.v, before.flow.v, want.flow.v.begin(), std::plus{});

  using Gives = rife::Head::Gives;
  cudaError_t error = cudaSuccess;
  const auto head = rife::Head::create(native(conv), added ? Gives::kAdded : Gives::kTables, in.height,
                                       in.width, nullptr, error);
  INFO(cudaGetErrorString(error));
  REQUIRE(head != nullptr);
  const auto chain = carrying(in);
  REQUIRE(head->run(nullptr, *chain, tables.get(), {}) == cudaSuccess);
  const auto check = [&](const char* what, const void* got, const Values& expected) {
    check_node(std::format("rife.head.{}.{}", inputs, what), download_half(got, expected.v.size()),
               expected.v, head_tolerance(inputs));
  };
  check("flow", tables.get().flow[rife::table_of(reduce)].data, want.flow);
  check("mask", tables.get().mask, want.mask);
  check("features", tables.get().features, want.features);
}

// The head of the last block, which gives the motion, then the image made of it.
void check_end(const RifeFusedPlan& plan, int h, int w, std::uint32_t seed) {
  INFO(std::format("{} blocks, {}x{}", plan.blocks, w, h));
  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  RifeFusedState state = random_state(plan, h, w, seed);
  // The image is made of the images themselves, not of their textures.
  std::ranges::transform(state.input, state.input.begin(), as_half);
  Draw draw(seed);
  const Values in = draw.values(h / 4, w / 4, 32, 1.F);
  const onnx::GmfssGridConv conv = draw.conv(32, kernels::kFusedOutChannels, 2, true);
  state.y.back() = by_planes(convolved(conv, in, nullptr));
  TablesOnCard tables(h, w);
  for (int k = 0; k + 1 < plan.blocks; ++k) tables.add(state, k);

  cudaError_t error = cudaSuccess;
  const auto head =
      rife::Head::create(native(conv), rife::Head::Gives::kMotion, in.height, in.width, nullptr, error);
  INFO(cudaGetErrorString(error));
  REQUIRE(head != nullptr);
  const Device flow(4 * area * sizeof(std::uint16_t)), mask(area * sizeof(std::uint16_t));
  const rife::Motion motion{.flow = flow.get(), .mask = mask.get()};
  const auto chain = carrying(in);
  REQUIRE(head->run(nullptr, *chain, tables.get(), motion) == cudaSuccess);
  const kernels::ref::RifeFusedResult want = kernels::ref::rife_fused_finish(state);
  const std::vector<double> given_flow = flow_in_planes(download_half(flow.get(), 4 * area)),
                            given_mask = download_half(mask.get(), area);
  check_node("rife.end.flow", given_flow, want.flow, head_tolerance(32));
  check_node("rife.end.mask", given_mask, want.mask, head_tolerance(32));

  // The image of this motion, as the head rounds it: what a last block alone would give. The warp stays in
  // the window: the same as positions brought into it, on images that repeat its edges.
  const kernels::Window window{.x = 8, .y = 6, .width = w - 24, .height = h - 14};
  const std::size_t width = static_cast<std::size_t>(w);
  const auto across = [&](std::size_t x) {
    return std::clamp(static_cast<int>(x), window.x, window.x + window.width - 1);
  };
  const auto down = [&](std::size_t y) {
    return std::clamp(static_cast<int>(y), window.y, window.y + window.height - 1);
  };
  RifeFusedState inside = state;
  for (std::vector<double>& y : inside.y) std::ranges::fill(y, 0.);
  for (std::size_t i = 0; i < 5 * area; ++i) {
    const std::size_t c = i / area, y = i % area / width, x = i % width;
    double value = 0.;
    if (c == 4) {
      value = std::log(given_mask[i % area] / (1. - given_mask[i % area]));
    } else {
      const auto at = static_cast<double>(c % 2 == 0 ? x : y);
      const int first = c % 2 == 0 ? window.x : window.y, count = c % 2 == 0 ? window.width : window.height;
      value = std::clamp(at + given_flow[i], double(first), double(first + count - 1)) - at;
    }
    inside.y.back()[(4 * c + 2 * (y % 2) + x % 2) * (area / 4) + y / 2 * (width / 2) + x / 2] = value;
  }
  for (std::size_t i = 0; i < 6 * area; ++i) {
    const std::size_t at = i % area;
    inside.input[i] = state.input[i - at + static_cast<std::size_t>(down(at / width)) * width +
                                  static_cast<std::size_t>(across(at % width))];
  }
  const Device images(state.input.size() * sizeof(std::uint16_t)), image(3 * area * sizeof(std::uint16_t));
  upload_half(images.get(), state.input);
  for (const kernels::RifeWarp warp : {kernels::RifeWarp::Bilinear, kernels::RifeWarp::CatmullRom}) {
    REQUIRE(rife::launch_image({.height = h,
                                .width = w,
                                .images = images.get(),
                                .motion = motion,
                                .window = window,
                                .warp = warp,
                                .image = image.get()},
                               nullptr) == cudaSuccess);
    const double score =
        psnr_of(download_half(image.get(), 3 * area), kernels::ref::rife_fused_finish(inside, warp).image);
    INFO(std::format("image, warp {}: PSNR {:.1f} dB", static_cast<int>(warp), score));
    CHECK(score >= kImageDb);
  }
}

// --- Encoder ---

void check_encoder(int h, int w, std::uint32_t seed) {
  INFO(std::format("{}x{}", w, h));
  Draw draw(seed);
  const std::array<onnx::GmfssGridConv, 4> convs{
      draw.conv(3, 16, 2, false, 1.F, kSlope), draw.conv(16, 16, 1, false, 1.F, kSlope),
      draw.conv(16, 16, 1, false, 1.F, kSlope), draw.conv(16, 4, 2, true)};
  std::vector<cuda::RifeNativeConv> layers;
  std::ranges::transform(convs, std::back_inserter(layers), native);
  // Around [0, 1], a little out of it: the colours stored are clamped, the encoding is not.
  Values image = draw.values(h, w, 3, .55F);
  for (double& v : image.v) v = as_half(v + .5);
  Values encoding = image;
  for (const onnx::GmfssGridConv& conv : convs) encoding = convolved(conv, encoding, nullptr);

  cudaError_t error = cudaSuccess;
  const auto encoder = rife::Encoder::create(layers, h, w, nullptr, error);
  const auto frames = rife::Frames::create(h, w, error);
  REQUIRE(encoder != nullptr);
  REQUIRE(frames != nullptr);
  const Device from(image.v.size() * sizeof(std::uint16_t)),
      workspace(static_cast<std::size_t>(encoder->workspace_bytes()));
  upload_half(from.get(), by_planes(image));
  const rife::Frame& to = frames->at(1);
  REQUIRE(encoder->run(nullptr, from.get(), to, workspace.get()) == cudaSuccess);

  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  const std::vector<std::uint32_t> colours = read<std::uint32_t>(to.texels[0], area);
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < area; ++i) {
    std::uint32_t texel = 3U << 30U;
    for (std::size_t c = 0; c < 3; ++c)
      texel |= static_cast<std::uint32_t>(std::clamp(image.v[3 * i + c], 0., 1.) * 1023. + .5) << (10U * c);
    wrong += colours[i] != texel ? 1U : 0U;
  }
  CHECK(wrong == 0);
  std::vector<double> got(4 * area);
  for (std::size_t k = 0; k < 2; ++k) {
    const std::vector<std::int16_t> pair = read<std::int16_t>(to.texels[k + 1], 2 * area);
    for (std::size_t i = 0; i < pair.size(); ++i)
      got[4 * (i / 2) + 2 * k + i % 2] = pair[i] / 32767. * static_cast<double>(rife::kEncodingScale);
  }
  check_node("rife.encoder", got, encoding.v, 1e-6);
}

}  // namespace

TEST_CASE("Fused RIFE: the CUDA encoder follows the double-precision reference",
          "[backend_cuda][cuda][rife_fused][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  check_encoder(64, 128, 1);
  check_encoder(128, 192, 2);
  check_encoder(96, 352, 3);  // not whole tiles
}

TEST_CASE("Fused RIFE: the CUDA assembly of each block follows the double-precision reference",
          "[backend_cuda][cuda][rife_fused][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  SECTION("4.25") {
    check_assembly(kV425, 64, 128, 1);
    check_assembly(kV425, 96, 160, 2);
    check_assembly(kV425, 352, 608, 3);
  }
  SECTION("4.22 lite") {
    check_assembly(kV422, 64, 128, 4);
    check_assembly(kV422, 160, 96, 5);
    check_assembly(kV422, 352, 608, 6);
  }
}

TEST_CASE("Fused RIFE: the CUDA heads follow the double-precision reference",
          "[backend_cuda][cuda][rife_fused][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  // The heads of the two networks: the inputs, the reduction. At 1080p, or half of it for the finest; then a
  // few cells, then parts of units.
  struct Kind {
    int inputs, reduce;
  };
  std::uint32_t seed = 1;
  for (const Kind& kind : {Kind{192, 8}, Kind{128, 8}, Kind{128, 4}, Kind{96, 4}, Kind{64, 2}}) {
    if (kind.reduce == 2)
      check_head(kind.inputs, kind.reduce, false, 544, 960, seed++);
    else
      check_head(kind.inputs, kind.reduce, false, 1088, 1920, seed++);
    check_head(kind.inputs, kind.reduce, false, 64, 128, seed++);
    check_head(kind.inputs, kind.reduce, false, 352, 608, seed++);
  }
  check_head(128, 8, true, 1088, 1920, seed++);
  check_head(128, 8, true, 352, 608, seed++);
}

TEST_CASE("Fused RIFE: the end of the network on CUDA follows the double-precision reference",
          "[backend_cuda][cuda][rife_fused][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  check_end(kV425, 96, 160, 1);
  check_end(kV422, 96, 160, 2);
  check_end(kV425, 352, 608, 3);
  check_end(kV422, 64, 128, 4);
}

TEST_CASE("Fused RIFE: a layer no CUDA kernel does is refused", "[backend_cuda][cuda][rife_fused]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Draw draw(1);
  cudaError_t error = cudaSuccess;
  // Another split, another number of outputs, another activation.
  CHECK(rife::Glue::create(native(draw.conv(28, 64, 2, false, 1.F, kSlope)), 4, 4, nullptr, error) ==
        nullptr);
  CHECK(error == cudaErrorInvalidValue);
  CHECK(rife::Glue::create(native(draw.conv(28, 48, 2, false, 1.F, kSlope)), 1, 2, nullptr, error) ==
        nullptr);
  CHECK(error == cudaErrorInvalidValue);
  CHECK(rife::Glue::create(native(draw.conv(28, 16, 2, false, 1.F, 1.5F)), 1, 2, nullptr, error) == nullptr);
  CHECK(error == cudaErrorInvalidValue);

  using Gives = rife::Head::Gives;
  const auto refused = [&](const onnx::GmfssGridConv& conv, Gives gives) {
    error = cudaSuccess;
    return rife::Head::create(native(conv), gives, 8, 8, nullptr, error) == nullptr &&
           error == cudaErrorInvalidValue;
  };
  // Another number of inputs or of outputs, a sum with the flow before or a motion at the wrong place, an
  // activation, a convolution that does not enlarge.
  CHECK(refused(draw.conv(48, 52, 2, true), Gives::kTables));
  CHECK(refused(draw.conv(96, 24, 2, true), Gives::kTables));
  CHECK(refused(draw.conv(64, 52, 2, true), Gives::kAdded));
  CHECK(refused(draw.conv(64, 52, 2, true), Gives::kMotion));
  CHECK(refused(draw.conv(32, 52, 2, true), Gives::kTables));
  CHECK(refused(draw.conv(96, 52, 2, true, 1.F, kSlope), Gives::kTables));
  CHECK(refused(draw.conv(96, 52), Gives::kTables));
}

}  // namespace kirari::test
