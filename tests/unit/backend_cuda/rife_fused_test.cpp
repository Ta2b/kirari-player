// The kernels that link the blocks of RIFE in the CUDA backend (docs/engines.md, "RIFE's assembly"), without
// a model, for the catalogue's two splits (4.25: 8, 8, 4, 2, 1; 4.22 lite: 8, 4, 2, 1): the encoder, the
// assembly of each block with the tables it reads, the end of the network. Random data, against the same
// steps in double (kernels/ref/rife_fused.h, conv_reference.h).
#include "kernels/ref/rife_fused.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <format>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/nets/rife/encoder.h"
#include "gpu/nvidia/nets/rife/frames.h"
#include "gpu/nvidia/nets/rife/glue.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "gpu/nvidia/nets/rife/net.h"
#include "gpu/nvidia/nets/rife/tables.h"
#include "kernels/ref/half.h"
#include "kernels/spec/rife_fused.h"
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
constexpr double kEndDb = 55.0;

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

// The tables of a pass on the card, filled block by block.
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

  // The output of the block k, by pixel; ones in the channels it does not fill, which nothing reads.
  void add(const RifeFusedState& s, int k) {
    const auto i = static_cast<std::size_t>(k);
    const kernels::FusedDims dims = kernels::rife_fused_y(s.plan, k, s.height, s.width);
    Values stored(dims.height, dims.width, rife::kStoredChannels);
    std::ranges::fill(stored.v, 1.0);
    const Values y = by_pixels(s.y[i], dims.height, dims.width, dims.channels);
    for (int row = 0; row < dims.height; ++row)
      for (int column = 0; column < dims.width; ++column)
        for (int c = 0; c < dims.channels; ++c) stored.at(row, column, c) = y.at(row, column, c);
    const Device on(stored.v.size() * sizeof(std::uint16_t));
    upload_half(on.get(), stored.v);
    REQUIRE(rife::launch_tables({.y = on.get(),
                                 .height = dims.height,
                                 .width = dims.width,
                                 .flow = tables_.flow[rife::table_of(s.plan.reduce[i])].data,
                                 .add = k > 0 && s.plan.reduce[i - 1] == s.plan.reduce[i],
                                 .features = tables_.features,
                                 .mask = tables_.mask},
                                nullptr) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  }

 private:
  std::size_t points(int scale) const {
    return static_cast<std::size_t>(height_ / scale) * static_cast<std::size_t>(width_ / scale);
  }

  int height_, width_;
  std::vector<std::unique_ptr<Device>> flows_;
  Device features_, mask_;
  rife::Tables tables_;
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
    for (const bool fast : {false, true}) {
      INFO(std::format("{} blocks, {}x{}, block {}, {} sums", plan.blocks, w, h, k, fast ? "fast" : "exact"));
      const auto glue = rife::Glue::create(native(conv), plan.reduce[i], k == 0 ? 0 : plan.reduce[i - 1],
                                           fast, nullptr, error);
      INFO(cudaGetErrorString(error));
      REQUIRE(glue != nullptr);
      const Device out(want.v.size() * sizeof(std::uint16_t));
      REQUIRE(
          glue->run(nullptr,
                    {.a = &frames->at(0), .b = &frames->at(1), .time = time.get(), .tables = tables.get()}, h,
                    w, out.get()) == cudaSuccess);
      check_node(std::format("rife.assembly.{}.{}{}", plan.blocks, k, fast ? ".fast" : ""),
                 download_half(out.get(), want.v.size()), want.v, kAssembly);
    }
    if (k + 1 < plan.blocks) tables.add(state, k);
  }
}

// --- End ---

// The last block from its second convolution on, without its residual layers: the end is in its last layer.
void check_end(const RifeFusedPlan& plan, int h, int w, std::uint32_t seed) {
  INFO(std::format("{} blocks, {}x{}", plan.blocks, w, h));
  const auto last = static_cast<std::size_t>(plan.blocks - 1);
  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  RifeFusedState state = random_state(plan, h, w, seed);
  std::ranges::transform(state.input, state.input.begin(), as_half);  // the end reads the images themselves
  Draw draw(seed);
  const onnx::GmfssGridConv reduction = draw.conv(16, 32, 2, false, 1.F, kSlope);
  const onnx::GmfssGridConv head = draw.conv(32, kernels::kFusedOutChannels, 2, true);
  const Values x = draw.values(h / 2, w / 2, 16, 1.F);
  Values within = convolved(reduction, x, nullptr);
  std::ranges::transform(within.v, within.v.begin(), as_half);
  state.y[last] = by_planes(convolved(head, within, nullptr));

  std::string why;
  const auto net =
      cuda::RifeNativeNet::create({{native(reduction), native(head)}}, {1}, h, w, false, nullptr, {}, why);
  INFO(why);
  REQUIRE(net != nullptr);
  const Device input(state.input.size() * sizeof(std::uint16_t)), from(x.v.size() * sizeof(std::uint16_t)),
      workspace(static_cast<std::size_t>(std::max<std::int64_t>(net->workspace_bytes(), 256)));
  upload_half(input.get(), state.input);
  upload_half(from.get(), x.v);
  TablesOnCard tables(h, w);
  for (int k = 0; k + 1 < plan.blocks; ++k) tables.add(state, k);
  cuda::FusedFinishParams finish{.height = h, .width = w, .input = input.get()};
  std::ranges::copy(tables.get().flow, finish.flow_before);
  const auto run = [&] {
    REQUIRE(net->block(nullptr, 0, from.get(), nullptr, workspace.get(), &finish) == cudaSuccess);
  };
  const auto check = [](const char* what, const std::vector<double>& got, const std::vector<double>& want) {
    const double score = psnr_of(got, want);
    INFO(what << ": PSNR " << score << " dB");
    CHECK(score >= kEndDb);
  };

  const kernels::ref::RifeFusedResult want = kernels::ref::rife_fused_finish(state);
  const Device image(3 * area * sizeof(std::uint16_t)), flow(4 * area * sizeof(std::uint16_t)),
      mask(area * sizeof(std::uint16_t));
  finish.image = image.get();
  run();
  check("frame", download_half(image.get(), 3 * area), want.image);
  finish.cubic = 1;
  run();
  check("frame, Catmull-Rom warp", download_half(image.get(), 3 * area),
        kernels::ref::rife_fused_finish(state, kernels::RifeWarp::CatmullRom).image);
  finish.cubic = 0;
  finish.image = nullptr;
  finish.flow = flow.get();
  finish.mask = mask.get();
  run();
  check("flow", flow_in_planes(download_half(flow.get(), 4 * area)), want.flow);
  check("mask", download_half(mask.get(), area), want.mask);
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

TEST_CASE("Fused RIFE: the end in the last CUDA layer follows the double-precision reference",
          "[backend_cuda][cuda][rife_fused][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  check_end(kV425, 96, 160, 1);
  check_end(kV422, 96, 160, 2);
  check_end(kV425, 160, 224, 3);
  check_end(kV422, 64, 128, 4);
}

TEST_CASE("Fused RIFE: a block no CUDA assembly does is refused", "[backend_cuda][cuda][rife_fused]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Draw draw(1);
  cudaError_t error = cudaSuccess;
  // Another split, another number of outputs, another activation.
  CHECK(rife::Glue::create(native(draw.conv(28, 64, 2, false, 1.F, kSlope)), 4, 4, true, nullptr, error) ==
        nullptr);
  CHECK(error == cudaErrorInvalidValue);
  CHECK(rife::Glue::create(native(draw.conv(28, 48, 2, false, 1.F, kSlope)), 1, 2, true, nullptr, error) ==
        nullptr);
  CHECK(error == cudaErrorInvalidValue);
  CHECK(rife::Glue::create(native(draw.conv(28, 16, 2, false, 1.F, 1.5F)), 1, 2, true, nullptr, error) ==
        nullptr);
  CHECK(error == cudaErrorInvalidValue);
}

}  // namespace kirari::test
