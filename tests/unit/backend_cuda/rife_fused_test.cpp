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
#include <iterator>
#include <memory>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/kernels/texel.h"
#include "gpu/nvidia/nets/rife/encoder.h"
#include "gpu/nvidia/nets/rife/frames.h"
#include "gpu/nvidia/nets/rife/glue.h"
#include "gpu/nvidia/nets/rife/head.h"
#include "gpu/nvidia/nets/rife/image.h"
#include "gpu/nvidia/nets/rife/tables.h"
#include "interpolation_rig.h"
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

// The largest NMSE of the output of an assembly: the texture units round positions to 1/256 of a texel, which
// leaves up to 9e-6 on white noise, the hardest image there is; f16 sums add less than 1e-6 to it.
constexpr double kAssembly = 1.2e-5;
// Of a head: by Winograd in f16, then of the direct products in f32, whose outputs are rounded to f16 anyway.
constexpr double head_tolerance(int inputs) {
  return inputs < 96 ? 2e-6 : 2e-7;
}
// Of the created image, warped on white noise by a flow rounded to f16: 74.5 dB on an L4.
constexpr double kImageDb = 70.0;

// --- A pass ---

// Random images and encodings, among the values the textures hold (ten bits, halves), and random outputs of
// the blocks: flows of a few pixels once multiplied by the reduction.
RifeFusedState random_state(const RifeFusedPlan& plan, int h, int w, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> colour(0, 1023);
  std::uniform_real_distribution<double> encoding(-1., 1.), spread(-0.6, 0.6);
  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  RifeFusedState state{.plan = plan, .height = h, .width = w};
  state.input.assign(11 * area, 0.0);
  std::generate_n(state.input.begin(), 6 * area, [&] { return colour(rng) / 1023.0; });
  std::fill_n(state.input.begin() + static_cast<std::ptrdiff_t>(6 * area), area, 0.3125);
  state.encode.resize(8 * area);
  std::ranges::generate(state.encode, [&] { return as_half(encoding(rng)); });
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
  send_colours(frame.texels.colours[0], std::span(s.input).subspan(3 * n * area), s.height, s.width);
  for (std::size_t k = 0; k < 2; ++k)
    send_pair(frame.texels.pairs[0] + k * cuda::Textures::stride(s.height, s.width),
              std::span(s.encode).subspan((4 * n + 2 * k) * area), s.height, s.width);
}

// The tables of a pass, filled block after block.
class Pass {
 public:
  explicit Pass(const RifeFusedState& state) : state_(state), tables_(state.height / 2, state.width / 2) {}

  const rife::Tables& tables() const { return tables_.get(); }

  // The output of the block k, as its head leaves it.
  void add(int k) {
    const auto i = static_cast<std::size_t>(k);
    const std::span<const int> reduce(state_.plan.reduce);
    const kernels::FusedDims dims = kernels::rife_fused_y(state_.plan, k, state_.height, state_.width);
    Given out = given(by_pixels(state_.y[i], dims.height, dims.width, dims.channels));
    if (k > 0 && reduce[i - 1] == reduce[i])
      std::ranges::transform(out.flow.v, flow_.v, out.flow.v.begin(), std::plus{});
    tables_.write(rife::table_of(reduce[i]), out);
    flow_ = std::move(out.flow);
  }

 private:
  const RifeFusedState& state_;
  TablesOnCard tables_;
  Values flow_;  // of the last block
};

// --- Assembly ---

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
  Pass pass(state);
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
                      {.a = &frames->at(0), .b = &frames->at(1), .time = time.get(), .tables = pass.tables()},
                      h, w, out.get()) == cudaSuccess);
    check_node(std::format("rife.assembly.{}.{}", plan.blocks, k), download_half(out.get(), want.v.size()),
               want.v, kAssembly);
    if (k + 1 < plan.blocks) pass.add(k);
  }
}

// --- Heads ---

// A head between two blocks, of reduction reduce, on an image of h × w: what it writes in the tables.
void check_head(int inputs, int reduce, bool added, int h, int w, std::uint32_t seed) {
  INFO(std::format("{} inputs, {}x{} / {}, added {}", inputs, w, h, reduce, added));
  Draw draw(seed);
  const Values in = draw.values(h / (4 * reduce), w / (4 * reduce), inputs, 1.F);
  const onnx::GmfssGridConv conv = draw.conv(inputs, kernels::kFusedOutChannels, 2, true);
  Given want = given(convolved(conv, in, nullptr));
  TablesOnCard tables(h / 2, w / 2);
  const Given before{.flow = draw.values(want.flow.height, want.flow.width, 4, 1.F),
                     .mask = want.mask,
                     .features = want.features};
  tables.write(rife::table_of(reduce), before);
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
  Pass pass(state);
  for (int k = 0; k + 1 < plan.blocks; ++k) pass.add(k);

  cudaError_t error = cudaSuccess;
  const auto head =
      rife::Head::create(native(conv), rife::Head::Gives::kMotion, in.height, in.width, nullptr, error);
  INFO(cudaGetErrorString(error));
  REQUIRE(head != nullptr);
  const Device flow(4 * area * sizeof(std::uint16_t)), mask(area * sizeof(std::uint16_t));
  const rife::Motion motion{.flow = flow.get(), .mask = mask.get()};
  const auto chain = carrying(in);
  REQUIRE(head->run(nullptr, *chain, pass.tables(), motion) == cudaSuccess);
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
    REQUIRE(rife::launch_image(
                {.height = h,
                 .width = w,
                 .images = {images.get(), static_cast<const std::uint16_t*>(images.get()) + 3 * area},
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
  const auto encoder = rife::Encoder::create(layers, h, w, 1, nullptr, error);
  const auto frames = rife::Frames::create(h, w, error);
  REQUIRE(encoder != nullptr);
  REQUIRE(frames != nullptr);
  const Device from(image.v.size() * sizeof(std::uint16_t)),
      workspace(static_cast<std::size_t>(encoder->workspace_bytes()));
  upload_half(from.get(), by_planes(image));
  const rife::Encoded& to = frames->at(1).texels;
  REQUIRE(encoder->run(nullptr, from.get(), to, workspace.get()) == cudaSuccess);
  CHECK(colours_apart(to.colours[0], by_planes(image), h, w) <= .5);
  std::vector<double> got;
  for (std::size_t k = 0; k < 2; ++k)
    std::ranges::copy(read_pair(to.pairs[0] + k * cuda::Textures::stride(h, w), h, w),
                      std::back_inserter(got));
  check_node("rife.encoder", got, by_planes(encoding), 1e-6);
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
