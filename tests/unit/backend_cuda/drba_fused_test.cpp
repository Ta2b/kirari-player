// The kernels that link the blocks of DistilDRBA in the CUDA backend (docs/engines.md, "DistilDRBA"), without
// a model, at the two scales of the network (kernels/spec/drba_fused.h): the encoder on images reduced first,
// the assembly of each block in its two parts, the head of the last one, the enlarged motion, the created
// image. Random data, against the same steps in double (kernels/ref/drba_fused.h, conv_reference.h).
#include "kernels/ref/drba_fused.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <format>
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
#include "gpu/nvidia/kernels/texel.h"
#include "gpu/nvidia/nets/drba/end.h"
#include "gpu/nvidia/nets/drba/frames.h"
#include "gpu/nvidia/nets/drba/glue.h"
#include "gpu/nvidia/nets/rife/encoder.h"
#include "gpu/nvidia/nets/rife/head.h"
#include "gpu/nvidia/nets/rife/image.h"
#include "gpu/nvidia/nets/rife/tables.h"
#include "interpolation_rig.h"
#include "kernels/spec/drba_fused.h"
#include "kernels/spec/warp.h"
#include "node_parity.h"
#include "onnx/gmfss_grid.h"

namespace kirari::test {
namespace {

namespace cuda = gpu::cuda;
namespace drba = gpu::cuda::drba;
namespace rife = gpu::cuda::rife;
using kernels::DrbaFusedPlan;
using kernels::ref::DrbaFusedState;

constexpr std::size_t kImages = drba::kImages, kColours = 3, kChannels = kernels::kDrbaFusedEncodeChannels;

// The largest NMSE of the output of an assembly: positions to 1/256 of a texel on white noise, as in RIFE's.
constexpr double kAssembly = 1.2e-5;
// Of what is rounded to f16 once, at its end.
constexpr double kDirect = 2e-7;
// Of the created image, warped on white noise.
constexpr double kImageDb = 70.0;

std::size_t area_of(int height, int width) {
  return static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
}

// --- A pass ---

// Three random images, their encodings, and random outputs of the blocks: flows of a few pixels. Reduced to
// the size of a block, the images have values that a texture holds, on ten bits: the three sizes do not read
// the same pixels.
DrbaFusedState random_state(const DrbaFusedPlan& plan, int h, int w, double instant, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> colour(0, 1023);
  std::uniform_real_distribution<double> encoding(-1., 1.), spread(-1.5, 1.5);
  DrbaFusedState state{.plan = plan, .height = h, .width = w, .instant = instant};
  const std::size_t area = area_of(h, w);
  state.images.resize(kImages * kColours * area);
  std::ranges::generate(state.images, [&] { return colour(rng) / 1023.; });
  for (int k = 0; k < kernels::kDrbaFusedBlocks; ++k) {
    const int s = kernels::drba_fused_reduce(plan, k);
    for (std::size_t c = 0; c < kImages * kColours; ++c)
      for (int y = s / 2 - 1; y < h; y += s)
        for (int x = s / 2 - 1; x < w; x += s) {
          double* const at = state.images.data() + c * area + area_of(y, w) + static_cast<std::size_t>(x);
          at[1] = at[w] = at[w + 1] = at[0];
        }
  }
  state.encode.resize(kImages * kChannels * area_of(h / plan.tail, w / plan.tail));
  std::ranges::generate(state.encode, [&] { return as_half(encoding(rng)); });
  for (int k = 0; k < kernels::kDrbaFusedBlocks; ++k) {
    std::vector<double>& y =
        state.y.emplace_back(static_cast<std::size_t>(kernels::drba_fused_y(plan, k, h, w).elements()));
    std::ranges::generate(y, [&] { return as_half(spread(rng)); });
  }
  return state;
}

// The planes of an encoding reduced by 2: the mean of four points.
std::vector<double> halved(std::span<const double> planes, int h, int w) {
  std::vector<double> out;
  for (std::size_t c = 0; c < planes.size() / area_of(h, w); ++c)
    for (int y = 0; y < h; y += 2)
      for (int x = 0; x < w; x += 2) {
        const double* const at =
            planes.data() +
            (c * static_cast<std::size_t>(h) + static_cast<std::size_t>(y)) * static_cast<std::size_t>(w) +
            static_cast<std::size_t>(x);
        out.push_back((at[0] + at[1] + at[w] + at[w + 1]) / 4.);
      }
  return out;
}

// The texels of the image n of a state and of its encoding, at every size.
void store(const rife::Encoded& to, const DrbaFusedState& s, std::size_t n) {
  const int t = s.plan.tail, h = s.height / t, w = s.width / t;
  for (int size = 0; size < drba::kLevels; ++size) {
    const std::vector<double> images = kernels::ref::drba_fused_images(s, t << size);
    send_colours(to.colours[size], std::span(images).subspan(n * kColours * area_of(h >> size, w >> size)),
                 h >> size, w >> size);
  }
  const std::span encoding =
      std::span(s.encode).subspan(n * kChannels * area_of(h, w), kChannels * area_of(h, w));
  const std::vector<double> half = halved(encoding, h, w);
  for (std::size_t k = 0; k < drba::kPairs; ++k) {
    send_pair(to.pairs[0] + k * cuda::Textures::stride(h, w), encoding.subspan(2 * k * area_of(h, w)), h, w);
    send_pair(to.pairs[1] + k * cuda::Textures::stride(h / 2, w / 2),
              std::span(half).subspan(2 * k * area_of(h / 2, w / 2)), h / 2, w / 2);
  }
}

Given given_by(const DrbaFusedState& s, int k) {
  const kernels::DrbaFusedDims dims = kernels::drba_fused_y(s.plan, k, s.height, s.width);
  return given(by_pixels(s.y[static_cast<std::size_t>(k)], dims.height, dims.width, dims.channels));
}

// --- Encoder ---

// height × width: of the encoding.
void check_encoder(int reduce, int height, int width, std::uint32_t seed) {
  INFO(std::format("{}x{} after a reduction of {}", width, height, reduce));
  Draw draw(seed);
  const std::array<onnx::GmfssGridConv, 4> convs{
      draw.conv(3, 16, 2, false, 1.F, kSlope), draw.conv(16, 16, 1, false, 1.F, kSlope),
      draw.conv(16, 16, 1, false, 1.F, kSlope), draw.conv(16, 16, 2, true)};
  std::vector<cuda::RifeNativeConv> layers;
  std::ranges::transform(convs, std::back_inserter(layers), native);
  // The image to encode is the middle one. Around [0, 1], a little out of it: the colours stored are clamped,
  // the encoding is not.
  DrbaFusedState state{.plan = {.tail = reduce}, .height = reduce * height, .width = reduce * width};
  const std::size_t plane = area_of(state.height, state.width);
  state.images = by_planes(draw.values(state.height, state.width, 9, .55F));
  for (double& v : state.images) v = as_half(v + .5);
  const auto reduced = [&](int by) {
    const std::vector<double> images = kernels::ref::drba_fused_images(state, by);
    const auto size = static_cast<std::ptrdiff_t>(images.size() / kImages);
    return std::vector<double>(images.begin() + size, images.begin() + 2 * size);
  };
  Values encoding = by_pixels(reduced(reduce), height, width, 3);
  for (const onnx::GmfssGridConv& conv : convs) encoding = convolved(conv, encoding, nullptr);

  cudaError_t error = cudaSuccess;
  const auto encoder = rife::Encoder::create(layers, height, width, reduce, nullptr, error);
  const auto frames = drba::Frames::create(height, width, error);
  REQUIRE(encoder != nullptr);
  REQUIRE(frames != nullptr);
  const Device from(state.images.size() * sizeof(std::uint16_t)),
      workspace(static_cast<std::size_t>(encoder->workspace_bytes()));
  upload_half(from.get(), state.images);
  const rife::Encoded& to = frames->at(1).texels;
  REQUIRE(encoder->run(nullptr, static_cast<const std::uint16_t*>(from.get()) + kColours * plane, to,
                       workspace.get()) == cudaSuccess);
  for (int size = 0; size < drba::kLevels; ++size)
    CHECK(colours_apart(to.colours[size], reduced(reduce << size), height >> size, width >> size) <= .5001);
  const std::vector<double> want = by_planes(encoding);
  const auto check = [&](const char* what, const std::uint32_t* texels, const std::vector<double>& planes,
                         int h, int w) {
    std::vector<double> got;
    for (std::size_t k = 0; k < drba::kPairs; ++k)
      std::ranges::copy(read_pair(texels + k * cuda::Textures::stride(h, w), h, w), std::back_inserter(got));
    check_node(std::format("drba.encoder.{}", what), got, planes, 1e-6);
  };
  check("whole", to.pairs[0], want, height, width);
  check("half", to.pairs[1], halved(want, height, width), height / 2, width / 2);
}

// --- Assembly ---

void check_assembly(const DrbaFusedPlan& plan, int h, int w, std::uint32_t seed) {
  constexpr std::array kOutputs{96, 64, 48};
  DrbaFusedState state = random_state(plan, h, w, .25, seed);
  cudaError_t error = cudaSuccess;
  const auto frames = drba::Frames::create(h / plan.tail, w / plan.tail, error);
  REQUIRE(frames != nullptr);
  drba::Glue::Trio trio{};
  for (std::size_t n = 0; n < kImages; ++n) {
    trio[n] = &frames->at(static_cast<unsigned>(n));
    store(trio[n]->texels, state, n);
  }
  const Device time(sizeof(std::uint16_t));
  TablesOnCard tables(h / plan.tail, w / plan.tail);
  Draw draw(seed);
  for (int k = 0; k < kernels::kDrbaFusedBlocks; ++k) {
    const kernels::DrbaFusedDims dims = kernels::drba_fused_x(plan, k, h, w);
    const auto input = [&] {
      return by_pixels(kernels::ref::drba_fused_block_input(state, k), dims.height, dims.width,
                       dims.channels);
    };
    const onnx::GmfssGridConv conv = first_conv(draw, input(), kOutputs[static_cast<std::size_t>(k)]);
    const auto glue = drba::Glue::create(native(conv), k, dims.height / 2, dims.width / 2, nullptr, error);
    INFO(cudaGetErrorString(error));
    REQUIRE(glue != nullptr);
    if (k > 0) tables.write(k - 1, given_by(state, k - 1));
    REQUIRE(glue->prepare(nullptr, trio) == cudaSuccess);
    // The instants of a trio, on both sides of ½, on what the glue made once for all of them.
    for (const double instant : {.375, .5, .75}) {
      INFO(std::format("{}x{} / {}, block {}, instant {}", w, h, plan.tail, k, instant));
      state.instant = instant;
      upload_half(time.get(), {instant});
      const Values want = convolved(conv, input(), nullptr);
      const Device out(want.v.size() * sizeof(std::uint16_t));
      REQUIRE(glue->run(nullptr, trio, time.get(), tables.get(), out.get()) == cudaSuccess);
      check_node(std::format("drba.assembly.{}", k), download_half(out.get(), want.v.size()), want.v,
                 kAssembly);
    }
  }
}

// --- The end ---

// The head of the last block, then the motion at the size of the images and the image that it gives.
void check_end(const DrbaFusedPlan& plan, int h, int w, std::uint32_t seed) {
  INFO(std::format("{}x{} / {}", w, h, plan.tail));
  DrbaFusedState state = random_state(plan, h, w, 0., seed);
  std::ranges::transform(state.images, state.images.begin(), as_half);
  const int eh = h / plan.tail, ew = w / plan.tail;
  Draw draw(seed);
  const Values in = draw.values(eh / 4, ew / 4, 96, 1.F);
  const onnx::GmfssGridConv conv = draw.conv(96, kernels::kDrbaFusedOutChannels, 2, true);
  state.y.back() = by_planes(convolved(conv, in, nullptr));
  const Given want = given_by(state, kernels::kDrbaFusedBlocks - 1);

  cudaError_t error = cudaSuccess;
  const auto head =
      rife::Head::create(native(conv), rife::Head::Gives::kFlow, in.height, in.width, nullptr, error);
  INFO(cudaGetErrorString(error));
  REQUIRE(head != nullptr);
  TablesOnCard tables(eh, ew);
  const rife::FlowTable& flow = tables.get().flow[rife::kFlowTables - 1];
  const auto chain = carrying(in);
  REQUIRE(head->run(nullptr, *chain, tables.get(), {}) == cudaSuccess);
  check_node("drba.head.flow", download_half(flow.data, want.flow.v.size()), want.flow.v, kDirect);
  check_node("drba.head.mask", download_half(tables.get().mask, want.mask.v.size()), want.mask.v, kDirect);

  const std::size_t area = area_of(h, w);
  const Device whole_flow(4 * area * sizeof(std::uint16_t)), whole_mask(area * sizeof(std::uint16_t)),
      images(state.images.size() * sizeof(std::uint16_t)), image(3 * area * sizeof(std::uint16_t)),
      time(sizeof(std::uint16_t));
  const rife::Motion motion{.flow = whole_flow.get(), .mask = whole_mask.get()};
  REQUIRE(drba::launch_end({.flow = flow, .mask = tables.get().mask, .scale = plan.tail, .motion = motion},
                           nullptr) == cudaSuccess);
  const kernels::ref::DrbaFusedMotion got{.flow = flow_in_planes(download_half(whole_flow.get(), 4 * area)),
                                          .mask = download_half(whole_mask.get(), area)},
      end = kernels::ref::drba_fused_motion(state);
  check_node("drba.end.flow", got.flow, end.flow, kDirect);
  check_node("drba.end.mask", got.mask, end.mask, kDirect);

  // The image of this motion, as the card rounds it, on both sides of ½.
  upload_half(images.get(), state.images);
  const auto* const planes = static_cast<const std::uint16_t*>(images.get());
  for (const double instant : {.375, .5}) {
    state.instant = instant;
    upload_half(time.get(), {instant});
    REQUIRE(rife::launch_image({.height = h,
                                .width = w,
                                .images = {planes + 3 * area, planes, planes + 6 * area},
                                .time = time.get(),
                                .motion = motion,
                                .window = {.x = 0, .y = 0, .width = w, .height = h},
                                .image = image.get()},
                               nullptr) == cudaSuccess);
    const double score =
        psnr_of(download_half(image.get(), 3 * area), kernels::ref::drba_fused_image(state, got));
    INFO(std::format("image at {}: PSNR {:.1f} dB", instant, score));
    CHECK(score >= kImageDb);
  }
}

constexpr DrbaFusedPlan kNormal{.tail = 4}, kHalfFlow{.tail = 8};

}  // namespace

TEST_CASE("Fused DistilDRBA: the CUDA encoder follows the double-precision reference",
          "[backend_cuda][cuda][drba_fused][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  check_encoder(4, 64, 128, 1);
  check_encoder(4, 48, 88, 2);  // not whole tiles
  check_encoder(8, 32, 64, 3);
}

TEST_CASE("Fused DistilDRBA: the CUDA assembly of each block follows the double-precision reference",
          "[backend_cuda][cuda][drba_fused][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  check_assembly(kNormal, 256, 512, 1);
  check_assembly(kNormal, 704, 1216, 2);
  check_assembly(kHalfFlow, 512, 256, 3);
}

TEST_CASE("Fused DistilDRBA: the end of the network on CUDA follows the double-precision reference",
          "[backend_cuda][cuda][drba_fused][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  check_end(kNormal, 256, 512, 1);
  check_end(kNormal, 704, 1216, 2);
  check_end(kHalfFlow, 512, 256, 3);
}

TEST_CASE("Fused DistilDRBA: a layer no CUDA kernel does is refused", "[backend_cuda][cuda][drba_fused]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Draw draw(1);
  const auto refused = [&](const onnx::GmfssGridConv& conv, int block) {
    cudaError_t error = cudaSuccess;
    return drba::Glue::create(native(conv), block, 8, 16, nullptr, error) == nullptr &&
           error == cudaErrorInvalidValue;
  };
  // Another block, another number of inputs or of outputs, no activation, one that grows.
  CHECK(refused(draw.conv(109, 64, 2, false, 1.F, kSlope), 2));
  CHECK(refused(draw.conv(109, 64, 2, false, 1.F, kSlope), 3));
  CHECK(refused(draw.conv(108, 64, 2, false, 1.F, kSlope), 1));
  CHECK(refused(draw.conv(58, 64, 2, false, 1.F, kSlope), 0));
  CHECK(refused(draw.conv(58, 96, 2), 0));
  CHECK(refused(draw.conv(58, 96, 2, false, 1.F, 1.5F), 0));
  // A reduction that is not the network's.
  cudaError_t error = cudaSuccess;
  std::vector<cuda::RifeNativeConv> layers;
  for (const onnx::GmfssGridConv& conv :
       {draw.conv(3, 16, 2, false, 1.F, kSlope), draw.conv(16, 16, 1, false, 1.F, kSlope),
        draw.conv(16, 16, 1, false, 1.F, kSlope), draw.conv(16, 16, 2, true)})
    layers.push_back(native(conv));
  CHECK(rife::Encoder::create(layers, 64, 64, 2, nullptr, error) == nullptr);
  CHECK(error == cudaErrorInvalidValue);
  CHECK(rife::Encoder::create(layers, 64, 64, 1, nullptr, error) == nullptr);  // RIFE's has four channels
  CHECK(error == cudaErrorInvalidValue);
}

}  // namespace kirari::test
