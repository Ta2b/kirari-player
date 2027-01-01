// The second convolutions of the blocks of the interpolation networks and of TemporalFix
// (kernels/conv/down.h) on the card, without a model: each number of inputs against the same layer in double
// (conv_reference.h), at sizes that are not whole cells nor whole units, for one image and for several, with
// what lies between the rows and the images of the output, which no run may write.
#include <cuda_runtime_api.h>
#include <format>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "card_images.h"
#include "conv_reference.h"
#include "gpu/nvidia/kernels/conv/down.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "interpolation_rig.h"
#include "onnx/gmfss_grid.h"

namespace kirari::test {
namespace {

namespace cuda = gpu::cuda;

// The largest NMSE, on random numbers: sums in f16, then f16 per tap accumulated in f32 on sm_80+ (f32 on
// sm_75), where the rounding of the output counts the most.
constexpr double tolerance(int inputs) {
  return inputs <= 32 ? 2e-6 : 5e-7;
}

// The layer from images of height × width, with the gaps of the output.
struct Size {
  int height = 0, width = 0, images = 1;
  cuda::Gaps gaps;
};
void check_down(int inputs, const Size& size, unsigned seed) {
  INFO(std::format("{} inputs, {} of {}x{}, gaps {} and {}", inputs, size.images, size.width, size.height,
                   size.gaps.pixels, size.gaps.rows));
  Draw draw(seed);
  const int padded = inputs == 24 ? inputs : (inputs + 15) / 16 * 16, outputs = 2 * padded;
  const onnx::GmfssGridConv conv = draw.conv(inputs, outputs, 2, false, 1.F, kSlope);
  cudaError_t error = cudaSuccess;
  const auto down = cuda::Down::create(native(conv), size.height, size.width, size.images, nullptr, error);
  INFO(cudaGetErrorString(error));
  REQUIRE(down != nullptr);

  std::vector<Values> images, expected;
  for (int i = 0; i < size.images; ++i) {
    images.push_back(draw.values(size.height, size.width, inputs, 1.F));
    expected.push_back(convolved(conv, images.back(), nullptr));
  }
  const CardImages source({.images = size.images,
                           .height = size.height,
                           .width = size.width,
                           .channels = padded,
                           .gaps = {},
                           .around = 0},
                          images);
  const CardImages target({.images = size.images,
                           .height = (size.height + 1) / 2,
                           .width = (size.width + 1) / 2,
                           .channels = outputs,
                           .gaps = size.gaps,
                           .around = 0});
  REQUIRE(down->run(nullptr, source.first(), target.first(), size.gaps, {}) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  target.check(std::format("conv.down.{}", inputs), expected, tolerance(inputs));
}

}  // namespace

TEST_CASE("Second convolutions: every number of inputs against the layer in double",
          "[backend_cuda][cuda][down][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  unsigned seed = 1;
  for (const int inputs : {16, 24, 32, 48, 64, 96}) {
    // Parts of a cell and of a unit, a single pixel, then the coarse blocks of RIFE at 1080p.
    check_down(inputs, {.height = 42, .width = 74, .gaps = {.pixels = 1}}, seed++);
    check_down(inputs, {.height = 46, .width = 16, .gaps = {.pixels = 3}}, seed++);
    check_down(inputs, {.height = 2, .width = 2, .gaps = {.pixels = 1}}, seed++);
    check_down(inputs, {.height = 12, .width = 66}, seed++);
    check_down(inputs, {.height = 136, .width = 240, .gaps = {.pixels = 1}}, seed++);
  }
  // Those of TemporalFix: six images, whose last row and last column may have no other half.
  for (const int inputs : {24, 32, 48}) {
    check_down(inputs, {.height = 35, .width = 61, .images = 6}, seed++);
    check_down(inputs, {.height = 1, .width = 1, .images = 6}, seed++);
    check_down(inputs, {.height = 9, .width = 97, .images = 2, .gaps = {.pixels = 1, .rows = 2}}, seed++);
  }
  // GMFSS's IFNet reads 12 of the 16 channels stored.
  check_down(12, {.height = 68, .width = 120, .gaps = {.pixels = 1}}, seed);
}

// Rows that start anywhere in a line, with others between them: the lines that they share stay too.
TEST_CASE("Second convolutions: a launch throws away the lines it is given, and nothing beside them",
          "[backend_cuda][cuda][down]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  constexpr int kRows = 37, kBefore = 24, kRow = 5 * cuda::Dead::kLine + 40, kPitch = kRow + 72;
  std::vector<std::uint8_t> bytes(kBefore + kRows * kPitch);
  for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<std::uint8_t>(i % 251);
  cuda::DeviceBuffer place;
  REQUIRE(place.upload(bytes.data(), bytes.size()) == cudaSuccess);

  Draw draw(10);
  cudaError_t error = cudaSuccess;
  const auto down =
      cuda::Down::create(native(draw.conv(32, 64, 2, false, 1.F, kSlope)), 16, 16, 1, nullptr, error);
  REQUIRE(down != nullptr);
  const CardImages source({.images = 1, .height = 16, .width = 16, .channels = 32, .gaps = {}, .around = 0},
                          {draw.values(16, 16, 32, 1.F)});
  const CardImages target(
      {.images = 1, .height = 8, .width = 8, .channels = 64, .gaps = {.pixels = 1}, .around = 0});
  const cuda::Dead dead{{cuda::lines_in(place.as<const char>() + kBefore, kRow, kRows, kPitch), {}}};
  REQUIRE(dead.runs[0].lines >= 4);
  REQUIRE(down->run(nullptr, source.first(), target.first(), {.pixels = 1}, dead) == cudaSuccess);

  std::vector<std::uint8_t> after(bytes.size());
  REQUIRE(cudaMemcpy(after.data(), place.as<void>(), after.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
  std::size_t changed = 0;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    const std::size_t at = (i + kPitch - kBefore) % kPitch;
    if (at >= kRow && after[i] != bytes[i]) ++changed;
  }
  CHECK(changed == 0);
}

TEST_CASE("Second convolutions: the kernels refuse what they do not do", "[backend_cuda][down]") {
  Draw draw(9);
  const cuda::RifeNativeConv layer = native(draw.conv(32, 64, 2, false, 1.F, kSlope));
  CHECK(cuda::Down::takes(layer));
  const auto refused = [&](const auto& change) {
    cuda::RifeNativeConv other = layer;
    change(other);
    return !cuda::Down::takes(other);
  };
  CHECK(refused([](auto& l) { l.stride = 1; }));
  CHECK(refused([](auto& l) { l.transposed = true; }));
  CHECK(refused([](auto& l) { l.cout = 96; }));
  CHECK(refused([](auto& l) { l.cin = 24; }));
  CHECK(refused([](auto& l) { l.cin = 128, l.cout = 256; }));
  CHECK(refused([](auto& l) { l.scale.assign(l.slope.size(), 1.F); }));
  CHECK(refused([](auto& l) { l.slope.clear(); }));
  CHECK(refused([](auto& l) { l.slope.back() = .3F; }));
  CHECK(refused([](auto& l) { l.slope.assign(l.slope.size(), 1.5F); }));
  // Several images, or half a row at the end: the layers of TemporalFix only.
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  for (const int inputs : {16, 64, 96}) {
    const cuda::RifeNativeConv other = native(draw.conv(inputs, 2 * inputs, 2, false, 1.F, kSlope));
    for (const auto& [height, images] : {std::pair{8, 2}, std::pair{7, 1}}) {
      cudaError_t error = cudaSuccess;
      CHECK(cuda::Down::create(other, height, 8, images, nullptr, error) == nullptr);
      CHECK(error == cudaErrorInvalidValue);
    }
  }
}

}  // namespace kirari::test
