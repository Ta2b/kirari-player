// The second convolutions of the interpolation networks' blocks (kernels/conv/down.h) on the card, without a
// model: each number of inputs against the same layer in double (conv_reference.h), at sizes that are not
// whole cells nor whole units, and the pixels between two rows of the output, which no run may write.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <format>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/down.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "node_parity.h"
#include "onnx/gmfss_grid.h"

namespace kirari::test {
namespace {

namespace cuda = gpu::cuda;

constexpr float kSlope = .2F;

// The largest NMSE, on random numbers: sums in f16, then in f32, where the rounding of the output counts the
// most.
constexpr double tolerance(int inputs) {
  return inputs <= 32 ? 2e-6 : 2e-7;
}

cuda::RifeNativeConv native(const onnx::GmfssGridConv& conv) {
  return {.cin = conv.cin,
          .cout = conv.cout,
          .stride = conv.stride,
          .weights = conv.weights,
          .bias = conv.bias,
          .slope = std::vector<float>(static_cast<std::size_t>(conv.cout), conv.out_slope),
          .scale = {}};
}

// The layer to an output of height × width, gap pixels between its rows.
void check_down(int inputs, int height, int width, int gap, unsigned seed) {
  INFO(std::format("{} inputs, {}x{}, gap {}", inputs, width, height, gap));
  Draw draw(seed);
  const int padded = (inputs + 15) / 16 * 16, outputs = 2 * padded;
  const onnx::GmfssGridConv conv = draw.conv(inputs, outputs, 2, false, 1.F, kSlope);
  const Values in = draw.values(2 * height, 2 * width, inputs, 1.F);
  cudaError_t error = cudaSuccess;
  const auto down = cuda::Down::create(native(conv), height, width, nullptr, error);
  INFO(cudaGetErrorString(error));
  REQUIRE(down != nullptr);

  const std::vector<std::uint16_t> from = packed(in, Layout::kPixels, padded);
  const auto row = static_cast<std::size_t>(width * outputs),
             whole = row + static_cast<std::size_t>(gap * outputs);
  constexpr std::uint16_t kUntouched = 0x7e01;
  std::vector<std::uint16_t> to(whole * static_cast<std::size_t>(height), kUntouched);
  cuda::DeviceBuffer source, target;
  REQUIRE(source.upload(from.data(), from.size() * sizeof(std::uint16_t)) == cudaSuccess);
  REQUIRE(target.upload(to.data(), to.size() * sizeof(std::uint16_t)) == cudaSuccess);
  REQUIRE(down->run(nullptr, source.as<void>(), target.as<void>(), gap) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(to.data(), target.as<void>(), to.size() * sizeof(std::uint16_t),
                     cudaMemcpyDeviceToHost) == cudaSuccess);

  std::vector<std::uint16_t> image;
  bool untouched = true;
  for (std::size_t y = 0; y < static_cast<std::size_t>(height); ++y) {
    const auto start = to.begin() + static_cast<std::ptrdiff_t>(y * whole);
    const auto end = start + static_cast<std::ptrdiff_t>(row);
    image.insert(image.end(), start, end);
    untouched = untouched && std::all_of(end, start + static_cast<std::ptrdiff_t>(whole),
                                         [](std::uint16_t v) { return v == kUntouched; });
  }
  CHECK(untouched);
  check_node(std::format("conv.down.{}.{}x{}", inputs, width, height),
             unpacked(image, Layout::kPixels, height, width, outputs).v, convolved(conv, in, nullptr).v,
             tolerance(inputs));
}

}  // namespace

TEST_CASE("Second convolutions: every number of inputs against the layer in double",
          "[backend_cuda][cuda][down][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  unsigned seed = 1;
  for (const int inputs : {16, 32, 48, 64, 96}) {
    // Parts of a cell and of a unit, a single pixel, then the coarse blocks of RIFE at 1080p.
    check_down(inputs, 21, 37, 1, seed++);
    check_down(inputs, 23, 8, 3, seed++);
    check_down(inputs, 1, 1, 1, seed++);
    check_down(inputs, 6, 33, 0, seed++);
    check_down(inputs, 68, 120, 1, seed++);
  }
  check_down(12, 34, 60, 1, seed);  // GMFSS's IFNet reads 12 of the 16 channels stored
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
  CHECK(refused([](auto& l) { l.cin = 128, l.cout = 256; }));
  CHECK(refused([](auto& l) { l.scale.assign(l.slope.size(), 1.F); }));
  CHECK(refused([](auto& l) { l.slope.clear(); }));
  CHECK(refused([](auto& l) { l.slope.back() = .3F; }));
  CHECK(refused([](auto& l) { l.slope.assign(l.slope.size(), 1.5F); }));
}

}  // namespace kirari::test
