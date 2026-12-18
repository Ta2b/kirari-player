// The native FP16 SPAN's kernels (nets/span/net.h): 1 MiB of 0xA5 canary after the work zone and after the
// output stays intact and the output is finite, to_pixel writes the ring to the bit of write_rgba16 and
// follows DepthToSpace. Synthetic package (tests/support/span_fp8_synthetic.h). Then the parity of the whole
// network against the FP16 reference on fixed random weights. Without a GPU on which the player enables this
// SPAN (sm 7.5, 8.6, 8.7, 8.9 and 12.0): SKIP.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/span_fp8_synthetic.h"
#include "../backend_cuda/node_parity.h"
#include "gpu/nvidia/io/slice_kernels.h"
#include "gpu/nvidia/nets/span/net.h"
#include "gpu/nvidia/nets/span/ref.h"
#include "gpu/span_fp8/package.h"

namespace kirari::gpu::cuda {
namespace {

constexpr std::size_t kCanary = std::size_t{1} << 20;
constexpr unsigned char kMark = 0xA5;

// True if the first GPU is a card on which the player enables the native FP16 SPAN
// (SpanFp8Net::supported_fp16_device).
bool native_fp16_device() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return false;
  cudaDeviceProp props{};
  return cudaGetDeviceProperties(&props, 0) == cudaSuccess &&
         SpanFp8Net::supported_fp16_device(props.major, props.minor);
}

SpanFp8Weights view(const span_fp8::Package& package) {
  const auto conv = [](const span_fp8::Conv& c) {
    return SpanFp8ConvView{.weights = c.weights.data(), .bias = c.bias.data()};
  };
  SpanFp8Weights weights;
  weights.first = conv(package.first);
  for (std::size_t b = 0; b < package.blocks.size(); ++b) {
    for (std::size_t i = 0; i < 3; ++i) weights.conv[b][i] = conv(package.blocks[b].conv[i]);
    weights.attention[b] = conv(package.blocks[b].attention);
  }
  weights.concat = conv(package.concat);
  weights.pixel = conv(package.pixel);
  return weights;
}

struct DeviceBytes {
  void* data = nullptr;
  explicit DeviceBytes(std::size_t bytes) { REQUIRE(cudaMalloc(&data, bytes) == cudaSuccess); }
  DeviceBytes(const DeviceBytes&) = delete;
  DeviceBytes& operator=(const DeviceBytes&) = delete;
  ~DeviceBytes() { cudaFree(data); }
  unsigned char* at(std::size_t offset) const { return static_cast<unsigned char*>(data) + offset; }
};

bool canary_intact(const unsigned char* device) {
  std::vector<unsigned char> host(kCanary);
  REQUIRE(cudaMemcpy(host.data(), device, kCanary, cudaMemcpyDeviceToHost) == cudaSuccess);
  for (const unsigned char byte : host) {
    if (byte != kMark) return false;
  }
  return true;
}

// An RGBA16 UNORM surface of width×height, set to zero.
struct Surface {
  cudaArray_t array = nullptr;
  cudaSurfaceObject_t object = 0;
  int width = 0, height = 0;
  Surface(int w, int h) : width(w), height(h) {
    const cudaChannelFormatDesc format = cudaCreateChannelDesc<ushort4>();
    REQUIRE(cudaMallocArray(&array, &format, static_cast<std::size_t>(w), static_cast<std::size_t>(h),
                            cudaArraySurfaceLoadStore) == cudaSuccess);
    const std::vector<ushort4> zero(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    REQUIRE(cudaMemcpy2DToArray(array, 0, 0, zero.data(), static_cast<std::size_t>(w) * sizeof(ushort4),
                                static_cast<std::size_t>(w) * sizeof(ushort4), static_cast<std::size_t>(h),
                                cudaMemcpyHostToDevice) == cudaSuccess);
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array;
    REQUIRE(cudaCreateSurfaceObject(&object, &resource) == cudaSuccess);
  }
  Surface(const Surface&) = delete;
  Surface& operator=(const Surface&) = delete;
  ~Surface() {
    cudaDestroySurfaceObject(object);
    cudaFreeArray(array);
  }
  std::vector<ushort4> read() const {
    std::vector<ushort4> host(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
    REQUIRE(cudaMemcpy2DFromArray(host.data(), static_cast<std::size_t>(width) * sizeof(ushort4), array, 0, 0,
                                  static_cast<std::size_t>(width) * sizeof(ushort4),
                                  static_cast<std::size_t>(height), cudaMemcpyDeviceToHost) == cudaSuccess);
    return host;
  }
};

// to_pixel with varied weights and biases: negative outputs, beyond 1 and within [0, 1], so that both bounds
// of unorm16 are used.
void vary_pixel(span_fp8::Package& package) {
  std::uint32_t state = 0x2545F491U;
  const auto next = [&state] {
    state = state * 1664525U + 1013904223U;
    return static_cast<float>(state >> 8U) / static_cast<float>(1U << 24U);
  };
  for (std::uint16_t& bits : package.pixel.weights) {
    const __half value = __float2half((next() - 0.5F) * 0.1F);
    std::memcpy(&bits, &value, sizeof(bits));
  }
  for (float& bias : package.pixel.bias) bias = next() * 1.6F - 0.3F;
}

}  // namespace

TEST_CASE("SPAN FP16 natif : rien n'est lu ni écrit au-delà de la zone de travail et de la sortie",
          "[cuda][span_native]") {
  if (!native_fp16_device()) SKIP("pas de GPU où le SPAN FP16 natif tourne");
  const auto [height, width] =
      GENERATE(std::pair{540, 960}, std::pair{480, 854}, std::pair{900, 1600}, std::pair{1088, 1920});
  INFO(width << "x" << height);
  REQUIRE(span_fp8::size_refusal(height, width).empty());
  const span_fp8::Package package = span_fp8::testing::synthetic();
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string error;
  const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(view(package), height, width, status, error);
  REQUIRE(net != nullptr);

  const auto work = static_cast<std::size_t>(net->workspace_bytes());
  DeviceBytes workspace(work + kCanary);
  REQUIRE(cudaMemset(workspace.data, 0, work) == cudaSuccess);
  REQUIRE(cudaMemset(workspace.at(work), kMark, kCanary) == cudaSuccess);
  const std::size_t in_count =
      std::size_t{3} * static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  const std::size_t out_bytes = in_count * 4 * sizeof(__half);
  std::vector<__half> input(in_count);
  for (std::size_t i = 0; i < in_count; ++i) input[i] = __float2half(static_cast<float>(i % 251) / 250.0F);
  DeviceBytes in(in_count * sizeof(__half));
  REQUIRE(cudaMemcpy(in.data, input.data(), in_count * sizeof(__half), cudaMemcpyHostToDevice) ==
          cudaSuccess);
  DeviceBytes out(out_bytes + kCanary);
  REQUIRE(cudaMemset(out.at(out_bytes), kMark, kCanary) == cudaSuccess);

  net->bind(workspace.data);
  REQUIRE(net->launch(nullptr, in.data, out.data, error));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  CHECK(canary_intact(workspace.at(work)));
  CHECK(canary_intact(out.at(out_bytes)));
  std::vector<__half> output(in_count * 4);
  REQUIRE(cudaMemcpy(output.data(), out.data, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  std::size_t bad = 0;
  for (const __half value : output) {
    if (!std::isfinite(__half2float(value))) ++bad;
  }
  CHECK(bad == 0);
}

TEST_CASE("l'épilogue de to_pixel écrit l'anneau au bit près de write_rgba16", "[cuda][span_native]") {
  if (!native_fp16_device()) SKIP("pas de GPU où le SPAN FP16 natif tourne");
  const auto [height, width] = GENERATE(std::pair{540, 960}, std::pair{480, 854});
  // Whole surface, or smaller than the output (cropped slot: nothing beyond is written).
  const int trim = GENERATE(0, 6);
  INFO(width << "x" << height << ", rognage " << trim);
  span_fp8::Package package = span_fp8::testing::synthetic();
  vary_pixel(package);
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string error;
  const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(view(package), height, width, status, error);
  REQUIRE(net != nullptr);
  DeviceBytes workspace(static_cast<std::size_t>(net->workspace_bytes()));
  const std::size_t in_count =
      std::size_t{3} * static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  std::vector<__half> input(in_count);
  for (std::size_t i = 0; i < in_count; ++i) input[i] = __float2half(static_cast<float>(i % 241) / 240.0F);
  DeviceBytes in(in_count * sizeof(__half));
  REQUIRE(cudaMemcpy(in.data, input.data(), in_count * sizeof(__half), cudaMemcpyHostToDevice) ==
          cudaSuccess);
  DeviceBytes out(in_count * 4 * sizeof(__half));
  const int out_w = 2 * width - trim, out_h = 2 * height - trim;
  const Surface fused(out_w, out_h);
  // The reference is written over the whole surface: write_rgba16 reads the FP16 output with its full width
  // (2 × width), then only the part the cropped slot receives is compared.
  const Surface reference(2 * width, 2 * height);
  const Surface alone(out_w, out_h);

  net->bind(workspace.data);
  REQUIRE(net->launch_body(nullptr, in.data, error));
  REQUIRE(net->launch_tail(nullptr, out.data, SpanFp8Ring{{.object = fused.object}, out_w, out_h}, error));
  const WriteParams params{
      .rgb = out.data, .width = 2 * width, .height = 2 * height, .surface = {.object = reference.object}};
  REQUIRE(launch_write_rgba16(params, nullptr) == cudaSuccess);
  // Without an FP16 output: the ring alone, the same image.
  REQUIRE(net->launch_body(nullptr, in.data, error));
  REQUIRE(net->launch_tail(nullptr, nullptr, SpanFp8Ring{{.object = alone.object}, out_w, out_h}, error));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

  const std::vector<ushort4> a = fused.read();
  const std::vector<ushort4> b = reference.read();
  const std::vector<ushort4> c = alone.read();
  std::size_t differ = 0, differ_alone = 0, low = 0, high = 0;
  for (int y = 0; y < out_h; ++y) {
    for (int x = 0; x < out_w; ++x) {
      const auto at =
          static_cast<std::size_t>(y) * static_cast<std::size_t>(out_w) + static_cast<std::size_t>(x);
      const auto in_full =
          static_cast<std::size_t>(y) * static_cast<std::size_t>(2 * width) + static_cast<std::size_t>(x);
      if (std::memcmp(&a[at], &b[in_full], sizeof(ushort4)) != 0) ++differ;
      if (std::memcmp(&c[at], &b[in_full], sizeof(ushort4)) != 0) ++differ_alone;
      if (b[in_full].x == 0) ++low;
      if (b[in_full].x == 65535) ++high;
    }
  }
  CHECK(differ == 0);
  CHECK(differ_alone == 0);
  CHECK(low > 0);  // both bounds of unorm16 were used
  CHECK(high > 0);
}

TEST_CASE("la sortie FP16 de to_pixel suit DepthToSpace (CRD)", "[cuda][span_native]") {
  if (!native_fp16_device()) SKIP("pas de GPU où le SPAN FP16 natif tourne");
  // A single image: the order of the output pixels is that of the model's DepthToSpace.
  constexpr int kHeight = 64, kWidth = 96;
  span_fp8::Package package =
      span_fp8::testing::synthetic(0.0F);  // zero blocks: the output only depends on the bias
  vary_pixel(package);
  for (std::uint16_t& bits : package.pixel.weights) bits = 0;
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string error;
  const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(view(package), kHeight, kWidth, status, error);
  REQUIRE(net != nullptr);
  DeviceBytes workspace(static_cast<std::size_t>(net->workspace_bytes()));
  const std::size_t in_count = std::size_t{3} * kHeight * kWidth;
  DeviceBytes in(in_count * sizeof(__half));
  REQUIRE(cudaMemset(in.data, 0, in_count * sizeof(__half)) == cudaSuccess);
  DeviceBytes out(in_count * 4 * sizeof(__half));
  net->bind(workspace.data);
  REQUIRE(net->launch(nullptr, in.data, out.data, error));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  std::vector<__half> host(in_count * 4);
  REQUIRE(cudaMemcpy(host.data(), out.data, host.size() * sizeof(__half), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  // Zero weights: each output pixel (c, 4y + bh, 4x + bw) equals the bias of channel 16c + 4bh + bw.
  constexpr int kOutW = 2 * kWidth, kOutH = 2 * kHeight;
  std::size_t wrong = 0;
  for (int c = 0; c < 3; ++c)
    for (int oy = 0; oy < kOutH; ++oy)
      for (int ox = 0; ox < kOutW; ++ox) {
        const float expected = __half2float(
            __float2half(package.pixel.bias[static_cast<std::size_t>(16 * c + 4 * (oy % 4) + ox % 4)]));
        const float got =
            __half2float(host[(static_cast<std::size_t>(c) * kOutH + static_cast<std::size_t>(oy)) * kOutW +
                              static_cast<std::size_t>(ox)]);
        if (got != expected) ++wrong;
      }
  CHECK(wrong == 0);
}

// Per-node parity (node_parity.h): the native FP16 SPAN, sums in f16 then in f32, direct then Winograd,
// against the FP16 reference of the direct convolutions, on fixed random weights and a random image.
TEST_CASE("Parité : le SPAN FP16 natif suit la référence FP16", "[cuda][span_native][parite]") {
  int device_count = 0;
  cudaDeviceProp props{};
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0 ||
      cudaGetDeviceProperties(&props, 0) != cudaSuccess ||
      !SpanFp8Net::supported_fp16_device(props.major, props.minor))
    SKIP("pas de GPU où le SPAN FP16 natif tourne");
  constexpr int kHeight = 96, kWidth = 160;
  span_fp8::Package package = span_fp8::testing::synthetic();
  std::uint32_t state = 0x85EBCA6BU;
  const auto next = [&state] {
    state = state * 1664525U + 1013904223U;
    return static_cast<float>(state >> 8U) / static_cast<float>(1U << 24U) - 0.5F;
  };
  const auto randomize = [&](span_fp8::Conv& conv, float spread) {
    for (std::uint16_t& bits : conv.weights) {
      const __half value = __float2half(next() * spread);
      std::memcpy(&bits, &value, sizeof(bits));
    }
    for (float& bias : conv.bias) bias = next() * 0.05F;
  };
  randomize(package.first, 0.2F);
  for (span_fp8::Block& block : package.blocks) {
    for (span_fp8::Conv& conv : block.conv) randomize(conv, 0.14F);
    randomize(block.attention, 0.4F);
  }
  randomize(package.concat, 0.2F);
  randomize(package.pixel, 0.14F);
  const std::size_t in_count = std::size_t{3} * kHeight * kWidth;
  std::vector<__half> image(in_count);
  for (std::size_t i = 0; i < in_count; ++i) image[i] = __float2half(next() + 0.5F);
  DeviceBytes in(in_count * sizeof(__half));
  REQUIRE(cudaMemcpy(in.data, image.data(), in_count * sizeof(__half), cudaMemcpyHostToDevice) ==
          cudaSuccess);
  const auto read = [&](const DeviceBytes& from) {
    std::vector<__half> half(in_count * 4);
    REQUIRE(cudaMemcpy(half.data(), from.data, half.size() * sizeof(__half), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    std::vector<double> out(half.size());
    for (std::size_t i = 0; i < half.size(); ++i) out[i] = static_cast<double>(__half2float(half[i]));
    return out;
  };
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string error;
  DeviceBytes out_ref(in_count * 4 * sizeof(__half));
  const std::unique_ptr<SpanFp8Reference> reference =
      SpanFp8Reference::create(view(package), kHeight, kWidth, status, error);
  REQUIRE(reference != nullptr);
  REQUIRE(reference->run(nullptr, in.data, out_ref.data, error));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  const std::vector<double> want = read(out_ref);
  for (const SpanNativeSums sums : {SpanNativeSums::F16, SpanNativeSums::F32}) {
    for (const SpanWinograd winograd : {SpanWinograd::Off, SpanWinograd::On}) {
      if (sums == SpanNativeSums::F32 && winograd == SpanWinograd::On) continue;  // Winograd: f16 sums
      SpanFp8Weights weights = view(package);
      weights.sums = sums;
      weights.winograd = winograd;
      const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, kHeight, kWidth, status, error);
      INFO(error);
      REQUIRE(net != nullptr);
      DeviceBytes workspace(static_cast<std::size_t>(net->workspace_bytes()));
      net->bind(workspace.data);
      DeviceBytes out(in_count * 4 * sizeof(__half));
      REQUIRE(net->launch(nullptr, in.data, out.data, error));
      REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
      const std::string node = std::string("span.natif.") + (sums == SpanNativeSums::F32 ? "f32" : "f16") +
                               (winograd == SpanWinograd::On ? ".winograd" : "");
      test::check_node(node, read(out), want,
                       sums == SpanNativeSums::F32 ? 1e-6 : 4e-5);  // measured 6.9e-8 and 3.6e-6
    }
  }
}

}  // namespace kirari::gpu::cuda
