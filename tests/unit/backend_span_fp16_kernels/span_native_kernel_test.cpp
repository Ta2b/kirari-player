// The native FP16 SPAN's kernels (nets/span/net.h): 1 MiB of 0xA5 canary after the work zone and after the
// output stays intact and the output is finite, to_pixel writes the ring to the bit of write_rgba16 and
// follows DepthToSpace. Synthetic package (tests/support/span_fp8_synthetic.h). Then the parity of the whole
// network against the FP16 reference on fixed random weights, at a small size and at 1080p, where the player
// takes paths of its own (vertical Winograd, C48, gated epilogues). Without a GPU on which the player enables
// this SPAN (sm 7.5, 8.6, 8.7, 8.9 and 12.0): SKIP.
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
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/span_fp8_synthetic.h"
#include "../backend_cuda/node_parity.h"
#include "gpu/nvidia/io/slice_kernels.h"
#include "gpu/nvidia/nets/span/net.h"
#include "gpu/nvidia/nets/span/ref.h"
#include "gpu/nvidia/nets/span/view.h"
#include "gpu/span_fp8/package.h"
#include "span_random.h"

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

// A slot of the ring of width×height, set to zero.
struct Surface {
  cudaArray_t array = nullptr;
  RingSurface ring;
  std::size_t words, pitch, rows;  // of 32 bits, in a pixel; bytes of a row
  Surface(int width, int height, RingPacking packing, bool dither)
      : ring{.packing = packing, .dither = dither},
        words(packing == RingPacking::Rgb10a2 ? 1 : 2),
        pitch(static_cast<std::size_t>(width) * words * sizeof(std::uint32_t)),
        rows(static_cast<std::size_t>(height)) {
    const cudaChannelFormatDesc format =
        words == 1 ? cudaCreateChannelDesc<unsigned int>() : cudaCreateChannelDesc<ushort4>();
    REQUIRE(cudaMallocArray(&array, &format, static_cast<std::size_t>(width), rows,
                            cudaArraySurfaceLoadStore) == cudaSuccess);
    const std::vector<unsigned char> zero(pitch * rows);
    REQUIRE(cudaMemcpy2DToArray(array, 0, 0, zero.data(), pitch, pitch, rows, cudaMemcpyHostToDevice) ==
            cudaSuccess);
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array;
    REQUIRE(cudaCreateSurfaceObject(&ring.object, &resource) == cudaSuccess);
  }
  Surface(const Surface&) = delete;
  Surface& operator=(const Surface&) = delete;
  ~Surface() {
    cudaDestroySurfaceObject(ring.object);
    cudaFreeArray(array);
  }
  std::vector<std::uint32_t> read() const {
    std::vector<std::uint32_t> host(pitch / sizeof(std::uint32_t) * rows);
    REQUIRE(cudaMemcpy2DFromArray(host.data(), pitch, array, 0, 0, pitch, rows, cudaMemcpyDeviceToHost) ==
            cudaSuccess);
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

// Whether this device has that form of the network, with 64 channels.
bool runs_here(SpanWinograd winograd) {
  if (winograd == SpanWinograd::Off) return true;
  return SpanFp8Net::resident_winograd(span_fp8::kChannels) &&
         (winograd == SpanWinograd::Resident || SpanFp8Net::resident_runs());
}

}  // namespace

TEST_CASE("Native FP16 SPAN: nothing is read or written beyond the work area and the output",
          "[cuda][span_native]") {
  if (!native_fp16_device()) SKIP("no GPU where the native FP16 SPAN runs");
  const auto [height, width] =
      GENERATE(std::pair{540, 960}, std::pair{480, 854}, std::pair{900, 1600}, std::pair{1088, 1920});
  const SpanWinograd winograd =
      GENERATE(SpanWinograd::Off, SpanWinograd::Resident, SpanWinograd::ResidentRuns);
  if (!runs_here(winograd)) SKIP("no GPU for this form of the resident Winograd");
  INFO(width << "x" << height << ", Winograd mode " << static_cast<int>(winograd));
  REQUIRE(span_fp8::size_refusal(height, width).empty());
  const span_fp8::Package package = span_fp8::testing::synthetic();
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string error;
  SpanFp8Weights weights = view(package);
  weights.winograd = winograd;
  const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, height, width, status, error);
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

TEST_CASE("the to_pixel epilogue writes the ring to the bit of write_rgba16", "[cuda][span_native][parity]") {
  if (!native_fp16_device()) SKIP("no GPU where the native FP16 SPAN runs");
  const auto [packing, dither] =
      GENERATE(std::pair{RingPacking::Rgba16, false}, std::pair{RingPacking::Rgb10a2, false},
               std::pair{RingPacking::Rgb10a2, true});
  const auto [height, width] = GENERATE(std::pair{540, 960}, std::pair{480, 854});
  // Whole surface, or smaller than the output (cropped slot: nothing beyond is written).
  const int trim = GENERATE(0, 6);
  const SpanWinograd winograd =
      GENERATE(SpanWinograd::Off, SpanWinograd::Resident, SpanWinograd::ResidentRuns);
  if (!runs_here(winograd)) SKIP("no GPU for this form of the resident Winograd");
  INFO(width << "x" << height << ", trim " << trim << ", Winograd mode " << static_cast<int>(winograd)
             << ", packing " << static_cast<int>(packing) << ", dither " << dither);
  Random random;
  span_fp8::Package package = random_package(random, 64, 8);
  vary_pixel(package);
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string error;
  SpanFp8Weights weights = view(package);
  weights.winograd = winograd;
  const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, height, width, status, error);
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
  const Surface fused(out_w, out_h, packing, dither);
  // The reference is written over the whole surface: write_rgba16 reads the FP16 output with its full width
  // (2 × width), then only the part the cropped slot receives is compared.
  const Surface reference(2 * width, 2 * height, packing, dither);
  const Surface alone(out_w, out_h, packing, dither);

  net->bind(workspace.data);
  REQUIRE(net->launch_body(nullptr, in.data, error));
  REQUIRE(net->launch_tail(nullptr, out.data, SpanFp8Ring{fused.ring, out_w, out_h}, error));
  const WriteParams params{
      .rgb = out.data, .width = 2 * width, .height = 2 * height, .surface = reference.ring};
  REQUIRE(launch_write_rgba16(params, nullptr) == cudaSuccess);
  // Without an FP16 output: the ring alone, the same image.
  REQUIRE(net->launch_body(nullptr, in.data, error));
  REQUIRE(net->launch_tail(nullptr, nullptr, SpanFp8Ring{alone.ring, out_w, out_h}, error));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);

  const std::vector<std::uint32_t> a = fused.read(), b = reference.read(), c = alone.read();
  const std::uint32_t top = packing == RingPacking::Rgb10a2 ? 1023U : 65535U;  // of the red
  std::size_t differ = 0, differ_alone = 0, low = 0, high = 0;
  for (std::size_t y = 0; y < fused.rows; ++y) {
    for (std::size_t x = 0; x < static_cast<std::size_t>(out_w); ++x) {
      const std::uint32_t* const want = &b[(y * static_cast<std::size_t>(2 * width) + x) * fused.words];
      const std::size_t at = (y * static_cast<std::size_t>(out_w) + x) * fused.words;
      const std::size_t bytes = fused.words * sizeof(std::uint32_t);
      if (std::memcmp(&a[at], want, bytes) != 0) ++differ;
      if (std::memcmp(&c[at], want, bytes) != 0) ++differ_alone;
      if ((*want & top) == 0U) ++low;
      if ((*want & top) == top) ++high;
    }
  }
  CHECK(differ == 0);
  CHECK(differ_alone == 0);
  CHECK(low > 0);  // both bounds were used
  CHECK(high > 0);
}

TEST_CASE("the FP16 output of to_pixel follows DepthToSpace (CRD)", "[cuda][span_native][parity]") {
  if (!native_fp16_device()) SKIP("no GPU where the native FP16 SPAN runs");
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
TEST_CASE("Parity: the native FP16 SPAN follows the FP16 reference", "[cuda][span_native][parity]") {
  int device_count = 0;
  cudaDeviceProp props{};
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0 ||
      cudaGetDeviceProperties(&props, 0) != cudaSuccess ||
      !SpanFp8Net::supported_fp16_device(props.major, props.minor))
    SKIP("no GPU where the native FP16 SPAN runs");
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
    SpanFp8Weights weights = view(package);
    weights.sums = sums;
    weights.winograd = SpanWinograd::Off;
    const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, kHeight, kWidth, status, error);
    INFO(error);
    REQUIRE(net != nullptr);
    DeviceBytes workspace(static_cast<std::size_t>(net->workspace_bytes()));
    net->bind(workspace.data);
    DeviceBytes out(in_count * 4 * sizeof(__half));
    REQUIRE(net->launch(nullptr, in.data, out.data, error));
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    const std::string node = std::string("span.native.") + (sums == SpanNativeSums::F32 ? "f32" : "f16");
    test::check_node(node, read(out), want,
                     sums == SpanNativeSums::F32 ? 1e-6 : 4e-5);  // measured 6.9e-8 and 3.6e-6
  }
}

// The paths the player loads for a 1080p source (SpanFp8Engine::validate_nets): the resident Winograd, the
// vertical one unrolled (b8f64, and b5f48 Performance), its second convolution direct (Sharp1), the C48 ReLU
// stores, and the direct path, at 1920 × 1080, where the gated epilogues, the L1 halos and the compact second
// convolution are only taken (fw 960, fh 540, on the measurement card: tuned_card). Each against
// the FP16 reference by check_node; the ReLU stores must also give the bits of the unrolled path (the
// engine keeps them only then).
TEST_CASE("Parity: the native FP16 SPAN's 1080p paths follow the FP16 reference",
          "[cuda][span_native][parity]") {
  if (!native_fp16_device()) SKIP("no GPU where the native FP16 SPAN runs");
  constexpr int kHeight = 1080, kWidth = 1920;
  REQUIRE(span_fp8::size_refusal(kHeight, kWidth).empty());
  const int real = GENERATE(48, 64);
  INFO(real << " channels, " << kWidth << "x" << kHeight);
  Random random;
  const span_fp8::Package package = random_package(random, real, real == 48 ? 5 : 8);
  const std::size_t in_count = std::size_t{3} * kHeight * kWidth;
  std::vector<__half> image(in_count);
  for (__half& value : image) value = __float2half(random.next() + 0.5F);
  DeviceBytes in(in_count * sizeof(__half));
  REQUIRE(cudaMemcpy(in.data, image.data(), in_count * sizeof(__half), cudaMemcpyHostToDevice) ==
          cudaSuccess);
  const auto read = [&](const DeviceBytes& from) {
    std::vector<__half> half(in_count * 4);
    REQUIRE(cudaMemcpy(half.data(), from.data, half.size() * sizeof(__half), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    return half;
  };
  const auto values = [](const std::vector<__half>& half) {
    std::vector<double> out(half.size());
    for (std::size_t i = 0; i < half.size(); ++i) out[i] = static_cast<double>(__half2float(half[i]));
    return out;
  };
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string error;
  DeviceBytes out_ref(in_count * 4 * sizeof(__half));
  const std::unique_ptr<SpanFp8Reference> reference =
      SpanFp8Reference::create(span_fp8_view(package), kHeight, kWidth, status, error);
  INFO(error);
  REQUIRE(reference != nullptr);
  REQUIRE(reference->run(nullptr, in.data, out_ref.data, error));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  const std::vector<double> want = values(read(out_ref));

  struct Path {
    SpanWinograd winograd;
    SpanNativeSums sums;
    const char* name;
  };
  std::vector<Path> paths{{SpanWinograd::Off, SpanNativeSums::F16, "direct.f16"},
                          {SpanWinograd::Off, SpanNativeSums::F32, "direct.f32"},
                          {SpanWinograd::VerticalUnrolled, SpanNativeSums::F16, "vertical_unrolled"}};
  if (SpanFp8Net::resident_winograd(real)) {
    paths.push_back({SpanWinograd::Resident, SpanNativeSums::F16, "resident"});
    if (SpanFp8Net::resident_runs())
      paths.push_back({SpanWinograd::ResidentRuns, SpanNativeSums::F16, "resident_runs"});
  }
  if (real == 48) {
    paths.push_back({SpanWinograd::VerticalSecondDirect, SpanNativeSums::F16, "vertical_second_direct"});
    paths.push_back({SpanWinograd::VerticalDirectRelu, SpanNativeSums::F16, "vertical_direct_relu"});
  }
  std::vector<__half> unrolled;
  for (const Path& path : paths) {
    SpanFp8Weights weights = span_fp8_view(package);
    weights.winograd = path.winograd;
    weights.sums = path.sums;
    const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, kHeight, kWidth, status, error);
    INFO(path.name << ": " << error);
    REQUIRE(net != nullptr);
    DeviceBytes workspace(static_cast<std::size_t>(net->workspace_bytes()));
    net->bind(workspace.data);
    DeviceBytes out(in_count * 4 * sizeof(__half));
    REQUIRE(net->launch(nullptr, in.data, out.data, error));
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    const std::vector<__half> got = read(out);
    // f16 sums: the tolerance of the small-size parity (4e-5, measured 3.6e-6 there); to be measured here
    // (parity.tsv) and tightened.
    test::check_node(std::string("span.native.1080p.c") + std::to_string(real) + "." + path.name, values(got),
                     want, path.sums == SpanNativeSums::F32 ? 1e-6 : 4e-5);
    if (path.winograd == SpanWinograd::VerticalUnrolled) unrolled = got;
    if (path.winograd == SpanWinograd::VerticalDirectRelu) {
      REQUIRE(unrolled.size() == got.size());
      CHECK(std::memcmp(got.data(), unrolled.data(), got.size() * sizeof(__half)) == 0);
    }
  }
}

}  // namespace kirari::gpu::cuda
