// The native FP16 SPAN (docs/cuda-kernels.md) on fixed random weights: it follows the FP16 reference
// (nets/span/ref.h), the shared weights give the same output to the bit, Winograd follows the direct path
// without the bands or the moving tiles changing a bit, the resident Winograd follows the reference more
// closely than the direct path and its waves change nothing, and the compact work area changes none. Without
// a GPU on which the player enables this SPAN (sm 7.5, 8.6, 8.7, 8.9 and 12.0): SKIP.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "gpu/nvidia/nets/span/net.h"
#include "gpu/nvidia/nets/span/ref.h"
#include "gpu/nvidia/nets/span/view.h"
#include "gpu/span_fp8/package.h"
#include "span_random.h"

namespace kirari::gpu::cuda {
namespace {

constexpr int kHeight = 96, kWidth = 160;
constexpr std::size_t kInCount = std::size_t{3} * kHeight * kWidth;

// True if the first GPU is a card on which the player enables the native FP16 SPAN
// (SpanFp8Net::supported_fp16_device).
bool native_fp16_device() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return false;
  cudaDeviceProp props{};
  return cudaGetDeviceProperties(&props, 0) == cudaSuccess &&
         SpanFp8Net::supported_fp16_device(props.major, props.minor);
}

struct DeviceBytes {
  void* data = nullptr;
  explicit DeviceBytes(std::size_t bytes) { REQUIRE(cudaMalloc(&data, bytes) == cudaSuccess); }
  DeviceBytes(const DeviceBytes&) = delete;
  DeviceBytes& operator=(const DeviceBytes&) = delete;
  ~DeviceBytes() { cudaFree(data); }
};

// A launch of net on in, the 3 × 2H × 2W output with its original FP16 bits.
std::vector<__half> launch_half(SpanFp8Net& net, const DeviceBytes& in) {
  DeviceBytes out(kInCount * 4 * sizeof(__half));
  std::string error;
  REQUIRE(net.launch(nullptr, in.data, out.data, error));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  std::vector<__half> half(kInCount * 4);
  REQUIRE(cudaMemcpy(half.data(), out.data, half.size() * sizeof(__half), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  return half;
}

std::vector<double> launch_once(SpanFp8Net& net, const DeviceBytes& in) {
  const auto half = launch_half(net, in);
  std::vector<double> values(half.size());
  for (std::size_t i = 0; i < half.size(); ++i) values[i] = static_cast<double>(__half2float(half[i]));
  return values;
}

// Signal-to-noise ratio of got against expected, in dB.
double snr_db(const std::vector<double>& expected, const std::vector<double>& got) {
  double mean = 0.0;
  for (const double v : expected) mean += v;
  mean /= static_cast<double>(expected.size());
  double signal = 0.0, noise = 0.0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    REQUIRE(std::isfinite(got[i]));
    signal += (expected[i] - mean) * (expected[i] - mean);
    noise += (got[i] - expected[i]) * (got[i] - expected[i]);
  }
  REQUIRE(signal > 0.0);
  return 10.0 * std::log10(signal / std::max(noise, 1e-30));
}

}  // namespace

// The native FP16 SPAN follows the FP16 reference (nets/span/ref.h), which computes the same network in 64
// channels, f32 sums. At 48 real channels, the native body computes in 48. Only the order of the sums and
// their f16, or f32, remain (SpanNativeSums).
TEST_CASE("Native FP16 SPAN: follows the FP16 reference", "[cuda][span_native][parity]") {
  if (!native_fp16_device()) SKIP("no GPU where the native FP16 SPAN runs");
  const int real = GENERATE(48, 64);
  const SpanNativeSums sums = GENERATE(SpanNativeSums::F16, SpanNativeSums::F32);
  INFO(real << " channels, sums " << static_cast<int>(sums));
  Random random;
  span_fp8::Package package = random_package(random, real, real == 48 ? 5 : 8);
  std::vector<__half> image(kInCount);
  for (__half& value : image) value = __float2half(random.next() + 0.5F);
  DeviceBytes in(kInCount * sizeof(__half));
  REQUIRE(cudaMemcpy(in.data, image.data(), kInCount * sizeof(__half), cudaMemcpyHostToDevice) ==
          cudaSuccess);

  SpanFp8Status status = SpanFp8Status::Ok;
  std::string error;
  const std::unique_ptr<SpanFp8Reference> reference =
      SpanFp8Reference::create(span_fp8_view(package), kHeight, kWidth, status, error);
  REQUIRE(reference != nullptr);
  DeviceBytes expected(kInCount * 4 * sizeof(__half));
  REQUIRE(reference->run(nullptr, in.data, expected.data, error));
  std::vector<__half> half(kInCount * 4);
  REQUIRE(cudaMemcpy(half.data(), expected.data, half.size() * sizeof(__half), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  std::vector<double> want(half.size());
  for (std::size_t i = 0; i < half.size(); ++i) want[i] = static_cast<double>(__half2float(half[i]));

  SpanFp8Weights weights = span_fp8_view(package);
  weights.sums = sums;
  const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, kHeight, kWidth, status, error);
  INFO(error);
  REQUIRE(net != nullptr);
  DeviceBytes workspace(static_cast<std::size_t>(net->workspace_bytes()));
  net->bind(workspace.data);
  const double snr = snr_db(want, launch_once(*net, in));
  INFO("SNR of the FP16 in kernels against the reference: " << snr << " dB");
  CHECK(snr >= 30.0);
}

// The shared weights (SpanFp8Weights::shared_weights) only change where the weights of each step come from:
// the same products, the same order of the sums. The output must be that of the ordinary path, to the bit.
TEST_CASE("Native FP16 SPAN: the shared weights render the same output to the bit",
          "[cuda][span_native][parity]") {
  if (!native_fp16_device()) SKIP("no GPU where the native FP16 SPAN runs");
  const int real = GENERATE(48, 64);
  const SpanNativeSums sums = GENERATE(SpanNativeSums::F16, SpanNativeSums::F32);
  INFO(real << " channels, sums " << static_cast<int>(sums));
  Random random;
  span_fp8::Package package = random_package(random, real, real == 48 ? 5 : 8);
  std::vector<__half> image(kInCount);
  for (__half& value : image) value = __float2half(random.next() + 0.5F);
  DeviceBytes in(kInCount * sizeof(__half));
  REQUIRE(cudaMemcpy(in.data, image.data(), kInCount * sizeof(__half), cudaMemcpyHostToDevice) ==
          cudaSuccess);
  std::vector<double> outputs[2];
  for (const bool shared : {false, true}) {
    SpanFp8Weights weights = span_fp8_view(package);
    weights.sums = sums;
    weights.shared_weights = shared ? SpanSharedWeights::On : SpanSharedWeights::Off;
    SpanFp8Status status = SpanFp8Status::Ok;
    std::string error;
    const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, kHeight, kWidth, status, error);
    INFO(error);
    REQUIRE(net != nullptr);
    DeviceBytes workspace(static_cast<std::size_t>(net->workspace_bytes()));
    net->bind(workspace.data);
    outputs[shared ? 1 : 0] = launch_once(*net, in);
  }
  CHECK(outputs[0] == outputs[1]);
}

namespace {

void check_layered_tiles(SpanFp8Net& net, const DeviceBytes& in, const DeviceBytes& workspace,
                         bool second_direct) {
  const auto expected = launch_half(net, in);
  const auto grid = net.tile_grid();
  REQUIRE(grid.count() >= 3);
  std::vector<std::uint8_t> core(static_cast<std::size_t>(grid.count()));
  core.front() = core.back() = 1;
  std::vector<std::uint32_t> masks(kSpanBodyMaskWords + kernels::kSpanTileMaskWords);
  net.pack_tile_layers(core, masks.data());
  if (second_direct) {
    // On this 3 × 6 grid, c1 has a vertical halo of three tiles with the direct c2.
    const auto first_c1 = std::span(masks).subspan(kernels::kSpanTileMaskWords, kernels::kSpanTileMaskWords);
    int active = 0;
    for (const auto word : first_c1) active += std::popcount(word);
    CHECK(active == 14);
  }
  kernels::pack_span_tiles(core, std::span(masks).subspan(kSpanBodyMaskWords));
  DeviceBytes device(masks.size() * sizeof(masks[0]));
  REQUIRE(cudaMemcpy(device.data, masks.data(), masks.size() * sizeof(masks[0]), cudaMemcpyHostToDevice) ==
          cudaSuccess);
  auto* words = static_cast<const std::uint32_t*>(device.data);
  DeviceBytes output(expected.size() * sizeof(__half));
  REQUIRE(cudaMemset(output.data, 0, expected.size() * sizeof(__half)) == cudaSuccess);
  REQUIRE(cudaMemset(workspace.data, 0x7d, static_cast<std::size_t>(net.workspace_bytes())) == cudaSuccess);
  net.set_tile_masks(words, words + kSpanBodyMaskWords, true);
  std::string error;
  REQUIRE(net.launch(nullptr, in.data, output.data, error));
  std::vector<__half> actual(expected.size());
  REQUIRE(cudaMemcpy(actual.data(), output.data, actual.size() * sizeof(__half), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  net.set_tile_masks(nullptr, nullptr);

  constexpr int output_width = 2 * kWidth;
  constexpr int output_plane = 4 * kWidth * kHeight;
  std::size_t differences = 0;
  for (std::size_t index = 0; index < actual.size(); ++index) {
    const int px = static_cast<int>(index % output_plane);
    const int col = (px % output_width) / (grid.tile_w * grid.scale);
    const int row = (px / output_width) / (grid.tile_h * grid.scale);
    const auto tile = static_cast<std::size_t>(row * grid.cols + col);
    const auto expected_bits = core[tile] != 0 ? __half_as_ushort(expected[index]) : 0U;
    differences += __half_as_ushort(actual[index]) != expected_bits;
  }
  CHECK(differences == 0);
}

}  // namespace

// Winograd rounds differently from the direct convolution. For each, a band of odd height must keep the same
// phase and the same bits as the computation without bands.
TEST_CASE("Native FP16 SPAN: Winograd follows the direct path, and the bands do not change it",
          "[cuda][span_native][parity]") {
  if (!native_fp16_device()) SKIP("no GPU where the native FP16 SPAN runs");
  const auto [channels, mode] =
      GENERATE(std::pair(64, SpanWinograd::Vertical), std::pair(48, SpanWinograd::Vertical),
               std::pair(48, SpanWinograd::VerticalSecondDirect));
  INFO("Winograd mode: " << static_cast<int>(mode) << ", channels: " << channels);
  Random random;
  span_fp8::Package package = random_package(random, channels, channels == 48 ? 5 : 8);
  std::vector<__half> image(kInCount);
  for (__half& value : image) value = __float2half(random.next() + 0.5F);
  DeviceBytes in(kInCount * sizeof(__half));
  REQUIRE(cudaMemcpy(in.data, image.data(), kInCount * sizeof(__half), cudaMemcpyHostToDevice) ==
          cudaSuccess);
  const auto run = [&](SpanWinograd winograd, int band) {
    SpanFp8Weights weights = span_fp8_view(package);
    weights.winograd = winograd;
    weights.band = band;
    SpanFp8Status status = SpanFp8Status::Ok;
    std::string error;
    const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, kHeight, kWidth, status, error);
    INFO(error);
    REQUIRE(net != nullptr);
    DeviceBytes workspace(static_cast<std::size_t>(net->workspace_bytes()));
    net->bind(workspace.data);
    const auto grid = net->tile_grid();
    REQUIRE(grid.accepts_shift(2, 4));
    const bool second_direct = winograd == SpanWinograd::VerticalSecondDirect;
    const bool vertical =
        winograd == SpanWinograd::Vertical || winograd == SpanWinograd::VerticalUnrolled || second_direct;
    CHECK(grid.accepts_shift(2, 2) == !vertical);
    if (band == 5) check_layered_tiles(*net, in, workspace, second_direct);
    return launch_once(*net, in);
  };
  const std::vector<double> direct = run(SpanWinograd::Off, 0), wino = run(mode, 0);
  const double snr = snr_db(direct, wino);
  INFO("SNR of Winograd against the direct path: " << snr << " dB");
  CHECK(snr >= 50.0);
  CHECK(run(mode, 5) == wino);
  if (channels == 64 && mode == SpanWinograd::Vertical) CHECK(run(SpanWinograd::VerticalUnrolled, 5) == wino);
}

// The resident Winograd (nets/span/resident.cu, nets/span/turing.cu on an RTX 20) against the reference and
// against the direct path with f16 sums, at sizes that cut its tiles, its cells and the pieces of the image,
// down to less than one of each. Then in waves, whose tensors are rings filled with NaN before the launch: a
// row read before it is written, or after another one took its place, would show; so would, on an RTX 20,
// what the last image left around the tensors.
TEST_CASE("Native FP16 SPAN: the resident Winograd follows the reference, and the waves do not change it",
          "[cuda][span_native][parity]") {
  if (!native_fp16_device()) SKIP("no GPU where the native FP16 SPAN runs");
  const int channels = GENERATE(48, 64);
  if (!SpanFp8Net::resident_winograd(channels)) SKIP("no GPU that holds the resident Winograd");
  const SpanWinograd form = GENERATE(SpanWinograd::Resident, SpanWinograd::ResidentRuns);
  const bool runs = form == SpanWinograd::ResidentRuns;
  if (runs && !SpanFp8Net::resident_runs()) SKIP("no f16 sums around the blocks on an RTX 20");
  const auto [height, width] = GENERATE(std::pair(96, 160), std::pair(202, 334), std::pair(6, 138),
                                        std::pair(134, 10), std::pair(2, 2));
  REQUIRE(span_fp8::size_refusal(height, width).empty());
  INFO(channels << " channels, " << width << "x" << height << (runs ? ", f16 sums around the blocks" : ""));
  const std::size_t count =
      std::size_t{3} * static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
  Random random;
  span_fp8::Package package = random_package(random, channels, channels == 48 ? 5 : 8);
  std::vector<__half> image(count);
  for (__half& value : image) value = __float2half(random.next() + 0.5F);
  DeviceBytes in(count * sizeof(__half)), out(count * 4 * sizeof(__half));
  REQUIRE(cudaMemcpy(in.data, image.data(), count * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);
  SpanFp8Status status = SpanFp8Status::Ok;
  std::string error;
  const auto fetch = [&] {
    std::vector<__half> half(count * 4);
    REQUIRE(cudaMemcpy(half.data(), out.data, half.size() * sizeof(__half), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    std::vector<double> values(half.size());
    for (std::size_t i = 0; i < half.size(); ++i) values[i] = static_cast<double>(__half2float(half[i]));
    return values;
  };
  const auto run = [&](SpanWinograd winograd, int band) {
    SpanFp8Weights weights = span_fp8_view(package);
    weights.winograd = winograd;
    weights.band = band;
    const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, height, width, status, error);
    INFO(error);
    REQUIRE(net != nullptr);
    if (winograd == form) CHECK(!net->tile_grid().usable());
    const auto bytes = static_cast<std::size_t>(net->workspace_bytes());
    DeviceBytes workspace(bytes);
    REQUIRE(cudaMemset(workspace.data, 0xff, bytes) == cudaSuccess);
    net->bind(workspace.data);
    REQUIRE(net->launch(nullptr, in.data, out.data, error));
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    return fetch();
  };
  const std::unique_ptr<SpanFp8Reference> reference =
      SpanFp8Reference::create(span_fp8_view(package), height, width, status, error);
  REQUIRE(reference != nullptr);
  REQUIRE(reference->run(nullptr, in.data, out.data, error));
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  const std::vector<double> want = fetch(), whole = run(form, 0);
  const double direct = snr_db(want, run(SpanWinograd::Off, 0)), resident = snr_db(want, whole);
  INFO("SNR against the reference: " << resident << " dB, direct with f16 sums " << direct << " dB");
  // A single cell answers close to zero, where the direct f16 sums round finer than those around the middle
  // of the colours (nets/span/centred.h).
  CHECK(resident > (runs && height == 2 ? 45.0 : direct));
  for (const int band : {1, 12, 20, 32, height / 2 - 1}) {
    INFO("waves of " << band << " rows");
    CHECK(run(form, band) == whole);
  }
}

// The compact work area (rolling temporaries of the direct path, served after a refused allocation at load
// time) renders the bits of the full area: a row folded too early would only show lower in the frame. 320
// rows (160 at half resolution) in bands of 32: the 64-row depth folds them.
TEST_CASE("Native FP16 SPAN: the compact work area renders the bits of the full area",
          "[cuda][span_native][parity]") {
  if (!native_fp16_device()) SKIP("no GPU where the native FP16 SPAN runs");
  constexpr int height = 320, width = kWidth;
  constexpr std::size_t count = std::size_t{3} * height * width;
  Random random;
  span_fp8::Package package = random_package(random, 64, 8);
  std::vector<__half> image(count);
  for (__half& value : image) value = __float2half(random.next() + 0.5F);
  DeviceBytes in(count * sizeof(__half));
  REQUIRE(cudaMemcpy(in.data, image.data(), count * sizeof(__half), cudaMemcpyHostToDevice) == cudaSuccess);
  const auto run = [&](bool compact, std::int64_t& bytes) {
    SpanFp8Weights weights = span_fp8_view(package);
    weights.sums = SpanNativeSums::F16;
    weights.winograd = SpanWinograd::Off;
    weights.shared_weights = SpanSharedWeights::Off;
    weights.band = 32;
    weights.compact_workspace = compact;
    SpanFp8Status status = SpanFp8Status::Ok;
    std::string error;
    const std::unique_ptr<SpanFp8Net> net = SpanFp8Net::create(weights, height, width, status, error);
    INFO(error);
    REQUIRE(net != nullptr);
    bytes = net->workspace_bytes();
    DeviceBytes workspace(static_cast<std::size_t>(bytes));
    REQUIRE(cudaMemset(workspace.data, 0x7d, static_cast<std::size_t>(bytes)) == cudaSuccess);
    net->bind(workspace.data);
    DeviceBytes out(count * 4 * sizeof(__half));
    REQUIRE(net->launch(nullptr, in.data, out.data, error));
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<std::uint16_t> bits(count * 4);
    REQUIRE(cudaMemcpy(bits.data(), out.data, bits.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    return bits;
  };
  std::int64_t full_bytes = 0, compact_bytes = 0;
  const std::vector<std::uint16_t> full = run(false, full_bytes);
  const std::vector<std::uint16_t> compact = run(true, compact_bytes);
  CHECK(compact_bytes < full_bytes);  // the rolling rows are in use
  CHECK(compact == full);
}

}  // namespace kirari::gpu::cuda
