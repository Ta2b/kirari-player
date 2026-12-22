// Fused RIFE (kernels/spec/rife_fused.h) in the CUDA backend: the three CUDA kernels against the CPU
// reference in double (kernels/ref/rife_fused.h), on random data, for the catalogue's two splits (4.25: 8, 8,
// 4, 2, 1; 4.22 lite: 8, 4, 2, 1).
#include "kernels/ref/rife_fused.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "kernels/ref/half.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/rife_fused.h"
#include "node_parity.h"

namespace kirari::test {
namespace {

using gpu::cuda::FusedEntryParams;
using gpu::cuda::FusedFinishParams;
using gpu::cuda::FusedGlueParams;

// A device buffer freed on exit.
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

std::vector<std::uint16_t> to_half(const std::vector<double>& values) {
  std::vector<std::uint16_t> half(values.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    half[i] = kernels::ref::float_to_half(static_cast<float>(values[i]));
  return half;
}

// The values as the GPU will read them: rounded to FP16.
std::vector<double> rounded(const std::vector<double>& values) {
  std::vector<double> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    out[i] = static_cast<double>(
        kernels::ref::half_to_float(kernels::ref::float_to_half(static_cast<float>(values[i]))));
  return out;
}

void upload_half(void* device, const std::vector<double>& values) {
  const std::vector<std::uint16_t> half = to_half(values);
  REQUIRE(cudaMemcpy(device, half.data(), half.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
}

std::vector<double> download_half(const void* device, std::size_t count) {
  std::vector<std::uint16_t> half(count);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(half.data(), device, count * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
  std::vector<double> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = static_cast<double>(kernels::ref::half_to_float(half[i]));
  return out;
}

// PSNR (dB) of got against want, the peak being the largest |want|; maximum difference at the output. Parity
// threshold of the block inputs X_k formed by the glue kernels (node_parity.h).
constexpr double kRifeGlueNmse = 2e-5;  // measured at most 2.1e-6 (RTX 4070 Ti)

double psnr_of(const std::vector<double>& got, const std::vector<double>& want, double& worst) {
  REQUIRE(got.size() == want.size());
  double square = 0.0;
  double peak = 0.0;
  worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = got[i] - want[i];
    square += d * d;
    worst = std::max(worst, std::abs(d));
    peak = std::max(peak, std::abs(want[i]));
  }
  const double mse = square / static_cast<double>(got.size());
  return mse == 0.0 ? 200.0 : 10.0 * std::log10(peak * peak / mse);
}

// The glue's state: RIFE's input (random images, instant, mesh), random encoding and block outputs.
kernels::ref::RifeFusedState random_state(const kernels::RifeFusedPlan& plan, int h, int w,
                                          std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::uniform_real_distribution<double> signed_unit(-1.0, 1.0);
  const std::size_t area = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
  kernels::ref::RifeFusedState state{.plan = plan, .height = h, .width = w};
  state.input.assign(11 * area, 0.0);
  for (std::size_t i = 0; i < 6 * area; ++i) state.input[i] = unit(rng);
  for (std::size_t i = 0; i < area; ++i) state.input[6 * area + i] = 0.5;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t i =
          static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
      state.input[7 * area + i] = kernels::rife_mesh(x, w);
      state.input[8 * area + i] = kernels::rife_mesh(y, h);
      state.input[9 * area + i] = kernels::rife_mesh_step(w);
      state.input[10 * area + i] = kernels::rife_mesh_step(h);
    }
  }
  state.input = rounded(state.input);
  state.encode.resize(8 * area);
  for (double& v : state.encode) v = signed_unit(rng);
  state.encode = rounded(state.encode);
  for (int k = 0; k < plan.blocks; ++k) {
    const kernels::FusedDims y = kernels::rife_fused_y(plan, k, h, w);
    std::vector<double> values(static_cast<std::size_t>(y.elements()));
    for (double& v : values) v = 0.6 * signed_unit(rng);  // flows of a few pixels once multiplied by d
    state.y.push_back(rounded(values));
  }
  return state;
}

// A tensor in planes stored per pixel at stride pitch (HWC8), the added channels set to 1 (the kernels must
// write them as zero or not read them); and the reverse, spill the largest |added channel|.
std::vector<double> to_pixels(const std::vector<double>& planes, int channels, int pitch) {
  const std::size_t area = planes.size() / static_cast<std::size_t>(channels);
  std::vector<double> pixels(area * static_cast<std::size_t>(pitch), 1.0);
  for (std::size_t c = 0; c < static_cast<std::size_t>(channels); ++c)
    for (std::size_t i = 0; i < area; ++i)
      pixels[i * static_cast<std::size_t>(pitch) + c] = planes[c * area + i];
  return pixels;
}

std::vector<double> to_planes(const std::vector<double>& pixels, int channels, int pitch, double& spill) {
  const std::size_t area = pixels.size() / static_cast<std::size_t>(pitch);
  std::vector<double> planes(area * static_cast<std::size_t>(channels));
  for (std::size_t i = 0; i < area; ++i)
    for (std::size_t c = 0; c < static_cast<std::size_t>(pitch); ++c) {
      const double v = pixels[i * static_cast<std::size_t>(pitch) + c];
      if (c < static_cast<std::size_t>(channels))
        planes[c * area + i] = v;
      else
        spill = std::max(spill, std::abs(v));
    }
  return planes;
}

// The two encodings (A then B, four planes each) grouped per pixel, four channels, as the engine's encoder
// writes them (encode_hwc4); B still follows A.
std::vector<double> encodings_per_pixel(const std::vector<double>& planes) {
  const auto middle = planes.begin() + static_cast<std::ptrdiff_t>(planes.size() / 2);
  std::vector<double> out = to_pixels(std::vector<double>(planes.begin(), middle), 4, 4);
  const std::vector<double> b = to_pixels(std::vector<double>(middle, planes.end()), 4, 4);
  out.insert(out.end(), b.begin(), b.end());
  return out;
}

// The kernels on the state, compared with the reference block by block (the Y are the same on both sides).
// hwc8: X and Y stored per pixel, like the blocks the engine builds; encode_hwc4: the encodings grouped per
// pixel, the layout the engine always passes (nets/rife/engine.cpp).
void compare_kernels(const kernels::RifeFusedPlan& plan, int h, int w, std::uint32_t seed, bool hwc8 = false,
                     bool encode_hwc4 = false) {
  const kernels::ref::RifeFusedState state = random_state(plan, h, w, seed);
  const kernels::RifeFusedLayout layout = kernels::rife_fused_layout(plan, h, w, hwc8);
  const auto pitch = [hwc8](int channels) { return hwc8 ? kernels::rife_fused_hwc8_pitch(channels) : 0; };
  // Stored elements of a tensor: channels rounded up for HWC8.
  const auto stored = [hwc8](kernels::FusedDims d) {
    if (hwc8) d.channels = kernels::rife_fused_hwc8_pitch(d.channels);
    return static_cast<std::size_t>(d.elements());
  };
  Device input(state.input.size() * 2);
  Device encode(state.encode.size() * 2);
  upload_half(input.get(), state.input);
  upload_half(encode.get(), encode_hwc4 ? encodings_per_pixel(state.encode) : state.encode);
  std::vector<std::unique_ptr<Device>> y;
  std::vector<std::unique_ptr<Device>> x;
  for (int k = 0; k < plan.blocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    const kernels::FusedDims yk = kernels::rife_fused_y(plan, k, h, w);
    y.push_back(std::make_unique<Device>(stored(yk) * 2));
    upload_half(y[i]->get(), hwc8 ? to_pixels(state.y[i], yk.channels, pitch(yk.channels)) : state.y[i]);
    x.push_back(std::make_unique<Device>(stored(kernels::rife_fused_x(plan, k, h, w)) * 2));
  }
  INFO("plan " << plan.reduce[0] << "…" << plan.blocks << " blocks, " << w << "x" << h
               << (hwc8 ? ", HWC8" : "") << (encode_hwc4 ? ", encodings per pixel" : ""));

  const kernels::FusedDims x0 = kernels::rife_fused_x(plan, 0, h, w);
  // B's encoding follows A's in the same buffer (the reference stores them that way); the engine, for its
  // part, alternates two slots.
  const void* encode_b = static_cast<const std::byte*>(encode.get()) +
                         std::size_t{4} * static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 2U;
  REQUIRE(cudaGetLastError() == cudaSuccess);
  REQUIRE(gpu::cuda::launch_fused_entry({.height = h,
                                         .width = w,
                                         .reduce = plan.reduce[0],
                                         .out_height = x0.height,
                                         .out_width = x0.width,
                                         .input = input.get(),
                                         .encode = encode.get(),
                                         .encode_b = encode_b,
                                         .x = x[0]->get(),
                                         .x_pitch = pitch(x0.channels),
                                         .encode_hwc4 = encode_hwc4},
                                        nullptr) == cudaSuccess);
  double worst = 0.0;
  const auto check_block = [&](int k) {
    const kernels::FusedDims dims = kernels::rife_fused_x(plan, k, h, w);
    std::vector<double> got = download_half(x[static_cast<std::size_t>(k)]->get(), stored(dims));
    double spill = 0.0;
    if (hwc8) got = to_planes(got, dims.channels, pitch(dims.channels), spill);
    CHECK(spill == 0.0);
    const std::vector<double> want = kernels::ref::rife_fused_block_input(state, k);
    const double score = psnr_of(got, want, worst);
    INFO("X" << k << ": PSNR " << score << " dB, maximal deviation " << worst);
    CHECK(score >= 55.0);
    check_node("rife.glued.X" + std::to_string(k), got, want, kRifeGlueNmse);
  };
  check_block(0);
  for (int b = 0; b + 1 < plan.blocks; ++b) {
    const auto i = static_cast<std::size_t>(b);
    const kernels::FusedDims next = kernels::rife_fused_x(plan, b + 1, h, w);
    FusedGlueParams glue{.height = h,
                         .width = w,
                         .reduce = plan.reduce[i + 1],
                         .out_height = next.height,
                         .out_width = next.width,
                         .flows = b + 1,
                         .input = input.get(),
                         .encode = encode.get(),
                         .encode_b = encode_b,
                         .x = x[i + 1]->get(),
                         .x_pitch = pitch(next.channels),
                         .encode_hwc4 = encode_hwc4};
    for (int k = 0; k <= b; ++k) {
      const auto j = static_cast<std::size_t>(k);
      const kernels::FusedDims yk = kernels::rife_fused_y(plan, k, h, w);
      glue.source[j] = {.y = y[j]->get(),
                        .height = yk.height,
                        .width = yk.width,
                        .scale = plan.reduce[j],
                        .pitch = pitch(yk.channels)};
    }
    REQUIRE(gpu::cuda::launch_fused_glue(glue, nullptr) == cudaSuccess);
    check_block(b + 1);
  }
  // The end, image then flow and mask.
  const kernels::ref::RifeFusedResult want = kernels::ref::rife_fused_finish(state);
  const auto last = static_cast<std::size_t>(plan.blocks - 1);
  const kernels::FusedDims y_last = kernels::rife_fused_y(plan, plan.blocks - 1, h, w);
  Device image(3 * static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 2);
  Device flow(4 * static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 2);
  Device mask(static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 2);
  FusedFinishParams finish{.height = h,
                           .width = w,
                           .input = input.get(),
                           .x_last = x[last]->get(),
                           .y_last = y[last]->get(),
                           .y_height = y_last.height,
                           .y_width = y_last.width,
                           .x_pitch = pitch(kernels::rife_fused_x(plan, plan.blocks - 1, h, w).channels),
                           .y_pitch = pitch(y_last.channels)};
  finish.image = image.get();
  REQUIRE(gpu::cuda::launch_fused_finish(finish, nullptr) == cudaSuccess);
  double score = psnr_of(download_half(image.get(), want.image.size()), want.image, worst);
  INFO("frame: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  // The Catmull-Rom warp (kernels::RifeWarp): only the image changes.
  const kernels::ref::RifeFusedResult cubic =
      kernels::ref::rife_fused_finish(state, kernels::RifeWarp::CatmullRom);
  finish.cubic = 1;
  REQUIRE(gpu::cuda::launch_fused_finish(finish, nullptr) == cudaSuccess);
  score = psnr_of(download_half(image.get(), cubic.image.size()), cubic.image, worst);
  INFO("frame, Catmull-Rom warp: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  finish.cubic = 0;
  finish.image = nullptr;
  finish.flow = flow.get();
  finish.mask = mask.get();
  REQUIRE(gpu::cuda::launch_fused_finish(finish, nullptr) == cudaSuccess);
  score = psnr_of(flow_in_planes(download_half(flow.get(), want.flow.size())), want.flow, worst);
  INFO("flow: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  score = psnr_of(download_half(mask.get(), want.mask.size()), want.mask, worst);
  INFO("mask: PSNR " << score << " dB, maximal deviation " << worst);
  CHECK(score >= 55.0);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  CHECK(layout.bytes > 0);
}

}  // namespace

TEST_CASE("Fused RIFE: the CUDA kernels follow the double-precision CPU reference",
          "[backend_cuda][cuda][rife_fused][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  // RIFE 4.25: five blocks reduced 8, 8, 4, 2, 1; 4.22 lite: four blocks reduced 8, 4, 2, 1.
  const kernels::RifeFusedPlan v425{.blocks = 5, .reduce = {8, 8, 4, 2, 1}};
  const kernels::RifeFusedPlan v422{.blocks = 4, .reduce = {8, 4, 2, 1}};
  SECTION("4.25, 96x160") {
    compare_kernels(v425, 96, 160, 1);
  }
  SECTION("4.22 lite, 96x160") {
    compare_kernels(v422, 96, 160, 2);
  }
  SECTION("4.25, non-square size and odd rows of blocks") {
    compare_kernels(v425, 144, 208, 3);
  }
  SECTION("4.22 lite, 64x128") {
    compare_kernels(v422, 64, 128, 4);
  }
  SECTION("4.25 and 4.22 lite, X and Y stored in HWC8") {
    compare_kernels(v425, 128, 192, 7, true);
    compare_kernels(v422, 96, 160, 8, true);
  }
  // The layouts the engine passes: X and Y per pixel, encodings grouped per pixel (fused_entry<true>,
  // glue::warped_hwc4).
  SECTION("4.25 and 4.22 lite, packed encodings as the engine stores them") {
    compare_kernels(v425, 96, 160, 9, true, true);
    compare_kernels(v422, 96, 160, 10, true, true);
    compare_kernels(v425, 144, 208, 11, true, true);
  }
}

}  // namespace kirari::test
