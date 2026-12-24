// CUDA backend loaded as the player loads it (by its path), on the RTX: ABI, tensors, NV12 ingestion and
// fused reductions against the CPU reference. Motion, RIFE, RTX HDR and the real SPAN are in
// backend_motion_test.cpp. Without an NVIDIA GPU, each test SKIPs.
#include "gpu/backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <memory>
#include <span>
#include <thread>
#include <type_traits>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/worse.h"
#include "backend_fixture.h"
#include "backend_frames.h"
#include "core/sha256.h"
#include "gpu/nvidia/io/deband_kernels.h"
#include "gpu/nvidia/io/slice_kernels.h"
#include "kernels/ref/color.h"
#include "kernels/ref/deband.h"
#include "kernels/ref/half.h"
#include "kernels/ref/warp.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/ring_pack.h"
#include "kernels/spec/tolerance.h"

namespace {

using namespace kirari;
using namespace kirari::test;

TEST_CASE("CUDA backend: ABI and named refusals", "[backend_cuda][cuda]") {
  Library library;
  REQUIRE(library.handle != nullptr);
  const int abi = library.symbol<std::remove_pointer_t<gpu::BackendAbiFn>>("kirari_backend_abi")();
  const std::uint64_t layout =
      library.symbol<std::remove_pointer_t<gpu::BackendLayoutFn>>("kirari_backend_layout")();
  CHECK(gpu::check_backend_abi(abi, layout));
  Refusal refusal{};
  const gpu::BackendInit init{.refusal = &refusal};
  CHECK(library.symbol<decltype(kirari_backend_create)>("kirari_backend_create")(gpu::kBackendAbi + 1,
                                                                                 &init) == nullptr);
  CHECK(refusal.code == RefusalCode::AbiMismatch);
  if (!has_cuda()) SKIP("no NVIDIA GPU: the rest needs CUDA");

  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  CHECK(loaded.backend->capabilities().name == "cuda");
  CHECK(loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, 0, 4}}).error().code ==
        RefusalCode::ShapeInvalid);
  CHECK(loaded.backend->alloc_tensor(gpu::TensorType::U8, {.dims = {1, 3, 4, 4}}).error().code ==
        RefusalCode::FormatUnsupported);
  auto ops = loaded.backend->kernels();
  REQUIRE(ops != nullptr);
  auto tensor = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, 8, 8}});
  REQUIRE(tensor);
  // Equal shape: copy (DistilDRBA, held side). Different shape: refusal.
  auto copy = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, 8, 8}});
  auto larger = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, 16, 16}});
  REQUIRE((copy && larger));
  CHECK(ops->resample((*tensor)->tensor(), kernels::Filter::Area, (*copy)->tensor()));
  CHECK(ops->resample((*tensor)->tensor(), kernels::Filter::Area, (*larger)->tensor()).error().code ==
        RefusalCode::FormatUnsupported);
  const RingSlotDesc odd{.width = 8, .height = 8};
  CHECK(ops->write_ring((*tensor)->tensor(), odd, {.wait_value = 2, .signal_value = 2}).error().code ==
        RefusalCode::SequenceOrder);
}

TEST_CASE("CUDA backend: NV12 BT.709 ingestion against the reference", "[backend_cuda][cuda][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  constexpr int w = 64;
  constexpr int h = 32;
  kernels::YuvImage image(kernels::Format::Nv12, w, h, 16, 128, 128);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x)
      image.y.data[image.y.index(x, y)] = static_cast<std::uint16_t>(16 + (x * 3 + y * 5) % 220);
  }
  for (int y = 0; y < h / 2; ++y) {
    for (int x = 0; x < w / 2; ++x) {
      image.u.data[image.u.index(x, y)] = static_cast<std::uint16_t>(64 + 3 * x);
      image.v.data[image.v.index(x, y)] = static_cast<std::uint16_t>(200 - 4 * y);
    }
  }
  const auto expected =
      kernels::ref::yuv_to_rgb(image, {.matrix = kernels::Matrix::Bt709}, kernels::Filter::Spline36);
  REQUIRE(expected);

  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  auto rgb = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  REQUIRE(rgb);
  DecodedFrame frame = frame_of(std::make_shared<CudaNv12>(image), w, h);
  frame.color =
      ColorInfo{.matrix = ColorMatrix::Bt709, .range = ColorRange::Limited, .siting = ChromaSiting::Left};
  REQUIRE(loaded.backend->kernels()->ingest(frame, {}, (*rgb)->tensor()));
  const auto got = download((*rgb)->tensor());
  // Chroma in Spline36, mirrored borders, like the reference: the whole image, borders included.
  double worst = 0.0;
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const float want = expected->planes[static_cast<std::size_t>(c)].at(x, y);
        const float have = got[static_cast<std::size_t>((c * h + y) * w + x)];
        worst = worse(worst, static_cast<double>(std::fabs(want - have)));
      }
    }
  }
  CHECK(worst < 2e-3);  // FP16 over [0, 1]: half a step at 1 is 2^-11 ≈ 4.9e-4
}

// D01-01: a refused allocation leaves its code pending on the thread; the next launcher, which returns
// cudaGetLastError(), must not take it as its own.
TEST_CASE("CUDA backend: a refused allocation does not fail the next launch", "[backend_cuda][cuda]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  constexpr int w = 64;
  constexpr int h = 32;
  const kernels::YuvImage image(kernels::Format::Nv12, w, h, 16, 128, 128);
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  auto rgb = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  REQUIRE(rgb);
  const auto huge = loaded.backend->alloc_tensor(gpu::TensorType::F32, {.dims = {1, 4, 32768, 32767}});
  if (huge) SKIP("the card holds 17 GB: nothing refused");
  CHECK(huge.error().code == RefusalCode::GpuMemoryExhausted);
  DecodedFrame frame = frame_of(std::make_shared<CudaNv12>(image), w, h);
  frame.color =
      ColorInfo{.matrix = ColorMatrix::Bt709, .range = ColorRange::Limited, .siting = ChromaSiting::Left};
  const auto ingested = loaded.backend->kernels()->ingest(frame, {}, (*rgb)->tensor());
  CHECK(ingested);
}

TEST_CASE("CUDA backend: ingestion with fused deband, buffers grown along the way",
          "[backend_cuda][cuda][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  gpu::KernelOps& ops = *loaded.backend->kernels();
  REQUIRE(ops.debands_on_ingest());
  // Two sizes, the second larger: the old buffer is retired without stopping the device.
  for (const int w : {64, 160}) {
    const int h = w / 2;
    kernels::YuvImage image(kernels::Format::Nv12, w, h, 16, 128, 128);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x)  // slow gradient in 8-bit steps
        image.y.data[image.y.index(x, y)] = static_cast<std::uint16_t>(100 + x / 8);
    }
    DecodedFrame frame = frame_of(std::make_shared<CudaNv12>(image), w, h);
    frame.color =
        ColorInfo{.matrix = ColorMatrix::Bt709, .range = ColorRange::Limited, .siting = ChromaSiting::Left};
    auto plain = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
    auto banded = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
    REQUIRE(plain);
    REQUIRE(banded);
    REQUIRE(ops.ingest(frame, {}, (*plain)->tensor()));
    REQUIRE(ops.ingest(frame, gpu::IngestSpec{.deband = true}, (*banded)->tensor()));
    const auto want = download((*plain)->tensor());
    const auto got = download((*banded)->tensor());
    // Debanding only moves a code within its threshold (3/1000) and does change the image.
    double worst = 0.0;
    double changed = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double delta = std::fabs(static_cast<double>(want[i]) - static_cast<double>(got[i]));
      worst = worse(worst, delta);
      changed = std::max(changed, delta);
    }
    CHECK(worst <= 3.0 / 1000.0 + 1e-3);
    CHECK(changed > 0.0);
    // Debanded in the ingestion itself, the result is that of the separate debanding kernel on the ingested
    // image, within 1e-3 (expected: to the bit).
    auto apart_out = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
    REQUIRE(apart_out);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    const auto pointer = [](const gpu::Tensor& t) {
      return reinterpret_cast<void*>(t.handle + t.offset);  // NOLINT(performance-no-int-to-ptr)
    };
    REQUIRE(gpu::cuda::launch_deband({.in = pointer((*plain)->tensor()),
                                      .out = pointer((*apart_out)->tensor()),
                                      .width = w,
                                      .height = h},
                                     nullptr) == cudaSuccess);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    const auto separate = download((*apart_out)->tensor());
    double apart = 0.0;
    for (std::size_t i = 0; i < separate.size(); ++i)
      apart = worse(apart, std::fabs(static_cast<double>(separate[i]) - static_cast<double>(got[i])));
    CHECK(apart <= 1e-3);
    // And that of kernels/ref/deband.h, under the bounds of the Vulkan shader (vk_backend/deband_test.cpp):
    // another offset where the card's sine and cosine round to the next pixel, on one point in a hundred.
    kernels::RgbImage source(w, h);
    const std::size_t plane = source.planes[0].data.size();
    for (std::size_t i = 0; i < want.size(); ++i) source.planes[i / plane].data[i % plane] = want[i];
    const auto reference = kernels::ref::deband(source);
    REQUIRE(reference);
    double from_reference = 0.0;
    std::size_t elsewhere = 0;
    for (std::size_t i = 0; i < separate.size(); ++i) {
      const double delta = std::fabs(static_cast<double>(separate[i]) -
                                     static_cast<double>(reference->planes[i / plane].data[i % plane]));
      from_reference = worse(from_reference, delta);
      if (delta > kernels::tolerance::kRgbF16) ++elsewhere;
    }
    CHECK(from_reference <= kernels::ref::kDebandSpread + kernels::tolerance::kRgbF16);
    CHECK(elsewhere * 100 <= separate.size());
  }
}

TEST_CASE("CUDA backend: the RGB10A2 ring write follows kernels/spec/ring_pack.h to the bit",
          "[backend_cuda][cuda][ring][parity]") {
  // store_ring, the ring's only write function, on a surface of 32 bits per pixel.
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  constexpr int w = 1031;  // all the 10-bit codes, and a few values outside [0, 1]
  constexpr int h = 3;
  const std::size_t plane = static_cast<std::size_t>(w) * h;
  std::vector<std::uint16_t> rgb(3 * plane);
  std::vector<float> values(3 * plane);
  for (std::size_t c = 0; c < 3; ++c) {
    for (std::size_t i = 0; i < plane; ++i) {
      const int x = static_cast<int>(i % w);
      const float v = x < 1024 ? static_cast<float>((x + 17 * static_cast<int>(c)) % 1024) / 1023.0F
                               : (x % 2 == 0 ? -0.25F : 1.5F);
      rgb[c * plane + i] = kernels::ref::float_to_half(v);
      values[c * plane + i] = kernels::ref::half_to_float(rgb[c * plane + i]);
    }
  }
  void* device = nullptr;
  REQUIRE(cudaMalloc(&device, rgb.size() * 2) == cudaSuccess);
  REQUIRE(cudaMemcpy(device, rgb.data(), rgb.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
  cudaArray_t array = nullptr;
  const cudaChannelFormatDesc format = cudaCreateChannelDesc<unsigned int>();
  REQUIRE(cudaMallocArray(&array, &format, w, h, cudaArraySurfaceLoadStore) == cudaSuccess);
  cudaResourceDesc resource{};
  resource.resType = cudaResourceTypeArray;
  resource.res.array.array = array;
  cudaSurfaceObject_t surface = 0;
  REQUIRE(cudaCreateSurfaceObject(&surface, &resource) == cudaSuccess);
  for (const bool dither : {false, true}) {
    CAPTURE(dither);
    const gpu::cuda::WriteParams params{
        .rgb = device,
        .width = w,
        .height = h,
        .surface = {.object = surface, .packing = gpu::cuda::RingPacking::Rgb10a2, .dither = dither}};
    REQUIRE(gpu::cuda::launch_write_rgba16(params, nullptr) == cudaSuccess);
    std::vector<std::uint32_t> got(plane);
    REQUIRE(cudaMemcpy2DFromArray(got.data(), w * 4, array, 0, 0, w * 4, h, cudaMemcpyDeviceToHost) ==
            cudaSuccess);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < plane; ++i) {
      const auto x = static_cast<std::uint32_t>(i % w), y = static_cast<std::uint32_t>(i / w);
      const auto code = [&](float v) {
        return dither ? kernels::unorm10_dithered(v, kernels::ring_tpdf(x, y)) : kernels::unorm10(v);
      };
      const std::uint32_t want =
          kernels::pack_rgb10a2(code(values[i]), code(values[plane + i]), code(values[2 * plane + i]));
      if (got[i] != want) ++differ;
    }
    CHECK(differ == 0);
  }
  cudaDestroySurfaceObject(surface);
  cudaFreeArray(array);
  cudaFree(device);
}

TEST_CASE("CUDA backend: the copy to the ring outside the computed tiles leaves them intact",
          "[backend_cuda][cuda][ring][parity]") {
  // SPAN by tiles to a slot: the tail writes its tiles, launch_write_rgba16_untiled the rest, with
  // write_rgba16's code.
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  constexpr int w = 96, h = 40, tile_w = 32, tile_h = 16, cols = 3, rows = 3;  // the last row overflows
  const std::size_t plane = static_cast<std::size_t>(w) * h;
  std::vector<std::uint16_t> rgb(3 * plane);
  for (std::size_t i = 0; i < rgb.size(); ++i)
    rgb[i] = kernels::ref::float_to_half(static_cast<float>(i % 997) / 996.0F);
  void* device = nullptr;
  REQUIRE(cudaMalloc(&device, rgb.size() * 2) == cudaSuccess);
  REQUIRE(cudaMemcpy(device, rgb.data(), rgb.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
  // Tiles 1 and 5 (column, row: (1, 0) and (2, 1)) are "computed".
  const std::uint32_t mask = (1U << 1U) | (1U << 5U);
  std::uint32_t* core = nullptr;
  REQUIRE(cudaMalloc(&core, sizeof(mask)) == cudaSuccess);
  REQUIRE(cudaMemcpy(core, &mask, sizeof(mask), cudaMemcpyHostToDevice) == cudaSuccess);
  cudaArray_t array = nullptr;
  const cudaChannelFormatDesc format = cudaCreateChannelDesc<ushort4>();
  REQUIRE(cudaMallocArray(&array, &format, w, h, cudaArraySurfaceLoadStore) == cudaSuccess);
  const std::vector<std::uint64_t> sentinel(plane, 0x0123012301230123ULL);
  REQUIRE(cudaMemcpy2DToArray(array, 0, 0, sentinel.data(), w * 8, w * 8, h, cudaMemcpyHostToDevice) ==
          cudaSuccess);
  cudaResourceDesc resource{};
  resource.resType = cudaResourceTypeArray;
  resource.res.array.array = array;
  cudaSurfaceObject_t surface = 0;
  REQUIRE(cudaCreateSurfaceObject(&surface, &resource) == cudaSuccess);
  const gpu::cuda::WriteParams params{.rgb = device, .width = w, .height = h, .surface = {.object = surface}};
  REQUIRE(gpu::cuda::launch_write_rgba16_untiled(params, core, tile_w, tile_h, cols, rows, nullptr) ==
          cudaSuccess);
  std::vector<std::uint64_t> got(plane);
  REQUIRE(cudaMemcpy2DFromArray(got.data(), w * 8, array, 0, 0, w * 8, h, cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  // The reference: write_rgba16's whole copy.
  REQUIRE(gpu::cuda::launch_write_rgba16(params, nullptr) == cudaSuccess);
  std::vector<std::uint64_t> whole(plane);
  REQUIRE(cudaMemcpy2DFromArray(whole.data(), w * 8, array, 0, 0, w * 8, h, cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < plane; ++i) {
    const int x = static_cast<int>(i % w), y = static_cast<int>(i / w);
    const int t = (y / tile_h) * cols + x / tile_w;
    const bool computed = ((mask >> static_cast<unsigned>(t)) & 1U) != 0U;
    wrong += got[i] != (computed ? sentinel[i] : whole[i]);
  }
  CHECK(wrong == 0);
  cudaDestroySurfaceObject(surface);
  cudaFreeArray(array);
  cudaFree(core);
  cudaFree(device);
}

TEST_CASE("CUDA backend: ingestion of software-decoded frames, like those of NVDEC",
          "[backend_cuda][cuda][host][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  // 10-bit H.264 (Hi10P) comes out as 10-bit planar YUV 4:2:0; the other software formats.
  const kernels::Format format = GENERATE(kernels::Format::Yuv420p10, kernels::Format::Yuv420p,
                                          kernels::Format::Nv12, kernels::Format::P010);
  constexpr int w = 70;
  constexpr int h = 38;
  const auto unit = static_cast<std::uint16_t>(kernels::level_unit(format));
  kernels::YuvImage image(format, w, h, static_cast<std::uint16_t>(16 * unit),
                          static_cast<std::uint16_t>(128 * unit), static_cast<std::uint16_t>(128 * unit));
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x)
      image.y.data[image.y.index(x, y)] = static_cast<std::uint16_t>((16 + (x * 3 + y * 5) % 220) * unit);
  }
  for (int y = 0; y < h / 2; ++y) {
    for (int x = 0; x < w / 2; ++x) {
      image.u.data[image.u.index(x, y)] = static_cast<std::uint16_t>((64 + 3 * x) * unit);
      image.v.data[image.v.index(x, y)] = static_cast<std::uint16_t>((200 - 4 * y) * unit);
    }
  }
  const auto expected =
      kernels::ref::yuv_to_rgb(image, {.matrix = kernels::Matrix::Bt709}, kernels::Filter::Spline36);
  REQUIRE(expected);

  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  auto rgb = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  REQUIRE(rgb);
  const PixelFormat pixel = format == kernels::Format::Yuv420p10 ? PixelFormat::Yuv420p10
                            : format == kernels::Format::Yuv420p ? PixelFormat::Yuv420p
                            : format == kernels::Format::P010    ? PixelFormat::P010
                                                                 : PixelFormat::Nv12;
  DecodedFrame frame = frame_of(std::make_shared<HostYuv>(image), w, h);
  frame.format = pixel;
  frame.color =
      ColorInfo{.matrix = ColorMatrix::Bt709, .range = ColorRange::Limited, .siting = ChromaSiting::Left};
  // More frames than uploads in flight: the pinned buffers rotate, each upload read back correctly.
  for (int i = 0; i < 5; ++i) REQUIRE(loaded.backend->kernels()->ingest(frame, {}, (*rgb)->tensor()));
  const auto got = download((*rgb)->tensor());
  double worst = 0.0;
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const float want = expected->planes[static_cast<std::size_t>(c)].at(x, y);
        const float have = got[static_cast<std::size_t>((c * h + y) * w + x)];
        worst = worse(worst, static_cast<double>(std::fabs(want - have)));
      }
    }
  }
  CHECK(worst < 2e-3);
  // A format the ingestion does not read is refused and named.
  frame.format = PixelFormat::Rgba16Unorm;
  CHECK(loaded.backend->kernels()->ingest(frame, {}, (*rgb)->tensor()).error().code ==
        RefusalCode::FormatUnsupported);
}

TEST_CASE("CUDA backend: Area reduction fused into ingestion, ratio 1.5 (1080p to 720p)",
          "[backend_cuda][cuda][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  constexpr int w = 96;
  constexpr int h = 54;
  constexpr int ow = 64;
  constexpr int oh = 36;
  kernels::YuvImage image(kernels::Format::Nv12, w, h, 16, 128, 128);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x)
      image.y.data[image.y.index(x, y)] = static_cast<std::uint16_t>(16 + (x * 7 + y * 13) % 220);
  }
  for (int y = 0; y < h / 2; ++y) {
    for (int x = 0; x < w / 2; ++x) {
      image.u.data[image.u.index(x, y)] = static_cast<std::uint16_t>(64 + 2 * x);
      image.v.data[image.v.index(x, y)] = static_cast<std::uint16_t>(200 - 3 * y);
    }
  }
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  DecodedFrame frame = frame_of(std::make_shared<CudaNv12>(image), w, h);
  frame.color =
      ColorInfo{.matrix = ColorMatrix::Bt709, .range = ColorRange::Limited, .siting = ChromaSiting::Left};
  auto full = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto small = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, oh, ow}});
  REQUIRE(full);
  REQUIRE(small);
  REQUIRE(loaded.backend->kernels()->ingest(frame, {}, (*full)->tensor()));
  REQUIRE(loaded.backend->kernels()->ingest(frame, {}, (*small)->tensor()));
  const auto base = download((*full)->tensor());
  const auto got = download((*small)->tensor());
  // Reference: Area on the converted full image, boxes of 1.5 × 1.5 pixels.
  double worst = 0.0;
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < oh; ++y) {
      for (int x = 0; x < ow; ++x) {
        const double x0 = x * 1.5;
        const double y0 = y * 1.5;
        double sum = 0.0;
        for (int j = static_cast<int>(y0); j < static_cast<int>(std::ceil(y0 + 1.5)); ++j) {
          const double wy = std::min(y0 + 1.5, j + 1.0) - std::max(y0, static_cast<double>(j));
          for (int i = static_cast<int>(x0); i < static_cast<int>(std::ceil(x0 + 1.5)); ++i) {
            const double wx = std::min(x0 + 1.5, i + 1.0) - std::max(x0, static_cast<double>(i));
            sum += wx * wy * base[static_cast<std::size_t>((c * h + j) * w + i)];
          }
        }
        const double want = sum / 2.25;
        const double have = got[static_cast<std::size_t>((c * oh + y) * ow + x)];
        worst = worse(worst, std::fabs(want - have));
      }
    }
  }
  CHECK(worst < 2e-3);  // two FP16 roundings (the full image read back, then the output)

  // Enlarging is not an Area reduction: refused by name.
  auto bigger = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h * 2, w * 2}});
  REQUIRE(bigger);
  auto refused = loaded.backend->kernels()->ingest(frame, {}, (*bigger)->tensor());
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::ShapeInvalid);
}

// Kernel of the filtered reduction (slice_kernels.cu): triangle, or Mitchell-Netravali cubic B, C.
double reduce_weight(const gpu::Reduction& r, double d) {
  d = std::fabs(d);
  if (r.kind == gpu::ReduceKind::Triangle) return std::max(0.0, 1.0 - d);
  if (r.kind == gpu::ReduceKind::Spline36) {
    if (d < 1.0) return ((13.0 / 11.0 * d - 453.0 / 209.0) * d - 3.0 / 209.0) * d + 1.0;
    if (d < 2.0) return ((-6.0 / 11.0 * (d - 1) + 270.0 / 209.0) * (d - 1) - 156.0 / 209.0) * (d - 1);
    if (d < 3.0) return ((1.0 / 11.0 * (d - 2) - 45.0 / 209.0) * (d - 2) + 26.0 / 209.0) * (d - 2);
    return 0.0;
  }
  const double b = r.b;
  const double c = r.c;
  if (d < 1.0) return ((12 - 9 * b - 6 * c) * d * d * d + (-18 + 12 * b + 6 * c) * d * d + (6 - 2 * b)) / 6.0;
  if (d < 2.0)
    return ((-b - 6 * c) * d * d * d + (6 * b + 30 * c) * d * d + (-12 * b - 48 * c) * d + (8 * b + 24 * c)) /
           6.0;
  return 0.0;
}

TEST_CASE("CUDA backend: fused triangle and cubic reductions, against the reference",
          "[backend_cuda][cuda][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  constexpr int w = 96;
  constexpr int h = 54;
  constexpr int ow = 64;
  constexpr int oh = 36;
  constexpr double scale = 1.5;
  kernels::YuvImage image(kernels::Format::Nv12, w, h, 16, 128, 128);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x)
      image.y.data[image.y.index(x, y)] = static_cast<std::uint16_t>(16 + (x * 7 + y * 13) % 220);
  }
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  DecodedFrame frame = frame_of(std::make_shared<CudaNv12>(image), w, h);
  frame.color =
      ColorInfo{.matrix = ColorMatrix::Bt709, .range = ColorRange::Limited, .siting = ChromaSiting::Left};
  auto full = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, h, w}});
  auto small = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, oh, ow}});
  REQUIRE(full);
  REQUIRE(small);
  REQUIRE(loaded.backend->kernels()->ingest(frame, {}, (*full)->tensor()));
  const auto base = download((*full)->tensor());
  const std::array<gpu::Reduction, 5> filters{{
      {.kind = gpu::ReduceKind::Triangle},
      {.kind = gpu::ReduceKind::Spline36},
      {.kind = gpu::ReduceKind::Cubic, .b = 0.0F, .c = 0.0F},                // Hermite (tiled pass)
      {.kind = gpu::ReduceKind::Cubic, .b = 0.0F, .c = 0.5F},                // Catmull-Rom
      {.kind = gpu::ReduceKind::Cubic, .b = 1.0F / 3.0F, .c = 1.0F / 3.0F},  // Mitchell
  }};
  for (const gpu::Reduction& filter : filters) {
    CAPTURE(static_cast<int>(filter.kind), filter.b, filter.c);
    REQUIRE(loaded.backend->kernels()->ingest(frame, gpu::IngestSpec{.reduce = filter}, (*small)->tensor()));
    const auto got = download((*small)->tensor());
    const double radius = filter.kind == gpu::ReduceKind::Triangle   ? 1.0
                          : filter.kind == gpu::ReduceKind::Spline36 ? 3.0
                                                                     : 2.0;
    double worst = 0.0;
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < oh; ++y) {
        for (int x = 0; x < ow; ++x) {
          const double cx = (x + 0.5) * scale - 0.5;
          const double cy = (y + 0.5) * scale - 0.5;
          double sum = 0.0;
          double total = 0.0;
          for (int j = static_cast<int>(std::ceil(cy - radius * scale));
               j <= static_cast<int>(std::floor(cy + radius * scale)); ++j) {
            const double wy = reduce_weight(filter, (j - cy) / scale);
            for (int i = static_cast<int>(std::ceil(cx - radius * scale));
                 i <= static_cast<int>(std::floor(cx + radius * scale)); ++i) {
              const double wx = reduce_weight(filter, (i - cx) / scale);
              const int ci = std::clamp(i, 0, w - 1);
              const int cj = std::clamp(j, 0, h - 1);
              sum += wx * wy * base[static_cast<std::size_t>((c * h + cj) * w + ci)];
              total += wx * wy;
            }
          }
          const double have = got[static_cast<std::size_t>((c * oh + y) * ow + x)];
          worst = worse(worst, std::fabs(sum / total - have));
        }
      }
    }
    CHECK(worst < 3e-3);  // FP16 roundings of the full image read back and of the output
  }
}

// Measurement, outside the suite ("[.bench]"): cost of each filter of the 1080p → 720p reduction fused into
// the ingestion, mean over 300 frames after 30 of warm-up.
TEST_CASE("CUDA backend: cost of the 1080p to 720p reductions", "[.bench][backend_cuda][cuda]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  constexpr int w = 1920;
  constexpr int h = 1080;
  kernels::YuvImage image(kernels::Format::Nv12, w, h, 16, 128, 128);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x)
      image.y.data[image.y.index(x, y)] = static_cast<std::uint16_t>(16 + (x * 7 + y * 13) % 220);
  }
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  DecodedFrame frame = frame_of(std::make_shared<CudaNv12>(image), w, h);
  frame.color =
      ColorInfo{.matrix = ColorMatrix::Bt709, .range = ColorRange::Limited, .siting = ChromaSiting::Left};
  auto small = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, 720, 1280}});
  REQUIRE(small);
  struct Named {
    const char* name;
    gpu::Reduction reduce;
  };
  const std::array<Named, 7> filters{{
      {"Area", {}},
      {"Bilinear (triangle)", {.kind = gpu::ReduceKind::Triangle}},
      {"Spline36", {.kind = gpu::ReduceKind::Spline36}},
      {"Bicubic (B=1, C=0)", {.kind = gpu::ReduceKind::Cubic, .b = 1.0F, .c = 0.0F}},
      {"Mitchell", {.kind = gpu::ReduceKind::Cubic, .b = 1.0F / 3.0F, .c = 1.0F / 3.0F}},
      {"Catmull-Rom", {.kind = gpu::ReduceKind::Cubic, .b = 0.0F, .c = 0.5F}},
      {"Hermite", {.kind = gpu::ReduceKind::Cubic, .b = 0.0F, .c = 0.0F}},
  }};
  for (const Named& filter : filters) {
    const gpu::IngestSpec spec{.reduce = filter.reduce};
    for (int i = 0; i < 30; ++i) REQUIRE(loaded.backend->kernels()->ingest(frame, spec, (*small)->tensor()));
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    constexpr int kRuns = 300;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kRuns; ++i)
      REQUIRE(loaded.backend->kernels()->ingest(frame, spec, (*small)->tensor()));
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    const double us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / kRuns;
    WARN(filter.name << ": " << us << " µs per frame");
  }
}

}  // namespace

namespace {
void hold_stream(void* opaque) {
  std::this_thread::sleep_for(std::chrono::milliseconds(*static_cast<int*>(opaque)));
}
}  // namespace

TEST_CASE("CUDA backend: destroying a tensor during 50 ms of work in flight returns in less than 2 ms",
          "[backend_cuda][cuda]") {
  // The free goes behind the backend's lanes (events, cudaFreeAsync) instead of a cudaFree that waits for the
  // whole device, here a third-party queue held for 50 ms.
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  auto tensor = loaded.backend->alloc_tensor(gpu::TensorType::F16, {.dims = {1, 3, 256, 256}});
  REQUIRE(tensor);
  cudaStream_t other = nullptr;
  REQUIRE(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking) == cudaSuccess);
  int hold_ms = 50;
  REQUIRE(cudaLaunchHostFunc(other, hold_stream, &hold_ms) == cudaSuccess);
  const auto start = std::chrono::steady_clock::now();
  tensor->reset();
  const auto took = std::chrono::steady_clock::now() - start;
  CHECK(took < std::chrono::milliseconds(2));
  CHECK(cudaStreamSynchronize(other) == cudaSuccess);
  cudaStreamDestroy(other);
}
