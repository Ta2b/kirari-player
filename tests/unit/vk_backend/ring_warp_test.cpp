// The warp written directly into the ring slot under Vulkan (KernelOps::warp_blend_ring and
// warp_blend_poses_ring, BackendCaps::ring_targets): the RGBA16 codes that write_ring would write from
// warp_blend's tensor, to the bit, without the tensor or its readback; the slot waited for then signalled as
// by write_ring.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../vk_compute/storage_image.h"
#include "backend_rig.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/compute/sync.h"
#include "kernels/ref/warp.h"
#include "net_rig.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
namespace k = kirari::kernels;

namespace {

constexpr int kWidth = 24;
constexpr int kHeight = 16;

std::vector<TensorType> types_of(const vk::VulkanBackend& backend) {
  std::vector<TensorType> types{TensorType::F32};
  if (backend.profile().target.f16_storage) types.push_back(TensorType::F16);
  return types;
}

struct Moved {
  std::unique_ptr<TensorBuffer> flow;
  std::unique_ptr<TensorBuffer> mask;
  k::Window area{4, 2, kWidth, kHeight};
  Motion gpu(k::RifeWarp warp) const {
    return {.flow = flow->tensor(), .mask = mask->tensor(), .area = area, .warp = warp};
  }
};

Moved moved(vk::VulkanBackend& backend, TensorType type, std::uint32_t seed, float scale) {
  Moved m;
  std::array<k::PlaneF, 4> flow;
  for (std::size_t c = 0; c < 4; ++c)
    flow[c] =
        stored(synthetic_rgb(32, 20, seed + static_cast<std::uint32_t>(c), -scale, scale), type).planes[0];
  const k::PlaneF mask = stored(synthetic_rgb(32, 20, seed + 4), type).planes[0];
  m.flow = rgb_tensor(backend, 32, 20, type, 4);
  m.mask = rgb_tensor(backend, 32, 20, type, 1);
  write_tensor(backend, m.flow->tensor(), planes_bytes(flow, type));
  write_tensor(backend, m.mask->tensor(), planes_bytes(std::span(&mask, 1), type));
  return m;
}

// A ring slot and its semaphore on the backend's device, with the next value of the protocol.
struct Slot {
  vk::StorageImage image;
  vk::TimelineSemaphore semaphore;
  RingSlotDesc desc;
  std::uint64_t value = 0;  // last value signalled

  RingWrite next() {
    const RingWrite sync{.wait_value = value, .signal_value = value + 1};
    value += 2;  // render returns the slot at the next even value
    return sync;
  }
  std::vector<std::uint16_t> read(vk::VulkanBackend& backend, const RingWrite& sync) {
    require_ok(backend.context().wait_on_host(semaphore.at(sync.signal_value)));
    auto codes = require_value(vk::read_rgba16(backend.context(), backend.memory(), image));
    require_ok(semaphore.signal(value));
    return codes;
  }
};

}  // namespace

TEST_CASE("KernelOps: the warp writes the ring slot to the code of write_ring",
          "[vk_backend][kernels][ring]") {
  TempDir dir("ring-warp");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  CHECK(backend->capabilities().ring_targets);
  auto image = vk::StorageImage::create(backend->context(), backend->memory(), kWidth, kHeight);
  if (!image && image.error().code == RefusalCode::FeatureUnavailable) SKIP(describe(image.error()));
  REQUIRE(image);
  auto semaphore = require_value(vk::TimelineSemaphore::create(backend->context(), 0));
  const auto bits = [](auto handle) { return vk::detail::to_bits(handle); };
  Slot slot{.image = std::move(*image),
            .semaphore = std::move(semaphore),
            .desc = {.index = 0, .generation = 1, .width = kWidth, .height = kHeight}};
  slot.desc.image = bits(slot.image.image());
  slot.desc.semaphore = bits(slot.semaphore.handle());
  for (const TensorType type : types_of(*backend)) {
    CAPTURE(static_cast<int>(type));
    const k::RgbImage a = stored(synthetic_rgb(kWidth, kHeight, 61, -0.1F, 1.1F), type);
    const k::RgbImage b = stored(synthetic_rgb(kWidth, kHeight, 62, -0.1F, 1.1F), type);
    auto ta = rgb_tensor(*backend, kWidth, kHeight, type);
    auto tb = rgb_tensor(*backend, kWidth, kHeight, type);
    auto out = rgb_tensor(*backend, kWidth, kHeight, type);
    write_tensor(*backend, ta->tensor(), rgb_bytes(a, type));
    write_tensor(*backend, tb->tensor(), rgb_bytes(b, type));
    const Moved now = moved(*backend, type, 63, 3.0F);
    const Moved before = moved(*backend, type, 68, 1.0F);
    for (const k::RifeWarp warp : {k::RifeWarp::Bilinear, k::RifeWarp::CatmullRom}) {
      const Motion m = now.gpu(warp);
      const Motion previous = before.gpu(warp);
      for (const int poses : {0, 1, 2}) {  // without poses, poses kept, previous pair held
        for (const float t : {0.25F, 0.5F, 0.75F}) {
          CAPTURE(static_cast<int>(warp), poses, t);
          const Motion* prev = poses == 1 ? &previous : nullptr;
          // The reference: warp_blend's tensor, then write_ring.
          if (poses == 0) {
            require_ok(ops.warp_blend(ta->tensor(), tb->tensor(), m, t, out->tensor()));
          } else {
            require_ok(ops.warp_blend_poses(ta->tensor(), tb->tensor(), m, prev, t, out->tensor()));
          }
          const RingWrite first = slot.next();
          require_ok(ops.write_ring(out->tensor(), slot.desc, first));
          const std::vector<std::uint16_t> want = slot.read(*backend, first);
          // The same warp, directly into the slot.
          const RingWrite second = slot.next();
          const RingTarget target{.slot = &slot.desc, .sync = second};
          if (poses == 0) {
            require_ok(ops.warp_blend_ring(ta->tensor(), tb->tensor(), m, t, target));
          } else {
            require_ok(ops.warp_blend_poses_ring(ta->tensor(), tb->tensor(), m, prev, t, target));
          }
          CHECK(slot.read(*backend, second) == want);
        }
      }
    }
  }
}

TEST_CASE("KernelOps: named refusals of the warp into the slot", "[vk_backend][kernels][ring]") {
  TempDir dir("ring-warp-refusal");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  auto image = vk::StorageImage::create(backend->context(), backend->memory(), kWidth, kHeight);
  if (!image && image.error().code == RefusalCode::FeatureUnavailable) SKIP(describe(image.error()));
  REQUIRE(image);
  auto semaphore = require_value(vk::TimelineSemaphore::create(backend->context(), 0));
  const auto bits = [](auto handle) { return vk::detail::to_bits(handle); };
  RingSlotDesc slot{.index = 0,
                    .generation = 1,
                    .width = kWidth,
                    .height = kHeight,
                    .image = bits(image->image()),
                    .semaphore = bits(semaphore.handle())};
  auto ta = rgb_tensor(*backend, kWidth, kHeight, TensorType::F32);
  auto tb = rgb_tensor(*backend, kWidth, kHeight, TensorType::F32);
  const Moved now = moved(*backend, TensorType::F32, 71, 2.0F);
  const Motion m = now.gpu(k::RifeWarp::Bilinear);
  const auto ring = [&](const RingSlotDesc* desc, RingWrite sync) {
    return ops.warp_blend_ring(ta->tensor(), tb->tensor(), m, 0.5F, {.slot = desc, .sync = sync});
  };
  require_refusal(ring(nullptr, {.wait_value = 0, .signal_value = 1}), RefusalCode::InputMismatch);
  require_refusal(ring(&slot, {.wait_value = 2, .signal_value = 2}), RefusalCode::FieldOutOfRange);
  require_refusal(ops.warp_blend_ring(ta->tensor(), tb->tensor(), m, 1.0F,
                                      {.slot = &slot, .sync = {.wait_value = 0, .signal_value = 1}}),
                  RefusalCode::FieldOutOfRange);
  RingSlotDesc wide = slot;
  wide.width = kWidth + 2;
  require_refusal(ring(&wide, {.wait_value = 0, .signal_value = 1}), RefusalCode::ShapeInvalid);
  RingSlotDesc ten_bits = slot;
  ten_bits.format = RingFormat::Rgb10a2Unorm;
  require_refusal(ring(&ten_bits, {.wait_value = 0, .signal_value = 1}), RefusalCode::FormatUnsupported);
  // A previous motion of another window is refused, as by warp_blend_poses.
  Motion shifted = m;
  shifted.area.x = 0;
  require_refusal(ops.warp_blend_poses_ring(ta->tensor(), tb->tensor(), m, &shifted, 0.25F,
                                            {.slot = &slot, .sync = {.wait_value = 0, .signal_value = 1}}),
                  RefusalCode::ShapeInvalid);
}

// The warp to 4K of a created image, from a motion of 1080p, as playback does with an upscaler: into the
// slot, on the card's own timestamps.
//   kirari_vk_backend_tests "[.ring_warp_bench]"
TEST_CASE("KernelOps: time of the warp into a 4K slot", "[.ring_warp_bench]") {
  constexpr int kWide = 3840, kHigh = 2160, kFlowWide = 1920, kFlowHigh = 1088, kPasses = 60;
  TempDir dir("ring-warp-bench");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  auto image = require_value(vk::StorageImage::create(backend->context(), backend->memory(), kWide, kHigh));
  auto semaphore = require_value(vk::TimelineSemaphore::create(backend->context(), 0));
  const auto bits = [](auto handle) { return vk::detail::to_bits(handle); };
  Slot slot{.image = std::move(image),
            .semaphore = std::move(semaphore),
            .desc = {.index = 0, .generation = 1, .width = kWide, .height = kHigh}};
  slot.desc.image = bits(slot.image.image());
  slot.desc.semaphore = bits(slot.semaphore.handle());
  const auto filled = [&](int w, int h, int planes, auto value) {
    std::vector<k::PlaneF> v;
    for (int c = 0; c < planes; ++c) {
      v.emplace_back(w, h, 0.0F);
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) v.back().at(x, y) = value(c, x, y);
    }
    auto tensor = rgb_tensor(*backend, w, h, TensorType::F16, planes);
    write_tensor(*backend, tensor->tensor(), planes_bytes(v, TensorType::F16));
    return tensor;
  };
  const auto picture = [](int c, int x, int y) {
    return static_cast<float>(((x + (40 * c)) ^ y) & 255) / 255.0F;
  };
  const auto a = filled(kWide, kHigh, 3, picture), b = filled(kWide, kHigh, 3, picture);
  // Up to twelve pixels, slowly varying, the other way towards b.
  const auto flow = filled(kFlowWide, kFlowHigh, 4, [](int c, int x, int y) {
    const float v =
        12.0F * std::sin((static_cast<float>(x) * 0.004F) + (static_cast<float>(y * (c % 2)) * 0.007F));
    return c < 2 ? -v : v;
  });
  const auto mask =
      filled(kFlowWide, kFlowHigh, 1, [](int, int x, int) { return static_cast<float>(x % 7) / 7.0F; });
  for (const k::RifeWarp warp : {k::RifeWarp::CatmullRom, k::RifeWarp::Bilinear}) {
    for (const bool at_instant : {true, false}) {
      const Motion m{.flow = flow->tensor(),
                     .mask = mask->tensor(),
                     .area = {0, 4, kFlowWide, kFlowHigh - 8},
                     .warp = warp,
                     .at_instant = at_instant};
      const auto passes = [&](int n) {
        RingWrite sync;
        for (int i = 0; i < n; ++i) {
          sync = slot.next();
          require_ok(
              ops.warp_blend_ring(a->tensor(), b->tensor(), m, 0.25F, {.slot = &slot.desc, .sync = sync}));
          require_ok(backend->context().wait_on_host(slot.semaphore.at(sync.signal_value)));
          require_ok(slot.semaphore.signal(slot.value));
        }
      };
      passes(20);
      const auto start = std::chrono::steady_clock::now();
      passes(kPasses);
      const double each =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
          kPasses;
      std::cout << std::format("== warp to 4K, {}, {}: {:.3f} ms\n",
                               warp == k::RifeWarp::CatmullRom ? "Catmull-Rom" : "bilinear",
                               at_instant ? "motion of the instant" : "from the middle", each);
      for (const GpuStageSummary& step : ops.gpu_profile())
        std::cout << std::format("   {}: {:.3f} ms\n", step.name, step.median_ms);
    }
  }
}
