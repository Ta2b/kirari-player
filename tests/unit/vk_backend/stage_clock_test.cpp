// The GPU profile of playback under Vulkan (sched/stage_clock.h, KernelOps::gpu_profile): each stage of the
// chain and each engine measured under the CUDA backend's names, without changing anything in what the queue
// signals or in the image.
#include "gpu/vulkan/backend/sched/stage_clock.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../vk_compute/storage_image.h"
#include "backend_rig.h"
#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/compute/sync.h"
#include "kernels/ref/color.h"
#include "kernels/ref/resample.h"
#include "kernels/spec/tolerance.h"
#include "net_rig.h"
#include "test_models.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
namespace k = kirari::kernels;

namespace {

const GpuStageSummary* find_stage(const std::vector<GpuStageSummary>& stages, std::string_view name) {
  const auto found = std::ranges::find(stages, name, &GpuStageSummary::name);
  return found == stages.end() ? nullptr : &*found;
}

// The signals of a single Vulkan batch are not ordered. A join on the same queue creates a distinct batch,
// whose signal comes after the signals of the timestamps, without waiting for the whole device.
void settle_stamps(vk::VulkanBackend& backend) {
  auto& context = backend.context();
  auto done = require_value(vk::TimelineSemaphore::create(context, 0));
  const std::array signals{done.at(1)};
  require_ok(context.enqueue_join({}, signals, backend.queue().current_file()));
  require_ok(context.wait_on_host(signals.front()));
}

void check_measured(const GpuStageSummary& s, std::size_t count) {
  INFO(s.name);
  CHECK(s.count == count);
  CHECK(std::isfinite(s.total_ms));
  CHECK(s.total_ms >= 0.0);
  CHECK(s.median_ms >= 0.0);
  CHECK(s.p95_ms >= s.median_ms);
}

}  // namespace

TEST_CASE("GPU profile: the chain's kernels, with the CUDA backend's names", "[vk_backend][stage_clock]") {
  TempDir dir("profile");
  auto backend = make_backend(dir.path());
  auto& ops = static_cast<vk::VulkanKernelOps&>(*backend->kernels());
  if (ops.clock() == nullptr) SKIP("no timestamps on the compute queue: empty profile");
  CHECK(ops.gpu_profile().empty());  // nothing measured before the first stage

  const k::RgbImage image = synthetic_rgb(40, 24, 5);
  auto in = rgb_tensor(*backend, 40, 24, TensorType::F32);
  write_tensor(*backend, in->tensor(), rgb_bytes(image, TensorType::F32));
  auto big = rgb_tensor(*backend, 80, 48, TensorType::F32);
  auto small = rgb_tensor(*backend, 20, 12, TensorType::F32);
  for (int i = 0; i < 3; ++i) {
    require_ok(ops.resample(in->tensor(), k::Filter::Spline36, big->tensor()));
    require_ok(ops.resample(in->tensor(), k::Filter::Area, small->tensor()));
  }
  settle_stamps(*backend);
  const std::vector<GpuStageSummary> stages = ops.gpu_profile();
  const GpuStageSummary* up = find_stage(stages, "Spline36 upscale");
  const GpuStageSummary* down = find_stage(stages, "Area reduction");
  REQUIRE(up != nullptr);
  REQUIRE(down != nullptr);
  check_measured(*up, 3);
  check_measured(*down, 3);
  // Measuring does not change the image.
  const auto want = k::ref::resize(image, 80, 48, k::Filter::Spline36);
  REQUIRE(want);
  const k::RgbImage got =
      rgb_from(read_tensor(*backend, big->tensor(), 4U * 3 * 80 * 48), 80, 48, TensorType::F32);
  CHECK(max_abs_diff(got, *want) <= k::tolerance::kRgbF16);
}

TEST_CASE("GPU profile: a step that signals a slot leaves with its end timestamp",
          "[vk_backend][stage_clock]") {
  TempDir dir("profile-ring");
  auto backend = make_backend(dir.path());
  auto& ops = static_cast<vk::VulkanKernelOps&>(*backend->kernels());
  if (ops.clock() == nullptr) SKIP("no timestamps on the compute queue: empty profile");
  auto image = vk::StorageImage::create(backend->context(), backend->memory(), 20, 12);
  if (!image && image.error().code == RefusalCode::FeatureUnavailable) SKIP(describe(image.error()));
  REQUIRE(image);
  auto semaphore = require_value(vk::TimelineSemaphore::create(backend->context(), 0));
  const auto bits = [](auto handle) { return vk::detail::to_bits(handle); };
  const RingSlotDesc slot{.index = 0,
                          .generation = 1,
                          .width = 20,
                          .height = 12,
                          .image = bits(image->image()),
                          .semaphore = bits(semaphore.handle())};
  const k::RgbImage rgb = synthetic_rgb(20, 12, 21);
  auto t = rgb_tensor(*backend, 20, 12, TensorType::F32);
  write_tensor(*backend, t->tensor(), rgb_bytes(rgb, TensorType::F32));
  const std::uint64_t before = backend->context().queue_submits();
  require_ok(ops.write_ring(t->tensor(), slot, {.wait_value = 0, .signal_value = 1}));
  // The slot is signalled without another call: the batch has left, end timestamp included.
  CHECK(backend->context().queue_submits() > before);
  require_ok(backend->context().wait_on_host(semaphore.at(1)));
  settle_stamps(*backend);
  const std::vector<GpuStageSummary> stages = ops.gpu_profile();
  const GpuStageSummary* ring = find_stage(stages, "ring write");
  REQUIRE(ring != nullptr);
  check_measured(*ring, 1);
  const auto codes = require_value(vk::read_rgba16(backend->context(), backend->memory(), *image));
  const auto want = k::ref::to_rgba16(rgb);
  REQUIRE(want);
  CHECK(codes == *want);
}

TEST_CASE("GPU profile: an engine upscales, its role and its shape", "[vk_backend][stage_clock]") {
  TempDir dir("profile-engine");
  auto backend = make_backend(dir.path() / "cache", {.autotune = false});
  auto& ops = static_cast<vk::VulkanKernelOps&>(*backend->kernels());
  if (ops.clock() == nullptr) SKIP("no timestamps on the compute queue: empty profile");
  const bool half = backend->profile().target.f16_storage;
  const TensorType type = half ? TensorType::F16 : TensorType::F32;
  const ModelSpec model = write_model(dir.path(), "span_profile", span_like(half).bytes(), type);
  const Shape shape{{1, 3, 24, 32}};
  Progress progress;
  const Artifact artifact =
      require_value(backend->build(model, ShapeSet{.min = shape, .opt = shape, .max = shape}, progress));
  auto engine = require_value(backend->load(artifact));
  auto in = require_value(backend->alloc_tensor(type, shape));
  auto out = require_value(backend->alloc_tensor(type, Shape{{1, 3, 48, 64}}));
  std::array inputs{in->tensor()};
  std::array outputs{out->tensor()};
  require_ok(backend->enqueue(*engine, inputs, outputs));
  require_ok(backend->enqueue(*engine, inputs, outputs));
  // The timestamps do not count in the queue: two engines, two values, as without a profile.
  const Fence fence = require_value(backend->signal());
  CHECK(fence.value == 2);
  require_ok(backend->wait(fence));
  settle_stamps(*backend);
  const std::vector<GpuStageSummary> stages = ops.gpu_profile();
  const GpuStageSummary* net = find_stage(stages, "engine 3×24×32");
  const GpuStageSummary* role = find_stage(stages, "role upscale");
  REQUIRE(net != nullptr);
  REQUIRE(role != nullptr);
  check_measured(*net, 2);
  check_measured(*role, 2);
  CHECK(find_stage(stages, "role interpolation") == nullptr);
}

// TemporalFix returns an image of the size it reads, like interpolation, and shares the upscaler's lane: a
// chain on a single lane plays all three there, only the lane of the load tells them apart.
TEST_CASE("GPU profile: an engine that keeps the size has the role of the lane it is loaded on",
          "[vk_backend][stage_clock]") {
  TempDir dir("profile-roles");
  auto backend = make_backend(dir.path() / "cache", {.autotune = false});
  auto& ops = static_cast<vk::VulkanKernelOps&>(*backend->kernels());
  if (ops.clock() == nullptr) SKIP("no timestamps on the compute queue: empty profile");
  const bool half = backend->profile().target.f16_storage;
  const TensorType type = half ? TensorType::F16 : TensorType::F32;
  const ModelSpec model = write_model(dir.path(), "same_size", rife_like(half).bytes(), type);
  const Shape shape{{1, 6, 16, 24}};
  Progress progress;
  const Artifact artifact =
      require_value(backend->build(model, ShapeSet{.min = shape, .opt = shape, .max = shape}, progress));
  backend->use_lane(Lane::Interpolate);
  auto motion = require_value(backend->load(artifact));
  backend->use_lane(Lane::Upscale);
  auto temporal = require_value(backend->load(artifact));
  auto in = require_value(backend->alloc_tensor(type, shape));
  auto out = require_value(backend->alloc_tensor(type, Shape{{1, 3, 16, 24}}));
  std::array inputs{in->tensor()};
  std::array outputs{out->tensor()};
  require_ok(backend->enqueue(*motion, inputs, outputs));
  require_ok(backend->enqueue(*temporal, inputs, outputs));
  require_ok(backend->enqueue(*temporal, inputs, outputs));
  settle_stamps(*backend);
  const std::vector<GpuStageSummary> stages = ops.gpu_profile();
  const GpuStageSummary* interpolation = find_stage(stages, "role interpolation");
  const GpuStageSummary* temporal_fix = find_stage(stages, "role TemporalFix");
  REQUIRE(interpolation != nullptr);
  REQUIRE(temporal_fix != nullptr);
  check_measured(*interpolation, 1);
  check_measured(*temporal_fix, 2);
  CHECK(find_stage(stages, "role upscale") == nullptr);
}
