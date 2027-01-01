// GMFSS Fortuna Union between its two graphs on the Vulkan backend (io/gmfss.cpp): the pair's input with the
// border copied, and the splats of one instant against ref::soft_splat, the fusion's instant filled along the
// way.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "kernels/ref/gmfss.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/tolerance.h"
#include "worse.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::test::worse;
namespace k = kirari::kernels;

namespace {

std::vector<TensorType> types_of(const vk::VulkanBackend& backend) {
  std::vector<TensorType> types{TensorType::F32};
  if (backend.profile().target.f16_storage) types.push_back(TensorType::F16);
  return types;
}

std::size_t element_of(TensorType type) {
  return type == TensorType::F16 ? 2 : 4;
}

// A source of planes planes, its motion (flow of ±4 pixels, metric of ±12: the ±10 bound serves) and what the
// tensor keeps of it.
struct SplatCase {
  std::vector<k::PlaneF> source;
  k::ref::SplatMotion motion;
  std::unique_ptr<TensorBuffer> source_tensor;
  std::unique_ptr<TensorBuffer> motion_tensor;
};

SplatCase splat_case(vk::VulkanBackend& backend, TensorType type, int w, int h, int planes,
                     std::uint32_t seed) {
  SplatCase c;
  for (int p = 0; p < planes; ++p) {
    c.source.push_back(stored(synthetic_rgb(w, h, seed + static_cast<std::uint32_t>(p)), type).planes[0]);
  }
  const k::RgbImage flow = stored(synthetic_rgb(w, h, seed + 50, -4.0F, 4.0F), type);
  const k::RgbImage metric = stored(synthetic_rgb(w, h, seed + 60, -12.0F, 12.0F), type);
  c.motion.planes = {flow.planes[0], flow.planes[1], metric.planes[0]};
  c.source_tensor = rgb_tensor(backend, w, h, type, planes);
  c.motion_tensor = rgb_tensor(backend, w, h, type, k::kGmfssMotionChannels);
  write_tensor(backend, c.source_tensor->tensor(), planes_bytes(c.source, type));
  write_tensor(backend, c.motion_tensor->tensor(), planes_bytes(c.motion.planes, type));
  return c;
}

}  // namespace

TEST_CASE("KernelOps: input of the GMFSS pair, edge copied", "[vk_backend][kernels][gmfss]") {
  TempDir dir("gmfss_frames");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  constexpr int w = 70;
  constexpr int h = 38;
  for (const TensorType type : types_of(*backend)) {
    CAPTURE(static_cast<int>(type));
    const k::RgbImage a = stored(synthetic_rgb(w, h, 31), type);
    const k::RgbImage b = stored(synthetic_rgb(w, h, 32), type);
    auto ta = rgb_tensor(*backend, w, h, type);
    auto tb = rgb_tensor(*backend, w, h, type);
    write_tensor(*backend, ta->tensor(), rgb_bytes(a, type));
    write_tensor(*backend, tb->tensor(), rgb_bytes(b, type));
    const k::RifeGeometry g = k::rife_geometry(w, h, k::kGmfssAlign);
    auto frames = rgb_tensor(*backend, g.padded_width, g.padded_height, type, k::kGmfssFramePlanes);
    REQUIRE(ops.gmfss_frames(ta->tensor(), tb->tensor(), frames->tensor()));
    const std::size_t plane =
        static_cast<std::size_t>(g.padded_width) * static_cast<std::size_t>(g.padded_height);
    const auto got = planes_from(read_tensor(*backend, frames->tensor(), element_of(type) * plane * 6),
                                 g.padded_width, g.padded_height, k::kGmfssFramePlanes, type);
    float worst = 0.0F;
    for (int y = 0; y < g.padded_height; ++y) {
      for (int x = 0; x < g.padded_width; ++x) {
        const int sx = std::clamp(x - g.left, 0, w - 1);
        const int sy = std::clamp(y - g.top, 0, h - 1);
        for (std::size_t c = 0; c < 3; ++c) {
          worst = worse(worst, std::fabs(got[c].at(x, y) - a.planes[c].at(sx, sy)));
          worst = worse(worst, std::fabs(got[c + 3].at(x, y) - b.planes[c].at(sx, sy)));
        }
      }
    }
    CHECK(worst == 0.0F);
  }
}

TEST_CASE("KernelOps: GMFSS splats of an instant against kernels/ref", "[vk_backend][kernels][gmfss]") {
  TempDir dir("gmfss_splats");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  for (const TensorType type : types_of(*backend)) {
    CAPTURE(static_cast<int>(type));
    // Two sizes and two plane counts: the shared sums serve the largest.
    SplatCase large = splat_case(*backend, type, 40, 24, 3, 70);
    SplatCase small = splat_case(*backend, type, 20, 12, 5, 90);
    // The output of the large one in a slice of a larger tensor, like warped{k}_1.
    auto large_out = rgb_tensor(*backend, 40, 24, type, 6);
    Tensor slice = large_out->tensor();
    slice.shape.dims[1] = 3;
    slice.offset += 3 * 40 * 24 * element_of(type);
    auto small_out = rgb_tensor(*backend, 20, 12, type, 5);
    auto time = rgb_tensor(*backend, 1, 1, type, 1);
    for (const float t : {0.25F, 0.5F, 0.8F}) {
      CAPTURE(t);
      const std::array jobs{KernelOps::SplatJob{.source = large.source_tensor->tensor(),
                                                .motion = large.motion_tensor->tensor(),
                                                .s = k::gmfss_side_time(0, t),
                                                .out = slice},
                            KernelOps::SplatJob{.source = small.source_tensor->tensor(),
                                                .motion = small.motion_tensor->tensor(),
                                                .s = k::gmfss_side_time(1, t),
                                                .out = small_out->tensor()}};
      REQUIRE(ops.soft_splat_fill(jobs, time->tensor(), t));
      // Parallel FP32 atomicAdd rounding order varies by ~5.3e-5 against serial CPU accumulation.
      const float tolerance = type == TensorType::F16 ? 2.0F * k::tolerance::kRgbF16 : 1e-4F;
      const auto compare = [&](const SplatCase& c, const Tensor& out, int w, int h, float s) {
        const auto want = k::ref::soft_splat(c.source, c.motion, s);
        REQUIRE(want);
        const auto planes = static_cast<int>(c.source.size());
        const auto got = planes_from(
            read_tensor(*backend, out, element_of(type) * static_cast<std::size_t>(w * h * planes)), w, h,
            planes, type);
        float worst = 0.0F;
        for (std::size_t p = 0; p < want->size(); ++p) {
          for (std::size_t i = 0; i < (*want)[p].data.size(); ++i)
            worst = worse(worst, std::fabs(got[p].data[i] - (*want)[p].data[i]));
        }
        CHECK(worst <= tolerance);
      };
      compare(large, slice, 40, 24, k::gmfss_side_time(0, t));
      compare(small, small_out->tensor(), 20, 12, k::gmfss_side_time(1, t));
      const auto instant =
          planes_from(read_tensor(*backend, time->tensor(), element_of(type)), 1, 1, 1, type);
      CHECK(std::fabs(instant[0].data[0] - t) <= tolerance);
    }
  }
}

// D18-04: the variant with the native atomic float addition (trial KIRARI_AB_VK_ATOMIC_FLOAT=1) gives the
// reference's sums, like the compare-exchange loop, on a device that enables shaderBufferFloat32AtomicAdd
// (lavapipe does).
TEST_CASE("KernelOps: GMFSS splat by native atomic float addition against kernels/ref",
          "[vk_backend][kernels][gmfss]") {
  TempDir dir("gmfss_atomic");
  auto backend = make_backend(dir.path());
  if (!backend->context().caps().enabled.buffer_float32_atomic_add)
    SKIP("shaderBufferFloat32AtomicAdd not enabled on this device");
  KernelOps& ops = *backend->kernels();
  struct Trial {
    Trial() {
#ifdef _WIN32
      _putenv_s("KIRARI_AB_VK_ATOMIC_FLOAT", "1");
#else
      setenv("KIRARI_AB_VK_ATOMIC_FLOAT", "1", 1);
#endif
    }
    Trial(const Trial&) = delete;
    Trial& operator=(const Trial&) = delete;
    ~Trial() {
#ifdef _WIN32
      _putenv_s("KIRARI_AB_VK_ATOMIC_FLOAT", "");
#else
      unsetenv("KIRARI_AB_VK_ATOMIC_FLOAT");
#endif
    }
  };
  for (const TensorType type : types_of(*backend)) {
    CAPTURE(static_cast<int>(type));
    constexpr int w = 64;
    constexpr int h = 40;
    constexpr int planes = 5;
    SplatCase c = splat_case(*backend, type, w, h, planes, 110);
    auto out = rgb_tensor(*backend, w, h, type, planes);
    Tensor none{};
    const float s = 0.4F;
    const std::array job{KernelOps::SplatJob{.source = c.source_tensor->tensor(),
                                             .motion = c.motion_tensor->tensor(),
                                             .s = s,
                                             .out = out->tensor()}};
    {
      const Trial trial;
      REQUIRE(ops.soft_splat_fill(job, none, 0.5F));
    }
    const auto want = k::ref::soft_splat(c.source, c.motion, s);
    REQUIRE(want);
    const auto got = planes_from(
        read_tensor(*backend, out->tensor(), element_of(type) * static_cast<std::size_t>(w * h * planes)), w,
        h, planes, type);
    // Parallel FP32 atomicAdd rounding order varies by ~5.3e-5 against serial CPU accumulation.
    const float tolerance = type == TensorType::F16 ? 2.0F * k::tolerance::kRgbF16 : 1e-4F;
    float worst = 0.0F;
    for (std::size_t p = 0; p < want->size(); ++p)
      for (std::size_t i = 0; i < (*want)[p].data.size(); ++i)
        worst = worse(worst, std::fabs(got[p].data[i] - (*want)[p].data[i]));
    CHECK(worst <= tolerance);
  }
}

// The eight splats of one instant, the most the chain asks for, go in one recording; nine are refused, as
// under CUDA.
TEST_CASE("KernelOps: eight GMFSS splats in one pass, nine refused", "[vk_backend][kernels][gmfss]") {
  TempDir dir("gmfss_eight");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  constexpr int kJobs = 9;
  std::vector<SplatCase> cases;
  std::vector<std::unique_ptr<TensorBuffer>> outs;
  std::vector<KernelOps::SplatJob> jobs;
  for (int i = 0; i < kJobs; ++i) {
    cases.push_back(splat_case(*backend, TensorType::F32, 16, 8, 3, 200 + static_cast<std::uint32_t>(i)));
    outs.push_back(rgb_tensor(*backend, 16, 8, TensorType::F32, 3));
  }
  for (int i = 0; i < kJobs; ++i) {
    const auto at = static_cast<std::size_t>(i);
    jobs.push_back({.source = cases[at].source_tensor->tensor(),
                    .motion = cases[at].motion_tensor->tensor(),
                    .s = k::gmfss_side_time(i % 2, 0.5F),
                    .out = outs[at]->tensor()});
  }
  auto time = rgb_tensor(*backend, 1, 1, TensorType::F32, 1);
  const auto eight = ops.soft_splat_fill(std::span(jobs).first(8), time->tensor(), 0.5F);
  INFO((eight ? std::string() : eight.error().detail));
  REQUIRE(eight);
  const auto want = k::ref::soft_splat(cases[7].source, cases[7].motion, k::gmfss_side_time(1, 0.5F));
  REQUIRE(want);
  const auto got =
      planes_from(read_tensor(*backend, outs[7]->tensor(), 4 * 16 * 8 * 3), 16, 8, 3, TensorType::F32);
  float worst = 0.0F;
  for (std::size_t p = 0; p < want->size(); ++p)
    for (std::size_t i = 0; i < (*want)[p].data.size(); ++i)
      worst = worse(worst, std::fabs(got[p].data[i] - (*want)[p].data[i]));
  CHECK(worst <= 1e-5F);
  const auto nine = ops.soft_splat_fill(jobs, time->tensor(), 0.5F);
  REQUIRE_FALSE(nine);
  CHECK(nine.error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("KernelOps: a GMFSS splat that writes into its source is refused", "[vk_backend][kernels][gmfss]") {
  TempDir dir("gmfss_refused");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  SplatCase c = splat_case(*backend, TensorType::F32, 16, 8, 3, 5);
  const Tensor none{};
  KernelOps::SplatJob job{.source = c.source_tensor->tensor(),
                          .motion = c.motion_tensor->tensor(),
                          .s = 0.5F,
                          .out = c.source_tensor->tensor()};
  const auto refused = ops.soft_splat_fill(std::span(&job, 1), none, 0.5F);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::ShapeInvalid);
}
