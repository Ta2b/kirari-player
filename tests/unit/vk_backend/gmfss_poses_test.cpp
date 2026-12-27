// Keep poses on GMFSS on the Vulkan backend (io/gmfss_poses.cpp): the ratios of a pair, then its motions at
// the three levels for several instants, against kernels/ref/gmfss_poses.cpp.
#include "kernels/ref/gmfss_poses.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/gmfss_poses.h"
#include "worse.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::test::worse;
namespace k = kirari::kernels;

namespace {

constexpr int kW = 72;
constexpr int kH = 40;

struct DrawnMotion {
  k::ref::SplatMotion planes;
  std::unique_ptr<TensorBuffer> tensor;
};

// Flow of ±reach pixels, metric of ±12: the ±10 bound serves.
DrawnMotion motion(vk::VulkanBackend& backend, TensorType type, int w, int h, std::uint32_t seed,
                   float reach) {
  const k::RgbImage flow = stored(synthetic_rgb(w, h, seed, -reach, reach), type);
  const k::RgbImage metric = stored(synthetic_rgb(w, h, seed + 7, -12.0F, 12.0F), type);
  DrawnMotion made{.planes = {.planes = {flow.planes[0], flow.planes[1], metric.planes[0]}},
                   .tensor = rgb_tensor(backend, w, h, type, k::kGmfssMotionChannels)};
  write_tensor(backend, made.tensor->tensor(), planes_bytes(made.planes.planes, type));
  return made;
}

float worst_of(vk::VulkanBackend& backend, const Tensor& tensor, TensorType type,
               std::span<const k::PlaneF> want) {
  const int w = want[0].width;
  const int h = want[0].height;
  const auto planes = static_cast<int>(want.size());
  const std::size_t element = type == TensorType::F16 ? 2 : 4;
  const auto got = planes_from(
      read_tensor(backend, tensor,
                  element * static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * want.size()),
      w, h, planes, type);
  float worst = 0.0F;
  for (std::size_t p = 0; p < want.size(); ++p)
    for (std::size_t i = 0; i < want[p].data.size(); ++i)
      worst = worse(worst, std::fabs(got[p].data[i] - want[p].data[i]));
  return worst;
}

}  // namespace

TEST_CASE("KernelOps: the poses of GMFSS against kernels/ref", "[vk_backend][kernels][gmfss][poses]") {
  TempDir dir("gmfss_poses");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  std::vector<TensorType> types{TensorType::F32};
  if (backend->profile().target.f16_storage) types.push_back(TensorType::F16);
  for (const TensorType type : types) {
    CAPTURE(static_cast<int>(type));
    const DrawnMotion before = motion(*backend, type, kW, kH, 300, 5.0F);
    std::array<std::array<DrawnMotion, k::kGmfssLevels>, 2> pair;
    for (std::size_t side = 0; side < 2; ++side)
      for (std::size_t level = 0; level < pair[side].size(); ++level)
        pair[side][level] = motion(*backend, type, kW >> level, kH >> level,
                                   static_cast<std::uint32_t>(320 + 40 * side + 10 * level), 9.0F);
    auto ratios = rgb_tensor(*backend, kW, kH, type, k::kGmfssRatioPlanes);
    std::vector<std::unique_ptr<TensorBuffer>> outs;
    std::vector<KernelOps::PosedMotion> jobs;
    for (int side = 0; side < 2; ++side) {
      for (const DrawnMotion& m : pair[static_cast<std::size_t>(side)]) {
        const k::PlaneF& like = m.planes.planes[0];
        outs.push_back(rgb_tensor(*backend, like.width, like.height, type, k::kGmfssMotionChannels));
        jobs.push_back({.side = side, .motion = m.tensor->tensor(), .out = outs.back()->tensor()});
      }
    }
    for (const bool held : {false, true}) {
      CAPTURE(held);
      REQUIRE(ops.gmfss_pose_ratios(held ? Tensor{} : before.tensor->tensor(), pair[0][0].tensor->tensor(),
                                    pair[1][0].tensor->tensor(), ratios->tensor()));
      auto want =
          k::ref::gmfss_pose_ratios(held ? nullptr : &before.planes, pair[0][0].planes, pair[1][0].planes);
      REQUIRE(want);
      // Under one, a half has 11 bits; the bilinear read adds its own roundings.
      CHECK(worst_of(*backend, ratios->tensor(), type, *want) <= (type == TensorType::F16 ? 6e-4F : 1e-5F));
      // Several instants of one pair: the scale alone changes in the recording.
      for (const float t : {0.2F, 0.5F, 0.85F}) {
        CAPTURE(t);
        REQUIRE(ops.gmfss_pose_motions(ratios->tensor(), jobs, t));
        for (std::size_t i = 0; i < jobs.size(); ++i) {
          CAPTURE(i);
          const DrawnMotion& m = pair[i / k::kGmfssLevels][i % k::kGmfssLevels];
          const auto posed = k::ref::gmfss_pose_motion(*want, m.planes, jobs[i].side, t);
          REQUIRE(posed);
          // Values up to 24, of steps of 2^-6 in halves, times a ratio rounded once.
          CHECK(worst_of(*backend, outs[i]->tensor(), type, posed->planes) <=
                (type == TensorType::F16 ? 0.03F : 2e-4F));
        }
      }
    }
    auto refused = ops.gmfss_pose_motions(ratios->tensor(), jobs, 1.0F);
    REQUIRE_FALSE(refused);
    refused = ops.gmfss_pose_motions(ratios->tensor(), {}, 0.5F);
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
    CHECK_FALSE(ops.gmfss_pose_ratios(Tensor{}, pair[0][1].tensor->tensor(), pair[1][0].tensor->tensor(),
                                      ratios->tensor()));
  }
}
