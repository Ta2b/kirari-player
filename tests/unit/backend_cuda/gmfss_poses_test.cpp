// Keep poses on GMFSS under CUDA (gpu/nvidia/nets/gmfss/poses.h), through KernelOps: the ratios of a pair,
// then its motions at the three levels, against kernels/ref/gmfss_poses.cpp. Without an NVIDIA GPU, the test
// SKIPs.
#include "kernels/ref/gmfss_poses.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/worse.h"
#include "backend_fixture.h"
#include "kernels/ref/half.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/gmfss_poses.h"

namespace {

using namespace kirari;
using namespace kirari::test;
namespace k = kirari::kernels;

// The first level: no whole number of blocks, its quarter is whole.
constexpr int kW = 72, kH = 44;

struct Motion {
  k::ref::SplatMotion planes;
  std::unique_ptr<gpu::TensorBuffer> tensor;
};

float in_half(float value) {
  return k::ref::half_to_float(k::ref::float_to_half(value));
}

// Flow of ±reach pixels, metric of ±12: the ±10 bound serves.
Motion motion(gpu::Backend& backend, int w, int h, int seed, float reach) {
  Motion made;
  std::vector<float> values;
  for (std::size_t c = 0; c < made.planes.planes.size(); ++c) {
    k::PlaneF plane(w, h);
    const float most = c == 2 ? 12.0F : reach;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        plane.at(x, y) = in_half(most * std::sin(0.31F * static_cast<float>(x + 5 * seed) +
                                                 0.17F * static_cast<float>(y * (static_cast<int>(c) + 1))));
    values.insert(values.end(), plane.data.begin(), plane.data.end());
    made.planes.planes[c] = std::move(plane);
  }
  auto tensor = backend.alloc_tensor(gpu::TensorType::F16, {.dims = {1, k::kGmfssMotionChannels, h, w}});
  REQUIRE(tensor);
  made.tensor = std::move(*tensor);
  upload(made.tensor->tensor(), values);
  return made;
}

float worst_of(const gpu::Tensor& tensor, std::span<const k::PlaneF> want) {
  const std::vector<float> got = download(tensor);
  std::size_t at = 0;
  float worst = 0.0F;
  for (const k::PlaneF& plane : want)
    for (const float value : plane.data) worst = worse(worst, std::fabs(got.at(at++) - value));
  CHECK(at == got.size());
  return worst;
}

}  // namespace

TEST_CASE("CUDA backend: the poses of GMFSS against kernels/ref", "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  Loaded loaded;
  REQUIRE(loaded.backend != nullptr);
  gpu::Backend& backend = *loaded.backend;
  gpu::KernelOps& ops = *backend.kernels();
  const Motion before = motion(backend, kW, kH, 1, 5.0F);
  std::array<std::array<Motion, k::kGmfssLevels>, 2> pair;
  for (std::size_t side = 0; side < 2; ++side)
    for (std::size_t level = 0; level < pair[side].size(); ++level)
      pair[side][level] =
          motion(backend, kW >> level, kH >> level, static_cast<int>(2 + 3 * side + level), 9.0F);
  auto ratios = backend.alloc_tensor(gpu::TensorType::F16, {.dims = {1, k::kGmfssRatioPlanes, kH, kW}});
  REQUIRE(ratios);
  std::vector<std::unique_ptr<gpu::TensorBuffer>> outs;
  std::vector<gpu::KernelOps::PosedMotion> jobs;
  for (int side = 0; side < 2; ++side) {
    for (const Motion& m : pair[static_cast<std::size_t>(side)]) {
      auto out = backend.alloc_tensor(gpu::TensorType::F16, m.tensor->tensor().shape);
      REQUIRE(out);
      outs.push_back(std::move(*out));
      jobs.push_back({.side = side, .motion = m.tensor->tensor(), .out = outs.back()->tensor()});
    }
  }
  for (const bool held : {false, true}) {
    CAPTURE(held);
    REQUIRE(ops.gmfss_pose_ratios(held ? gpu::Tensor{} : before.tensor->tensor(), pair[0][0].tensor->tensor(),
                                  pair[1][0].tensor->tensor(), (*ratios)->tensor()));
    const auto want =
        k::ref::gmfss_pose_ratios(held ? nullptr : &before.planes, pair[0][0].planes, pair[1][0].planes);
    REQUIRE(want);
    // Under one, a half has 11 bits; the bilinear read adds its own roundings.
    CHECK(worst_of((*ratios)->tensor(), *want) <= 6e-4F);
    for (const float t : {0.2F, 0.5F, 0.85F}) {
      CAPTURE(t);
      REQUIRE(ops.gmfss_pose_motions((*ratios)->tensor(), jobs, t));
      for (std::size_t i = 0; i < jobs.size(); ++i) {
        CAPTURE(i);
        const auto posed = k::ref::gmfss_pose_motion(
            *want, pair[i / k::kGmfssLevels][i % k::kGmfssLevels].planes, jobs[i].side, t);
        REQUIRE(posed);
        // Values up to 24, of steps of 2^-6 in halves, times a ratio rounded once.
        CHECK(worst_of(outs[i]->tensor(), posed->planes) <= 0.03F);
      }
    }
  }
  CHECK_FALSE(ops.gmfss_pose_motions((*ratios)->tensor(), jobs, 1.0F));
  CHECK_FALSE(ops.gmfss_pose_motions((*ratios)->tensor(), {}, 0.5F));
  CHECK_FALSE(ops.gmfss_pose_ratios(gpu::Tensor{}, pair[0][1].tensor->tensor(), pair[1][0].tensor->tensor(),
                                    (*ratios)->tensor()));
}
