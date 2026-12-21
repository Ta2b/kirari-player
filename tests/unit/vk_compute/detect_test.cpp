// The pair measurement the player makes (rgb_pair_diff): scene-cut score, block sums and worst block, against
// kernels/ref/detect.
#include "kernels/ref/detect.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/spec.h"
#include "rig.h"

using namespace kirari;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;
namespace k = kirari::kernels;

namespace {

constexpr k::Coefficients kBt709 = k::coefficients(k::Matrix::Bt709);

}  // namespace

TEST_CASE("RGB pair measurement: score, blocks and worst block against pair_scores, at both ranges (C50-01)",
          "[vk_compute][detect]") {
  Rig rig = make_rig();
  for (const k::Range range : {k::Range::Limited, k::Range::Full}) {
    const float levels = k::pair_levels(range);
    INFO("levels " << levels);
    const int w = 100;
    const int h = 70;
    const k::RgbImage a = synthetic_rgb(w, h, 11, 0.0F, 1.0F);
    const k::RgbImage b = synthetic_rgb(w, h, 12, 0.0F, 1.0F);
    TensorBuffer ga = upload_rgb(rig, a, Precision::F32);
    TensorBuffer gb = upload_rgb(rig, b, Precision::F32);
    const std::uint32_t count =
        KernelRunner::block_count(static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h));
    Buffer sums = make_buffer(rig, VkDeviceSize{count} * sizeof(float), MemoryUse::Readback);
    Buffer worst = make_buffer(rig, sizeof(std::uint32_t), MemoryUse::Readback);
    record_and_run(rig, [&](Recorder& r) {
      return rig.kernels().rgb_pair_diff(r, ga.view, gb.view, sums.view(), worst.view(), levels, kBt709);
    });
    const k::RifeGeometry g = k::rife_geometry(w, h);
    const auto want = k::ref::pair_scores(a, b, levels, g, kBt709.kr, kBt709.kb);
    REQUIRE(want);
    const std::vector<float> got_sums = read_as<float>(rig, sums, count);
    REQUIRE(got_sums.size() == want->block_sums.size());
    double total = 0.0;
    for (std::size_t i = 0; i < got_sums.size(); ++i) {
      CHECK(std::fabs(double{got_sums[i]} - want->block_sums[i]) <= 1e-4 * want->block_sums[i] + 1e-6);
      total += double{got_sums[i]};
    }
    const double area = static_cast<double>(w) * h;
    CHECK(std::fabs(k::pair_scene_score(total, levels, area) - want->scene_score) <=
          k::tolerance::kSceneScoreRelative * want->scene_score);
    const std::uint32_t got_worst = read_as<std::uint32_t>(rig, worst, 1U)[0];
    // The truncation of the worst block can differ by two steps depending on the order of the sums.
    CHECK(std::abs(static_cast<int>(got_worst) - static_cast<int>(want->worst_block)) <= 2);
    // Replayed on the same buffers for an identical pair: the worst block restarts from zero instead of
    // keeping that of the previous measurement.
    REQUIRE(got_worst > 0U);
    record_and_run(rig, [&](Recorder& r) {
      return rig.kernels().rgb_pair_diff(r, ga.view, ga.view, sums.view(), worst.view(), levels, kBt709);
    });
    CHECK(read_as<std::uint32_t>(rig, worst, 1U)[0] == 0U);
    for (const float sum : read_as<float>(rig, sums, count)) CHECK(sum == 0.0F);
  }
}

TEST_CASE("RGB pair measurement follows the source's matrix", "[vk_compute][detect]") {
  // A red to green change: the BT.709 luma weighs green more than BT.601 does, and the score doubled.
  Rig rig = make_rig();
  const int w = 64;
  const int h = 64;
  k::RgbImage a(w, h, 0.1F);
  k::RgbImage b(w, h, 0.1F);
  a.planes[0] = k::PlaneF(w, h, 0.8F);
  b.planes[1] = k::PlaneF(w, h, 0.7F);
  TensorBuffer ga = upload_rgb(rig, a, Precision::F32);
  TensorBuffer gb = upload_rgb(rig, b, Precision::F32);
  const std::uint32_t count =
      KernelRunner::block_count(static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h));
  const k::RifeGeometry g = k::rife_geometry(w, h);
  const double area = static_cast<double>(w) * h;
  for (const k::Matrix matrix : {k::Matrix::Bt601, k::Matrix::Bt709, k::Matrix::Bt2020Ncl}) {
    const k::Coefficients c = k::coefficients(matrix);
    INFO("kr " << c.kr << " kb " << c.kb);
    Buffer sums = make_buffer(rig, VkDeviceSize{count} * sizeof(float), MemoryUse::Readback);
    Buffer worst = make_buffer(rig, sizeof(std::uint32_t), MemoryUse::Readback);
    record_and_run(rig, [&](Recorder& r) {
      return rig.kernels().rgb_pair_diff(r, ga.view, gb.view, sums.view(), worst.view(), 219.0F, c);
    });
    const auto want = k::ref::pair_scores(a, b, 219.0F, g, c.kr, c.kb);
    REQUIRE(want);
    double total = 0.0;
    for (const float sum : read_as<float>(rig, sums, count)) total += double{sum};
    CHECK(std::fabs(k::pair_scene_score(total, 219.0F, area) - want->scene_score) <=
          k::tolerance::kSceneScoreRelative * want->scene_score);
    if (matrix == k::Matrix::Bt601) CHECK(std::fabs(want->scene_score - 0.1227) < 0.002);
  }
}
