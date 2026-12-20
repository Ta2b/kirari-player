// Temporal decisions: scene cut (reduction per group, double-precision sum on the host, kSceneScoreRelative)
// and held drawings (worst 16 × 16 block, exact), against kernels/ref/detect.
#include "kernels/ref/detect.h"

#include <algorithm>
#include <array>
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

constexpr std::array kFormats{k::Format::Nv12,    k::Format::P010,      k::Format::P016,
                              k::Format::Yuv420p, k::Format::Yuv420p10, k::Format::Yuv444p16};

std::array<int, 2> frame_size(k::Format f, int w, int h) {
  return k::info(f).subsampled ? std::array{w, h} : std::array{w + 1, h + 1};
}

// The difference of each block, computed as spec/detect.h writes it.
std::vector<std::uint32_t> block_deviations(const k::PlaneU16& a, const k::PlaneU16& b, k::Format f) {
  std::vector<std::uint32_t> out;
  for (int y0 = 0; y0 < a.height; y0 += k::kHeldBlock) {
    for (int x0 = 0; x0 < a.width; x0 += k::kHeldBlock) {
      const int x1 = std::min(x0 + k::kHeldBlock, a.width);
      const int y1 = std::min(y0 + k::kHeldBlock, a.height);
      std::uint32_t sum = 0;
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x)
          sum += static_cast<std::uint32_t>(std::abs(int{a.at(x, y)} - int{b.at(x, y)}));
      }
      out.push_back(sum * k::held_scale(f) / static_cast<std::uint32_t>((x1 - x0) * (y1 - y0)));
    }
  }
  return out;
}

double scene_on_gpu(Rig& rig, const YuvBuffer& a, const YuvBuffer& b) {
  const std::uint32_t count = KernelRunner::scene_partial_count(a.view.width, a.view.height);
  Buffer partials = make_buffer(rig, VkDeviceSize{count} * sizeof(float), MemoryUse::Readback);
  record_and_run(rig,
                 [&](Recorder& r) { return rig.kernels().scene_diff(r, a.view, b.view, partials.view()); });
  return scene_sum(read_as<float>(rig, partials, count));
}

}  // namespace

TEST_CASE("scene cut: sum and score against the reference, six formats", "[vk_compute][detect]") {
  Rig rig = make_rig();
  for (const k::Format f : kFormats) {
    const auto [w, h] = frame_size(f, 100, 70);
    INFO("format " << static_cast<int>(f) << ", " << w << "x" << h);
    const k::YuvImage a = synthetic_yuv(f, w, h, 1);
    const k::YuvImage b = synthetic_yuv(f, w, h, 2);
    YuvBuffer ga = upload_yuv(rig, a);
    YuvBuffer gb = upload_yuv(rig, b);
    const double sum = scene_on_gpu(rig, ga, gb);
    const auto want = k::ref::scene_diff_sum(a.y, b.y, f);
    REQUIRE(want);
    CHECK(std::fabs(sum - *want) <= k::tolerance::kSceneScoreRelative * *want);
    const k::RifeGeometry g = k::rife_geometry(w, h);
    const auto score = k::ref::scene_score(a.y, b.y, f, g);
    REQUIRE(score);
    const double ours = sum / (static_cast<double>(w) * h);
    CHECK(std::fabs(ours - *score) <= k::tolerance::kSceneScoreRelative * *score);
    CHECK(k::is_scene_cut(ours) == k::is_scene_cut(*score));
    // Two identical frames: exactly 0.
    CHECK(scene_on_gpu(rig, ga, ga) == 0.0);
  }
}

TEST_CASE("held drawings: each block and the worst exact, blocks truncated at the edges",
          "[vk_compute][detect]") {
  Rig rig = make_rig();
  for (const k::Format f : kFormats) {
    const auto [w, h] = frame_size(f, 100, 70);
    INFO("format " << static_cast<int>(f) << ", " << w << "x" << h);
    const k::YuvImage a = synthetic_yuv(f, w, h, 3);
    k::YuvImage b = a;
    // Small differences everywhere and one edge block clearly different.
    const auto shift = static_cast<std::uint32_t>(k::info(f).shift);
    const std::uint32_t level = k::level_unit(f) >> shift;  // one 8-bit level, in true codes
    for (std::size_t i = 0; i < b.y.data.size(); i += 7) {
      b.y.data[i] = static_cast<std::uint16_t>(((std::uint32_t{b.y.data[i]} >> shift) ^ level) << shift);
    }
    for (int y = 64; y < h; ++y) b.y.at(w - 1, y) = 0;
    YuvBuffer ga = upload_yuv(rig, a);
    YuvBuffer gb = upload_yuv(rig, b);
    const std::uint32_t count = KernelRunner::block_count(ga.view.width, ga.view.height);
    Buffer result = make_buffer(rig, (VkDeviceSize{count} + 1) * sizeof(std::uint32_t), MemoryUse::Readback);
    record_and_run(rig,
                   [&](Recorder& r) { return rig.kernels().block_diff(r, ga.view, gb.view, result.view()); });
    const std::vector<std::uint32_t> got = read_as<std::uint32_t>(rig, result, count + 1U);
    const auto worst = k::ref::block_diff_max(a.y, b.y, f);
    REQUIRE(worst);
    CHECK(got[0] == *worst);
    CHECK(std::vector(got.begin() + 1, got.end()) == block_deviations(a.y, b.y, f));
    CHECK(k::is_held(got[0]) == k::is_held(*worst));
  }
}

TEST_CASE("held drawings: replayed, the worst starts from zero at each run", "[vk_compute][detect]") {
  Rig rig = make_rig();
  const k::YuvImage a = synthetic_yuv(k::Format::Nv12, 64, 64, 4);
  const k::YuvImage b = synthetic_yuv(k::Format::Nv12, 64, 64, 5);
  YuvBuffer ga = upload_yuv(rig, a);
  YuvBuffer gb = upload_yuv(rig, b);
  const std::uint32_t count = KernelRunner::block_count(64, 64);
  Buffer result = make_buffer(rig, (VkDeviceSize{count} + 1) * sizeof(std::uint32_t), MemoryUse::Readback);
  const std::unique_ptr<Recording> recording =
      record(rig, [&](Recorder& r) { return rig.kernels().block_diff(r, ga.view, gb.view, result.view()); });
  run(rig, *recording);
  const std::uint32_t different = read_as<std::uint32_t>(rig, result, 1)[0];
  CHECK(different == *k::ref::block_diff_max(a.y, b.y, k::Format::Nv12));
  CHECK(different > 0);
  // b becomes a: the same recording must return 0, not the old maximum.
  write_bytes(rig, gb.buffer, pack(a, ga.view.layout));
  run(rig, *recording);
  CHECK(read_as<std::uint32_t>(rig, result, 1)[0] == 0);
}

TEST_CASE("detection: pairs and result buffers outside the contract refused", "[vk_compute][detect]") {
  Rig rig = make_rig();
  KernelRunner& kr = rig.kernels();
  YuvBuffer a = upload_yuv(rig, synthetic_yuv(k::Format::Nv12, 64, 32, 1));
  YuvBuffer other_size = upload_yuv(rig, synthetic_yuv(k::Format::Nv12, 64, 34, 1));
  YuvBuffer other_format = upload_yuv(rig, synthetic_yuv(k::Format::Yuv420p, 64, 32, 1));
  Buffer tiny = make_buffer(rig, 4, MemoryUse::Readback);
  Buffer enough = make_buffer(rig, 4096, MemoryUse::Readback);
  Recorder r = require_value(Recorder::begin(*rig.context, *rig.memory));
  require_refusal(kr.scene_diff(r, a.view, other_size.view, enough.view()), RefusalCode::InputMismatch);
  require_refusal(kr.scene_diff(r, a.view, other_format.view, enough.view()), RefusalCode::InputMismatch);
  require_refusal(kr.scene_diff(r, a.view, a.view, tiny.view()), RefusalCode::InputMismatch);
  require_refusal(kr.block_diff(r, a.view, other_size.view, enough.view()), RefusalCode::InputMismatch);
  require_refusal(kr.block_diff(r, a.view, a.view, tiny.view()), RefusalCode::InputMismatch);
  CHECK(require_value(r.finish())->dispatches() == 0);
}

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
