// Backward warp by flow and blend at instant t against ref::warp_blend and ref::warp_blend_at, motion in a
// window of padded planes, in float and in float16 (tolerance kWarp).
#include "kernels/ref/warp.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/ref/half.h"
#include "kernels/spec.h"
#include "rig.h"

using namespace kirari;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;
namespace k = kirari::kernels;

namespace {

k::PlaneF stored(const k::PlaneF& plane, Precision p) {
  if (p == Precision::F32) return plane;
  k::PlaneF out = plane;
  for (float& v : out.data) v = k::ref::round_to_half(v);
  return out;
}

// Motion of fw × fh planes, window area; outside the window, values that must not count.
k::ref::Motion synthetic_motion(int fw, int fh, k::Window area, float reach, Precision p) {
  k::ref::Motion m{.flow = {}, .mask = stored(synthetic_plane(fw, fh, 40, 0.0F, 1.0F), p), .area = area};
  for (std::size_t c = 0; c < m.flow.size(); ++c) {
    m.flow[c] = stored(synthetic_plane(fw, fh, 41 + static_cast<std::uint32_t>(c), -reach, reach), p);
  }
  return m;
}

struct Pair {
  k::RgbImage a;
  k::RgbImage b;
  k::ref::Motion motion;
};

Pair synthetic_pair(int w, int h, int fw, int fh, k::Window area, Precision p) {
  return {.a = as_stored(synthetic_rgb(w, h, 50, 0.0F, 1.0F), p),
          .b = as_stored(synthetic_rgb(w, h, 51, 0.0F, 1.0F), p),
          .motion = synthetic_motion(fw, fh, area, 3.0F, p)};
}

void check_warp(Rig& rig, const Pair& pair, float t, Precision p) {
  INFO("t = " << t << ", precision " << static_cast<int>(p));
  const auto want = t == 0.5F ? k::ref::warp_blend(pair.a, pair.b, pair.motion)
                              : k::ref::warp_blend_at(pair.a, pair.b, pair.motion, t);
  REQUIRE(want);
  TensorBuffer a = upload_rgb(rig, pair.a, p);
  TensorBuffer b = upload_rgb(rig, pair.b, p);
  TensorBuffer flow = upload_planes(rig, pair.motion.flow, p);
  const std::array mask_plane{pair.motion.mask};
  TensorBuffer mask = upload_planes(rig, mask_plane, p);
  TensorBuffer dst = tensor_target(rig, a.view.width, a.view.height, 3, p);
  const MotionView motion{
      .flow = flow.view, .mask = mask.view, .area = pair.motion.area, .warp = pair.motion.warp};
  record_and_run(
      rig, [&](Recorder& r) { return rig.kernels().warp_blend(r, a.view, b.view, motion, t, dst.view); });
  CHECK(max_abs_diff(download_rgb(rig, dst), as_stored(*want, p)) <= k::tolerance::kWarp);
}

// Keep poses (warp_blend_poses): the instant of each pixel follows the motion of the previous pair. previous
// null: the previous pair was held.
void check_poses(Rig& rig, const Pair& pair, const k::ref::Motion* previous, float t, Precision p) {
  INFO("poses, t = " << t << ", previous " << (previous ? "present" : "held") << ", precision "
                     << static_cast<int>(p));
  const auto want = k::ref::warp_blend_poses(pair.a, pair.b, pair.motion, previous, t);
  REQUIRE(want);
  TensorBuffer a = upload_rgb(rig, pair.a, p);
  TensorBuffer b = upload_rgb(rig, pair.b, p);
  TensorBuffer flow = upload_planes(rig, pair.motion.flow, p);
  const std::array mask_plane{pair.motion.mask};
  TensorBuffer mask = upload_planes(rig, mask_plane, p);
  TensorBuffer before = previous ? upload_planes(rig, previous->flow, p) : tensor_target(rig, 1, 1, 4, p);
  TensorBuffer dst = tensor_target(rig, a.view.width, a.view.height, 3, p);
  const MotionView motion{
      .flow = flow.view, .mask = mask.view, .area = pair.motion.area, .warp = pair.motion.warp};
  const PoseView poses{.keep = true, .previous = previous ? &before.view : nullptr};
  record_and_run(rig, [&](Recorder& r) {
    return rig.kernels().warp_blend(r, a.view, b.view, motion, t, dst.view, poses);
  });
  const float diff = max_abs_diff(download_rgb(rig, dst), as_stored(*want, p));
  CHECK(diff <= k::tolerance::kWarp);
  // The poses really change the image compared with the same instant without them: the test does not pass
  // vacuously.
  const auto plain = k::ref::warp_blend_at(pair.a, pair.b, pair.motion, t);
  REQUIRE(plain);
  if (previous) CHECK(max_abs_diff(*want, *plain) > 1e-4F);
}

}  // namespace

TEST_CASE("warp: keeping the poses, with and without a previous pair, against the reference",
          "[vk_compute][warp][poses]") {
  Rig rig = make_rig();
  const Pair pair =
      synthetic_pair(80, 60, 64, 64, {.x = 4, .y = 6, .width = 40, .height = 30}, Precision::F32);
  const k::ref::Motion previous =
      synthetic_motion(64, 64, {.x = 4, .y = 6, .width = 40, .height = 30}, 4.0F, Precision::F32);
  for (const float t : {0.25F, 0.75F}) {
    check_poses(rig, pair, &previous, t, Precision::F32);
    check_poses(rig, pair, nullptr, t, Precision::F32);
  }
}

TEST_CASE("warp: keeping the poses in float16", "[vk_compute][warp][poses]") {
  Rig rig = make_rig();
  require_f16(rig);
  const Pair pair =
      synthetic_pair(80, 60, 64, 64, {.x = 4, .y = 6, .width = 40, .height = 30}, Precision::F16);
  const k::ref::Motion previous =
      synthetic_motion(64, 64, {.x = 4, .y = 6, .width = 40, .height = 30}, 4.0F, Precision::F16);
  check_poses(rig, pair, &previous, 0.25F, Precision::F16);
  check_poses(rig, pair, nullptr, 0.75F, Precision::F16);
}

TEST_CASE("warp: motion estimated at t = 1/2 and other instants, in float", "[vk_compute][warp]") {
  Rig rig = make_rig();
  // 80 × 60 frame, motion in the 40 × 30 window of 64 × 64 planes: sx = sy = 2.
  const Pair pair =
      synthetic_pair(80, 60, 64, 64, {.x = 4, .y = 6, .width = 40, .height = 30}, Precision::F32);
  for (const float t : {0.5F, 0.25F, 0.7F}) check_warp(rig, pair, t, Precision::F32);
  // Motion at the size of the frame, without a window.
  const Pair same =
      synthetic_pair(37, 21, 37, 21, {.x = 0, .y = 0, .width = 37, .height = 21}, Precision::F32);
  check_warp(rig, same, 0.5F, Precision::F32);
  check_warp(rig, same, 0.1F, Precision::F32);
}

TEST_CASE("warp: frames read in Catmull-Rom (warp_blend, CUBIC), in float", "[vk_compute][warp]") {
  Rig rig = make_rig();
  Pair pair = synthetic_pair(80, 60, 64, 64, {.x = 4, .y = 6, .width = 40, .height = 30}, Precision::F32);
  pair.motion.warp = k::RifeWarp::CatmullRom;
  for (const float t : {0.5F, 0.3F}) check_warp(rig, pair, t, Precision::F32);
  // Catmull-Rom really differs from bilinear on these images.
  Pair bilinear = pair;
  bilinear.motion.warp = k::RifeWarp::Bilinear;
  const auto cubic = k::ref::warp_blend(pair.a, pair.b, pair.motion);
  const auto plain = k::ref::warp_blend(bilinear.a, bilinear.b, bilinear.motion);
  REQUIRE(cubic);
  REQUIRE(plain);
  CHECK(max_abs_diff(*cubic, *plain) > 1e-3F);
}

TEST_CASE("warp: frames read in Catmull-Rom (warp_blend, CUBIC), in float16", "[vk_compute][warp]") {
  Rig rig = make_rig();
  require_f16(rig);
  Pair half = synthetic_pair(80, 60, 64, 64, {.x = 4, .y = 6, .width = 40, .height = 30}, Precision::F16);
  half.motion.warp = k::RifeWarp::CatmullRom;
  check_warp(rig, half, 0.5F, Precision::F16);
}

TEST_CASE("warp: Catmull-Rom in halves keeps the picture of the reference", "[vk_compute][warp]") {
  Rig rig = make_rig();
  require_f16(rig);
  // The motion at half the picture's size, whose reach brings pixels in from outside; every start in the
  // words.
  constexpr int kW = 640, kH = 360;
  Pair pair =
      synthetic_pair(kW, kH, 384, 192, {.x = 32, .y = 6, .width = 320, .height = 180}, Precision::F16);
  pair.motion.warp = k::RifeWarp::CatmullRom;
  for (const float t : {0.5F, 0.3F}) {
    const auto want = t == 0.5F ? k::ref::warp_blend(pair.a, pair.b, pair.motion)
                                : k::ref::warp_blend_at(pair.a, pair.b, pair.motion, t);
    REQUIRE(want);
    TensorBuffer a = upload_rgb(rig, pair.a, Precision::F16);
    TensorBuffer b = upload_rgb(rig, pair.b, Precision::F16);
    TensorBuffer flow = upload_planes(rig, pair.motion.flow, Precision::F16);
    const std::array mask_plane{pair.motion.mask};
    TensorBuffer mask = upload_planes(rig, mask_plane, Precision::F16);
    TensorBuffer dst = tensor_target(rig, kW, kH, 3, Precision::F16);
    const MotionView motion{
        .flow = flow.view, .mask = mask.view, .area = pair.motion.area, .warp = pair.motion.warp};
    record_and_run(
        rig, [&](Recorder& r) { return rig.kernels().warp_blend(r, a.view, b.view, motion, t, dst.view); });
    const k::RgbImage got = download_rgb(rig, dst);
    double squares = 0.0;
    for (std::size_t c = 0; c < got.planes.size(); ++c) {
      for (std::size_t i = 0; i < got.planes[c].data.size(); ++i) {
        const double e = got.planes[c].data[i] - want->planes[c].data[i];
        squares += e * e;
      }
    }
    const double psnr = -10.0 * std::log10(squares / (3.0 * kW * kH));
    CAPTURE(t, psnr, max_abs_diff(got, *want));
    CHECK(psnr >= 70.0);
    CHECK(max_abs_diff(got, *want) <= k::tolerance::kWarp);
  }
}

TEST_CASE("warp: float16 tensors", "[vk_compute][warp]") {
  Rig rig = make_rig();
  require_f16(rig);
  const Pair pair =
      synthetic_pair(80, 60, 64, 64, {.x = 4, .y = 6, .width = 40, .height = 30}, Precision::F16);
  check_warp(rig, pair, 0.5F, Precision::F16);
  check_warp(rig, pair, 0.3F, Precision::F16);
}

TEST_CASE("warp: instants, windows and tensors outside the contract refused", "[vk_compute][warp]") {
  Rig rig = make_rig();
  KernelRunner& kr = rig.kernels();
  TensorBuffer a = tensor_target(rig, 32, 16, 3, Precision::F32);
  TensorBuffer b = tensor_target(rig, 32, 16, 3, Precision::F32);
  TensorBuffer small = tensor_target(rig, 30, 16, 3, Precision::F32);
  TensorBuffer flow = tensor_target(rig, 16, 8, 4, Precision::F32);
  TensorBuffer mask = tensor_target(rig, 16, 8, 1, Precision::F32);
  TensorBuffer dst = tensor_target(rig, 32, 16, 3, Precision::F32);
  const MotionView motion{
      .flow = flow.view, .mask = mask.view, .area = {.x = 0, .y = 0, .width = 16, .height = 8}};
  Recorder r = require_value(Recorder::begin(*rig.context, *rig.memory));
  for (const float t : {0.0F, 1.0F, -0.5F, std::numeric_limits<float>::quiet_NaN()}) {
    require_refusal(kr.warp_blend(r, a.view, b.view, motion, t, dst.view), RefusalCode::FieldOutOfRange);
  }
  require_refusal(kr.warp_blend(r, a.view, small.view, motion, 0.5F, dst.view), RefusalCode::InputMismatch);
  for (const k::Window area : {k::Window{.x = 1, .y = 0, .width = 16, .height = 8},
                               k::Window{.x = 0, .y = 0, .width = 0, .height = 8},
                               k::Window{.x = -1, .y = 0, .width = 4, .height = 4},
                               k::Window{.x = 0, .y = 4, .width = 4, .height = 5}}) {
    MotionView outside = motion;
    outside.area = area;
    require_refusal(kr.warp_blend(r, a.view, b.view, outside, 0.5F, dst.view), RefusalCode::InputMismatch);
  }
  MotionView three_planes = motion;
  three_planes.flow.planes = 3;
  require_refusal(kr.warp_blend(r, a.view, b.view, three_planes, 0.5F, dst.view), RefusalCode::InputMismatch);
  if (rig.context->caps().enabled.storage_buffer_16bit) {
    TensorBuffer half_mask = tensor_target(rig, 16, 8, 1, Precision::F16);
    MotionView mixed = motion;
    mixed.mask = half_mask.view;
    require_refusal(kr.warp_blend(r, a.view, b.view, mixed, 0.5F, dst.view), RefusalCode::InputMismatch);
  }
  CHECK(require_value(r.finish())->dispatches() == 0);
}
