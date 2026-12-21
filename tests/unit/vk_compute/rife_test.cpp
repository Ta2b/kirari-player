// RIFE input contract: crop of the padded RGB output (exact) and constant planes, against kernels/ref/rife.
#include "kernels/ref/rife.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/spec.h"
#include "rig.h"

using namespace kirari;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;
namespace k = kirari::kernels;

namespace {

void check_rgb_crop(Rig& rig, Precision p) {
  const k::RifeGeometry g = k::rife_geometry(90, 40);
  const k::RgbImage padded = as_stored(synthetic_rgb(g.padded_width, g.padded_height, 23), p);
  const auto want = k::ref::rife_crop(padded, g);
  REQUIRE(want);
  TensorBuffer src = upload_rgb(rig, padded, p);
  TensorBuffer dst = tensor_target(rig, 90, 40, 3, p);
  record_and_run(rig, [&](Recorder& r) { return rig.kernels().rife_crop(r, src.view, dst.view); });
  CHECK(download_rgb(rig, dst) == *want);
}

k::PlaneF stored(const k::PlaneF& plane, Precision p) {
  k::RgbImage one;
  one.planes = {plane, plane, plane};
  return as_stored(one, p).planes[0];
}

void check_constants(Rig& rig, Precision p) {
  constexpr float t = 0.3F;
  TensorBuffer input = tensor_target(rig, 128, 64, k::kRifeInputChannels, p);
  record_and_run(rig, [&](Recorder& r) { return rig.kernels().rife_constants(r, input.view, t); });
  const std::vector<k::PlaneF> planes = download_planes(rig, input);
  const auto constants = k::ref::rife_constant_planes(128, 64);
  REQUIRE(constants);
  CHECK(max_abs_diff(planes[static_cast<std::size_t>(k::kRifeChannelTime)],
                     stored(k::PlaneF(128, 64, t), p)) == 0.0F);
  for (std::size_t i = 0; i < constants->size(); ++i) {
    const std::size_t channel = static_cast<std::size_t>(k::kRifeChannelMeshX) + i;
    CHECK(max_abs_diff(planes[channel], stored((*constants)[i], p)) <= k::tolerance::kRgbF16);
  }
  // The planes of frames a and b stay with the ingestion: the kernel does not touch them.
  const std::vector<std::byte> head = read_bytes(rig, input.buffer, 64);
  CHECK(std::ranges::all_of(head, [](std::byte b) { return b == std::byte{0x7F}; }));
}

// The next instant of a filled input: only plane 6 changes, with the same rounding as the kernel.
void check_time(Rig& rig, Precision p) {
  TensorBuffer input = tensor_target(rig, 128, 64, k::kRifeInputChannels, p);
  record_and_run(rig, [&](Recorder& r) { return rig.kernels().rife_constants(r, input.view, 0.3F); });
  const std::vector<k::PlaneF> before = download_planes(rig, input);
  for (const float t : {0.7F, 1.0F / 3.0F}) {
    INFO("t = " << t);
    record_and_run(rig, [&](Recorder& r) { return rig.kernels().rife_time(r, input.view, t); });
    const std::vector<k::PlaneF> planes = download_planes(rig, input);
    for (auto i = static_cast<std::size_t>(k::kRifeChannelTime); i < planes.size(); ++i) {
      const bool time = i == static_cast<std::size_t>(k::kRifeChannelTime);
      CHECK(max_abs_diff(planes[i], time ? stored(k::PlaneF(128, 64, t), p) : before[i]) == 0.0F);
    }
    // The planes of the frames keep the bytes of tensor_target, which nothing wrote.
    const std::vector<std::byte> head = read_bytes(rig, input.buffer, 64);
    CHECK(std::ranges::all_of(head, [](std::byte b) { return b == std::byte{0x7F}; }));
  }
}

}  // namespace

TEST_CASE("RIFE: next instant, only the instant plane rewritten", "[vk_compute][rife]") {
  Rig rig = make_rig();
  check_time(rig, Precision::F32);
  if (rig.context->caps().enabled.storage_buffer_16bit) check_time(rig, Precision::F16);
}

TEST_CASE("RIFE: crop of a padded RGB output, exact", "[vk_compute][rife]") {
  Rig rig = make_rig();
  check_rgb_crop(rig, Precision::F32);
}

TEST_CASE("RIFE: crop of a float16 tensor, exact", "[vk_compute][rife]") {
  Rig rig = make_rig();
  require_f16(rig);
  check_rgb_crop(rig, Precision::F16);
}

TEST_CASE("RIFE: constant planes of the input tensor, in float", "[vk_compute][rife]") {
  Rig rig = make_rig();
  check_constants(rig, Precision::F32);
}

TEST_CASE("RIFE: constant planes of the input tensor, in float16", "[vk_compute][rife]") {
  Rig rig = make_rig();
  require_f16(rig);
  check_constants(rig, Precision::F16);
}

TEST_CASE("RIFE: sizes, formats and instants outside the contract refused", "[vk_compute][rife]") {
  Rig rig = make_rig();
  KernelRunner& kr = rig.kernels();
  TensorBuffer input = tensor_target(rig, 128, 64, k::kRifeInputChannels, Precision::F32);
  TensorBuffer unaligned = tensor_target(rig, 100, 64, k::kRifeInputChannels, Precision::F32);
  TensorBuffer rgb_padded = tensor_target(rig, 128, 64, 3, Precision::F32);
  TensorBuffer rgb_crop = tensor_target(rig, 100, 50, 3, Precision::F32);
  TensorBuffer rgb_wrong = tensor_target(rig, 100, 66, 3, Precision::F32);  // padded to 128 × 128
  Recorder r = require_value(Recorder::begin(*rig.context, *rig.memory));
  require_refusal(kr.rife_crop(r, rgb_padded.view, rgb_wrong.view), RefusalCode::InputMismatch);
  TensorView mixed = rgb_crop.view;
  mixed.precision = Precision::F16;
  mixed.buffer.size /= 2;
  if (rig.context->caps().enabled.storage_buffer_16bit) {
    require_refusal(kr.rife_crop(r, rgb_padded.view, mixed), RefusalCode::InputMismatch);
  }
  require_refusal(kr.rife_constants(r, unaligned.view, 0.5F), RefusalCode::InputMismatch);
  require_refusal(kr.rife_constants(r, rgb_padded.view, 0.5F), RefusalCode::InputMismatch);
  require_refusal(kr.rife_constants(r, input.view, 1.5F), RefusalCode::FieldOutOfRange);
  require_refusal(kr.rife_constants(r, input.view, std::numeric_limits<float>::quiet_NaN()),
                  RefusalCode::FieldOutOfRange);
  require_refusal(kr.rife_time(r, rgb_padded.view, 0.5F), RefusalCode::InputMismatch);
  require_refusal(kr.rife_time(r, input.view, 0.0F), RefusalCode::FieldOutOfRange);
  require_refusal(kr.rife_time(r, input.view, 1.0F), RefusalCode::FieldOutOfRange);
  CHECK(require_value(r.finish())->dispatches() == 0);
  // The right window, on the other hand, passes.
  record_and_run(rig, [&](Recorder& rec) { return kr.rife_crop(rec, rgb_padded.view, rgb_crop.view); });
}
