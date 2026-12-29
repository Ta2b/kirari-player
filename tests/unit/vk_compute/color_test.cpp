// YUV → RGB ingestion against kernels/ref on synthetic images, with the tolerances of
// kernels/spec/tolerance.h.
#include "kernels/ref/color.h"

#include <array>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "kernels/spec.h"
#include "rig.h"

using namespace kirari;
using namespace kirari::gpu::vk;
using namespace kirari::gpu::vk::test;
namespace k = kirari::kernels;

namespace {

constexpr std::array kFormats{k::Format::Nv12,    k::Format::P010,      k::Format::P016,
                              k::Format::Yuv420p, k::Format::Yuv420p10, k::Format::Yuv444p16};
constexpr std::array kMatrices{k::Matrix::Bt601, k::Matrix::Bt709, k::Matrix::Bt2020Ncl};
constexpr std::array kRanges{k::Range::Limited, k::Range::Full};
constexpr std::array kSitings{k::Siting::Left, k::Siting::Center, k::Siting::TopLeft};

k::ref::ColorSpec ref_color(const ColorSpec& c) {
  return {.matrix = c.matrix, .range = c.range, .siting = c.siting};
}

// All combinations of format × matrix × range; siting and filter rotate.
struct Case {
  k::Format format;
  ColorSpec color;
  k::Filter filter;
};

std::vector<Case> all_cases() {
  std::vector<Case> cases;
  std::size_t n = 0;
  for (const k::Format f : kFormats) {
    for (const k::Matrix m : kMatrices) {
      for (const k::Range r : kRanges) {
        const k::Filter filter = n % 4 == 3 ? k::Filter::Bilinear : k::Filter::Spline36;
        cases.push_back(
            {.format = f, .color = {.matrix = m, .range = r, .siting = kSitings[n % 3]}, .filter = filter});
        ++n;
      }
    }
  }
  return cases;
}

void check_ingest(Rig& rig, const Case& c, Precision precision, int w, int h) {
  INFO("format " << static_cast<int>(c.format) << ", matrix " << static_cast<int>(c.color.matrix)
                 << ", range " << static_cast<int>(c.color.range) << ", siting "
                 << static_cast<int>(c.color.siting) << ", filter " << static_cast<int>(c.filter) << ", " << w
                 << "x" << h);
  const k::YuvImage image = synthetic_yuv(c.format, w, h, static_cast<std::uint32_t>(w * 31 + h));
  const auto want = k::ref::yuv_to_rgb(image, ref_color(c.color), c.filter);
  REQUIRE(want);
  YuvBuffer src = upload_yuv(rig, image);
  TensorBuffer dst = tensor_target(rig, src.view.width, src.view.height, 3, precision);
  record_and_run(rig,
                 [&](Recorder& r) { return rig.kernels().ingest(r, src.view, c.color, dst.view, c.filter); });
  // A port against the reference: kRgbF16, in float as in float16 (compared with the reference stored in
  // float16).
  CHECK(max_abs_diff(download_rgb(rig, dst), as_stored(*want, precision)) <= k::tolerance::kRgbF16);
}

}  // namespace

TEST_CASE("ingestion: six formats, three matrices, two ranges, in float", "[vk_compute][color]") {
  Rig rig = make_rig();
  for (const Case& c : all_cases()) check_ingest(rig, c, Precision::F32, 22, 14);
}

TEST_CASE("ingestion: float16 tensor", "[vk_compute][color]") {
  Rig rig = make_rig();
  require_f16(rig);
  const std::vector<Case> cases = all_cases();
  for (std::size_t i = 0; i < cases.size(); i += 5) check_ingest(rig, cases[i], Precision::F16, 18, 10);
}

TEST_CASE("ingestion: edges and small sizes", "[vk_compute][color]") {
  Rig rig = make_rig();
  // 2 × 2 in 4:2:0: a single chroma column, all taps go through the mirror.
  for (const k::Siting s : kSitings) {
    check_ingest(rig, {.format = k::Format::Nv12, .color = {.siting = s}, .filter = k::Filter::Spline36},
                 Precision::F32, 2, 2);
  }
  // 4:4:4 accepts odd dimensions.
  check_ingest(rig, {.format = k::Format::Yuv444p16, .color = {}, .filter = k::Filter::Spline36},
               Precision::F32, 21, 13);
  check_ingest(rig, {.format = k::Format::P010, .color = {}, .filter = k::Filter::Bilinear}, Precision::F32,
               66, 34);
  // Rows that go by four elements, over several groups.
  check_ingest(rig, {.format = k::Format::Nv12, .color = {}, .filter = k::Filter::Spline36}, Precision::F32,
               136, 70);
  check_ingest(rig, {.format = k::Format::Yuv420p10, .color = {}, .filter = k::Filter::Spline36},
               Precision::F32, 100, 66);
}

TEST_CASE("color: sizes, formats and layouts outside the contract refused", "[vk_compute][color]") {
  Rig rig = make_rig();
  KernelRunner& kr = rig.kernels();
  YuvBuffer frame = upload_yuv(rig, synthetic_yuv(k::Format::Nv12, 22, 14, 1));
  TensorBuffer rgb = tensor_target(rig, 22, 14, 3, Precision::F32);
  Recorder r = require_value(Recorder::begin(*rig.context, *rig.memory));

  YuvView odd = frame.view;
  odd.width = 21;
  require_refusal(kr.ingest(r, odd, {}, rgb.view), RefusalCode::InputMismatch);
  require_refusal(tight_layout(k::Format::Nv12, 22, 13), RefusalCode::InputMismatch);
  require_refusal(tight_layout(k::Format::Yuv420p, 0, 2), RefusalCode::InputMismatch);
  YuvView unknown = frame.view;
  unknown.format = static_cast<k::Format>(9);
  require_refusal(kr.ingest(r, unknown, {}, rgb.view), RefusalCode::InputMismatch);
  YuvView misaligned = frame.view;
  misaligned.layout.cb.offset += 2;
  require_refusal(kr.ingest(r, misaligned, {}, rgb.view), RefusalCode::InputMismatch);
  YuvView narrow = frame.view;
  narrow.layout.luma.pitch = 20;
  require_refusal(kr.ingest(r, narrow, {}, rgb.view), RefusalCode::InputMismatch);
  YuvView truncated = frame.view;
  truncated.buffer.size -= 4;
  require_refusal(kr.ingest(r, truncated, {}, rgb.view), RefusalCode::InputMismatch);

  TensorBuffer small = tensor_target(rig, 20, 14, 3, Precision::F32);
  require_refusal(kr.ingest(r, frame.view, {}, small.view), RefusalCode::InputMismatch);
  TensorView short_view = rgb.view;
  short_view.buffer.size -= 4;
  require_refusal(kr.ingest(r, frame.view, {}, short_view), RefusalCode::InputMismatch);
  require_refusal(kr.ingest(r, frame.view, {.matrix = static_cast<k::Matrix>(7)}, rgb.view),
                  RefusalCode::InputMismatch);
  // Area only downscales, and without an offset.
  require_refusal(kr.ingest(r, frame.view, {}, rgb.view, k::Filter::Area), RefusalCode::InputMismatch);
  // No refusal left a dispatch behind it.
  CHECK(require_value(r.finish())->dispatches() == 0);
}
