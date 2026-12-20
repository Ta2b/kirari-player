// The buffers of fused TemporalFix (spec/tfix_fused.h, tfix_layout): in planes, per pixel for the native
// kernels, and per pixel input by input for those a Vulkan Conv reads in Nhwc16.
#include "kernels/spec/tfix_fused.h"

#include <cstddef>

#include <catch2/catch_test_macros.hpp>

namespace kirari::kernels {
namespace {

constexpr int kH = 544;  // a half-size 1080p network
constexpr int kW = 960;

// The space of a buffer: from its start to the next one, alignment included.
std::size_t span_of(std::size_t begin, std::size_t next) {
  return next - begin;
}

TEST_CASE("TemporalFix: an input stored per pixel takes the stride of 16 or 32 channels",
          "[kernels][tfix_fused]") {
  constexpr TfixLayout planes = tfix_layout(kH, kW, true, false);
  constexpr TfixLayout native = tfix_layout(kH, kW, true, true);
  // X_1 alone per pixel: 26 → 32 channels; X_0 and X_2 stay in planes, the head's input too.
  constexpr TfixLayout x1 = tfix_layout(kH, kW, true, false, 1U << 1);
  const auto plane = static_cast<std::size_t>(tfix_block_x(1, kH, kW).plane());
  CHECK(span_of(planes.x[1], planes.y[1]) == tfix_align(std::size_t{kTfixSupports} * kTfixX * plane));
  CHECK(span_of(x1.x[1], x1.y[1]) == tfix_align(std::size_t{kTfixSupports} * 32 * plane));
  CHECK(span_of(x1.x[0], x1.y[0]) == span_of(planes.x[0], planes.y[0]));
  CHECK(span_of(x1.x[2], x1.y[2]) == span_of(planes.x[2], planes.y[2]));
  CHECK(span_of(x1.conf_in, x1.mask_half) == span_of(planes.conf_in, planes.mask_half));

  // All inputs per pixel: the same strides as the native kernels, outputs in planes.
  constexpr unsigned all = 0b111U | kTfixHwcConf;
  constexpr TfixLayout hwc = tfix_layout(kH, kW, true, false, all);
  for (std::size_t b = 0; b < 3; ++b) {
    CHECK(span_of(hwc.x[b], hwc.y[b]) == span_of(native.x[b], native.y[b]));
  }
  CHECK(span_of(hwc.conf_in, hwc.mask_half) == span_of(native.conf_in, native.mask_half));
  CHECK(span_of(hwc.y[2], hwc.conf_in) == span_of(planes.y[2], planes.conf_in));
}

TEST_CASE("TemporalFix: the compact native window reserves only what its path reads",
          "[kernels][tfix_fused]") {
  constexpr TfixLayout full = tfix_layout(kH, kW, true, true);
  constexpr TfixLayout flow1 = tfix_layout(kH, kW, true, true, 0, {.flow1 = true});
  constexpr TfixLayout both = tfix_layout(kH, kW, true, true, 0, {.flow1 = true, .flow2 = true});
  const auto plane1 = static_cast<std::size_t>(tfix_block_x(1, kH, kW).plane());
  const auto plane2 = static_cast<std::size_t>(tfix_block_x(2, kH, kW).plane());
  const auto half = static_cast<std::size_t>(tfix_level(2, kH, kW, 1).plane());
  // X1 and X2: their flow alone, two channels per point; the head's input at stride 24.
  CHECK(span_of(flow1.x[1], flow1.y[1]) == tfix_align(std::size_t{kTfixSupports} * 2 * plane1));
  CHECK(span_of(flow1.x[2], flow1.y[2]) == span_of(full.x[2], full.y[2]));
  CHECK(span_of(flow1.conf_in, flow1.mask_half) == span_of(full.conf_in, full.mask_half));
  CHECK(span_of(both.x[2], both.y[2]) == tfix_align(std::size_t{kTfixSupports} * 2 * plane2));
  CHECK(span_of(both.conf_in, both.mask_half) ==
        tfix_align(std::size_t{kTfixSupports} * kTfixHeadCompactLd * half));
  // The rest keeps its size.
  CHECK(span_of(both.x[0], both.y[0]) == span_of(full.x[0], full.y[0]));
  for (std::size_t b = 0; b < 3; ++b)
    CHECK(span_of(both.y[b], b < 2 ? both.x[b + 1] : both.conf_in) ==
          span_of(full.y[b], b < 2 ? full.x[b + 1] : full.conf_in));
  CHECK(both.elements - both.conf_out == full.elements - full.conf_out);
  // A half-size 1080p window: from ~127 MiB to ~59 MiB.
  CHECK(full.bytes() > 2 * both.bytes());
  // In planes (Vulkan), the compact choices change nothing.
  constexpr TfixLayout planes = tfix_layout(kH, kW, true, false);
  constexpr TfixLayout planes_compact = tfix_layout(kH, kW, true, false, 0, {.flow1 = true, .flow2 = true});
  CHECK(planes_compact.elements == planes.elements);
  CHECK(planes_compact.conf_in == planes.conf_in);
}

}  // namespace
}  // namespace kirari::kernels
