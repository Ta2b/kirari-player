// When libplacebo's peak detection runs (placebo_peak.h): an HDR10 source whose metadata fit under the
// screen's peak has nothing to measure, and the synchronous readback is spared (E21-01).
#include "app/play/screen/placebo_peak.h"

#include <catch2/catch_test_macros.hpp>
#include <libplacebo/colorspace.h>

using namespace kirari::app::play;

namespace {

pl_color_space pq(float max_luma, float max_cll = 0.0F) {
  pl_color_space space = pl_color_space_hdr10;
  space.hdr.max_luma = max_luma;
  space.hdr.max_cll = max_cll;
  return space;
}

}  // namespace

TEST_CASE("peak detection: not for a source whose metadata fit under the target", "[app][screen]") {
  const pl_color_space screen = pq(1000.0F);
  CHECK_FALSE(peak_detection_needed(pq(1000.0F, 1000.0F), screen, false));
  CHECK_FALSE(peak_detection_needed(pq(1000.0F), screen, false));  // mastering peak only
  CHECK_FALSE(peak_detection_needed(pq(0.0F, 800.0F), screen, false));
  // Above the target, or unknown: measured, tone mapping depends on it.
  CHECK(peak_detection_needed(pq(4000.0F, 800.0F), screen, false));
  CHECK(peak_detection_needed(pq(1000.0F, 1500.0F), screen, false));
  CHECK(peak_detection_needed(pq(0.0F), screen, false));
  // An SDR output (203 nits) compresses any HDR10 source.
  pl_color_space sdr = pl_color_space_bt709;
  sdr.transfer = PL_COLOR_TRC_GAMMA22;
  sdr.hdr.max_luma = 203.0F;
  CHECK(peak_detection_needed(pq(1000.0F, 1000.0F), sdr, false));
  // A target without a known peak: libplacebo's default.
  CHECK(peak_detection_needed(pq(1000.0F, 1000.0F), pq(0.0F), false));
}

TEST_CASE("peak detection: not for a frame graded in the exact space of the target", "[app][screen]") {
  const pl_color_space screen = pq(1000.0F, 1000.0F);
  CHECK_FALSE(peak_detection_needed(screen, screen, true));
  // Graded for another output (an HDR/SDR switch, graded_outputs.h): the source's rule.
  CHECK_FALSE(peak_detection_needed(pq(600.0F, 600.0F), screen, true));
  CHECK(peak_detection_needed(pq(1500.0F, 1500.0F), screen, true));
}

TEST_CASE("F21-01: peak detection, the offscreen target skips it like the hinted swapchain",
          "[app][screen]") {
  // A frame graded before the warp in the space the output announces: the bench runs' offscreen target takes
  // that space, as the swapchain does, rather than plain HDR10 without a peak.
  const pl_color_space hinted = hinted_hdr10(1000.0, 400.0);
  CHECK(hinted.transfer == PL_COLOR_TRC_PQ);
  CHECK(hinted.hdr.max_luma == 1000.0F);
  CHECK(hinted.hdr.max_cll == 1000.0F);
  CHECK(hinted.hdr.max_fall == 400.0F);
  CHECK_FALSE(peak_detection_needed(hinted, hinted, true));
  // Nothing announced (--no-hdr-metadata): plain HDR10, measured as in playback.
  const pl_color_space plain = hinted_hdr10(0.0, 0.0);
  CHECK(pl_color_space_equal(&plain, &pl_color_space_hdr10));
  CHECK(peak_detection_needed(plain, plain, true));
}
