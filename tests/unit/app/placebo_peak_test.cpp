// When libplacebo's peak detection runs (placebo_peak.h): an HDR10 source whose metadata fit under the
// screen's peak has nothing to measure, and the synchronous readback is spared (E21-01); which frames wait
// for it.
#include "app/play/screen/placebo_peak.h"

#include <cstdint>

#include <catch2/catch_test_macros.hpp>
#include <libplacebo/colorspace.h>

#include "core/ring.h"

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

// Session::tick shows up to 165 frames per second of a source at 24: waiting for the peak of each one held
// the presenting thread on a busy card.
TEST_CASE("peak detection: an interpolated frame of the same shot does not wait", "[app][screen]") {
  PeakReads reads;
  const auto waits = [&](const kirari::RingFrame& frame) { return reads.waits(peak_source(frame)); };
  const auto at = [](std::uint32_t left, std::uint32_t right, std::int64_t num, std::uint32_t epoch = 0) {
    return kirari::RingFrame{
        .left = {left}, .right = {right}, .t_num = num, .t_den = left == right ? 1 : 7, .epoch = epoch};
  };
  CHECK(waits(at(1, 1, 0)));  // the first frame: nothing measured yet
  for (std::int64_t t = 1; t < 7; ++t) CHECK_FALSE(waits(at(1, 2, t)));
  CHECK(waits(at(2, 2, 0)));        // the next source, which a cut can have put there
  CHECK_FALSE(waits(at(2, 2, 0)));  // shown again
  // A source skipped by a chain that is late: the first frame that starts from the new one.
  CHECK(waits(at(4, 5, 3)));
  CHECK_FALSE(waits(at(4, 5, 4)));
  // A seek can land on the same number.
  CHECK(waits(at(4, 5, 4, 1)));
  // A new output or renderer: what was smoothed is gone.
  reads.forget();
  CHECK(waits(at(4, 5, 5, 1)));
}

TEST_CASE("peak detection: at a cut, the new shot copied before its own frame is waited for",
          "[app][screen]") {
  PeakReads reads;
  const auto copied = [](std::int64_t num) {
    return kirari::RingFrame{.left = {1}, .right = {2}, .t_num = num, .t_den = 4, .repeated = true};
  };
  CHECK(reads.waits(peak_source({.left = {1}, .right = {1}})));
  CHECK_FALSE(reads.waits(peak_source(copied(1))));
  CHECK(reads.waits(peak_source(copied(2))));
  CHECK_FALSE(reads.waits(peak_source(copied(3))));
  CHECK_FALSE(reads.waits(peak_source({.left = {2}, .right = {2}})));  // the same picture
}
