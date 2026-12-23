// Whether libplacebo's HDR peak detection runs (placebo_peak.h).
#include "app/play/screen/placebo_peak.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace kirari::app::play {

pl_color_space hinted_hdr10(double max_nits, double max_fall) {
  pl_color_space space = pl_color_space_hdr10;
  if (max_nits > 0.0) {
    space.hdr.max_luma = static_cast<float>(max_nits);
    space.hdr.min_luma = 0.0001F;
    space.hdr.max_cll = static_cast<float>(max_nits);
    space.hdr.max_fall = static_cast<float>(max_fall);  // 0 without a grade: unknown, not announced
  }
  return space;
}

bool peak_detection_needed(const pl_color_space& image, const pl_color_space& target,
                           bool graded_before_warp) {
  const float target_peak = target.hdr.max_luma;
  if (!(target_peak > 0.0F) || !std::isfinite(target_peak)) return true;
  if (graded_before_warp && target.transfer == PL_COLOR_TRC_PQ && pl_color_space_equal(&image, &target))
    return false;
  if (!pl_color_space_is_hdr(&image)) return true;  // libplacebo does not measure it anyway
  const float source_peak = std::max(image.hdr.max_cll, image.hdr.max_luma);
  return !(source_peak > 0.0F && std::isfinite(source_peak) && source_peak <= target_peak);
}

PeakSource peak_source(const RingFrame& frame) {
  // An instant copied from the nearest source (RingFrame::repeated) shows the right one from the middle of
  // the pair on: at a cut, the new shot starts there.
  const bool right = frame.repeated && 2 * frame.t_num >= frame.t_den;
  return {.epoch = frame.epoch, .id = right ? frame.right : frame.left};
}

bool PeakReads::waits(const PeakSource& source) {
  return std::exchange(last_, source) != source;
}

}  // namespace kirari::app::play
