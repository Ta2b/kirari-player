// Whether libplacebo's HDR peak detection runs (placebo_peak.h).
#include "app/play/screen/placebo_peak.h"

#include <algorithm>
#include <cmath>

namespace kirari::app::play {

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

}  // namespace kirari::app::play
