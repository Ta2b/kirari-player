// The outputs the grade before the warp graded for (graded_outputs.h).
#include "app/play/screen/graded_outputs.h"

namespace kirari::app::play {

std::uint32_t GradedOutputs::publish(const pl_color_space& output) {
  const Kept& last = kept_[last_ % kKept];
  if (last_ != 0 && pl_color_space_equal(&last.color, &output)) return last_;
  last_ = last_ == UINT32_MAX ? 1 : last_ + 1;
  kept_[last_ % kKept] = Kept{.serial = last_, .color = output};
  return last_;
}

pl_color_space GradedOutputs::color_of(std::uint32_t serial, const pl_color_space& current) const {
  const Kept& kept = kept_[serial % kKept];
  return serial != 0 && kept.serial == serial ? kept.color : current;
}

}  // namespace kirari::app::play
