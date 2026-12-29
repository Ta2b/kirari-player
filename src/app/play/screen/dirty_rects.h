// The regions of the screen a pass has to touch: a few rectangles, those that touch merged.
#pragma once

#include <cstddef>
#include <vector>

#include <libplacebo/common.h>

namespace kirari::app::play {

inline constexpr std::size_t kMaxDirtyRects = 8;
void add_dirty_rect(std::vector<pl_rect2d>& rects, pl_rect2d added);

}  // namespace kirari::app::play
