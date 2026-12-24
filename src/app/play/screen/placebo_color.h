// A source's color as libplacebo describes it: primaries, transfer and, for an HDR source, its mastering
// display. Pure.
#pragma once

#include <libplacebo/colorspace.h>

#include "core/frame.h"

namespace kirari::app::play {

pl_color_space color_space_of(const ColorInfo& color);

}  // namespace kirari::app::play
