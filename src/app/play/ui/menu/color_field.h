// The colour field of the menu: a sample of the colour, which opens the usual ones and a picker.
#pragma once

#include <cstdint>
#include <span>

#include "app/play/ui/menu/panel_controls.h"

namespace kirari::app::play {

// color: 0xRRGGBB; usual: the ones offered above the picker. In bold away from reference, reset on right
// click, greyed with its reason (tip.unavailable). True when the colour changed.
bool color_field(const char* label, std::uint32_t& color, std::uint32_t reference,
                 std::span<const std::uint32_t> usual, const panel::Tip& tip);

}  // namespace kirari::app::play
