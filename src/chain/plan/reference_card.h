// The measurement machine's card, the RTX 4070 Ti: two paths tuned and measured on it alone are turned on
// there by default, without an option or a menu checkbox (docs/engines.md, "Paths reserved for the reference
// card"). The other cards, RTX 40 included, do not have them: nobody measured them there.
//
// - the cubic RIFE 4K warp on grouped RGB sources (gpu::kTrialPackedWarp), +127 MB of video memory;
// - the GMFSS splats written directly into the input of the native GridNet (gpu::kTrialGmfssDirectSplats).
//
// The NVIDIA backend also guards them by sm 8.9 and their measured sizes.
#pragma once

#include <string_view>

namespace kirari::app::play {

inline constexpr std::string_view kReferenceCard = "NVIDIA GeForce RTX 4070 Ti";

// The name as Vulkan and CUDA give it; a 4070 Ti SUPER (another chip, 16 GB) is not one.
constexpr bool reference_card(std::string_view gpu_name) {
  return gpu_name == kReferenceCard;
}

}  // namespace kirari::app::play
