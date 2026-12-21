// The measurement machine's card, the RTX 4070 Ti: two paths tuned and measured on it alone are turned on
// there by default, without an option or a menu checkbox (docs/engines.md, "Paths reserved for the reference
// card"). The other cards, RTX 40 included, do not have them: nobody measured them there.
//
// - the cubic RIFE 4K warp on grouped RGB sources (gpu::kTrialPackedWarp), +127 MB of video memory;
// - the GMFSS splats written directly into the input of the native GridNet (gpu::kTrialGmfssDirectSplats).
//
// The NVIDIA backend also guards them by the card's traits (gpu/nvidia/card_rules.h, tuned_card: sm 8.9 and
// 60 SMs) and their measured sizes. Each one has its line in the trial registry
// (app/play/player/trial_options.h, kTrialReservedPaths: packed_warp, gmfss_direct_splats).
#pragma once

#include <cstdint>
#include <string_view>

#include "gpu/gmfss_trials.h"
#include "gpu/rife_trials.h"

namespace kirari::app::play {

inline constexpr std::string_view kReferenceCard = "NVIDIA GeForce RTX 4070 Ti";

// The name as Vulkan and CUDA give it; a 4070 Ti SUPER (another chip, 16 GB) is not one.
constexpr bool reference_card(std::string_view gpu_name) {
  return gpu_name == kReferenceCard;
}

// The bits of gpu::BackendInit::trials that only the reference card receives: the compact warp under RIFE
// from ×3 on, the direct splats. Another card receives none.
constexpr std::uint32_t reference_card_trials(bool reference, bool rife, int order_factor) {
  if (!reference) return 0U;
  return (rife && order_factor >= 3 ? gpu::kTrialPackedWarp : 0U) | gpu::kTrialGmfssDirectSplats;
}

}  // namespace kirari::app::play
