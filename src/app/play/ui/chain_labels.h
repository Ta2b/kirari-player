// The chain's texts for the interface: labels of the presets, priorities and levels, the tier summaries and
// the written factor. The plan (src/chain/plan) only keeps their keys, without translation.
#pragma once

#include <string>
#include <string_view>

#include "chain/plan/auto_config.h"
#include "chain/plan/chain_settings.h"
#include "chain/plan/factor.h"
#include "chain/plan/gpu_tier.h"

namespace kirari::app::play {

// "Auto", "Economy", "Fast", "Normal", "Quality", "Ultra", "Custom".
std::string_view label(Preset preset);
// The menu's names: "Economy", "Fast", "Normal", "Quality", "Ultra", those of the values. The files keep the
// integer (0 to 4), unchanged.
std::string_view tier_label(Tier tier);
// What the slice's Auto preset sets, in one sentence (the assistant's Ready screen).
std::string_view tier_summary(Tier tier);
// "×3", "×1.5".
std::string factor_text(Factor factor);

}  // namespace kirari::app::play
