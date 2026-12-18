// The tooltips' recommendations according to the card: the machine's tier (gpu_tier.h), ranked by power for
// kirari (docs/engines.md). A 4070 Ti and a 1080 Ti do not receive the same advice.
#pragma once

#include <string>
#include <string_view>

#include "chain/plan/gpu_tier.h"

namespace kirari::app::play {

struct SettingsChoices;

struct CardAdvice {
  Tier tier = Tier::Normal;
  bool tensor_cores = false;   // an NVIDIA RTX: GMFSS and CUDA
  int display_height = 0;      // 0: unknown screen
  bool slow_networks = false;  // without matrix units: the Auto takes ArtCNN C4F16 (SettingsChoices)
};
CardAdvice card_advice(const SettingsChoices& choices);

// "Recommended: {value} (level Fast of this card).", the end of a tooltip (split_tip).
std::string recommended_for(const CardAdvice& card, std::string_view value);

// The advised values, as the tier's Auto preset sets them (auto_config.cpp).
std::string model_advice(const CardAdvice& card);        // the tier's model
std::string work_height_advice(const CardAdvice& card);  // the Auto's on this screen, or the source's
std::string interpolation_level_advice(const CardAdvice& card);

// The recommendation sentence of an advised value for choices' card.
std::string advice_line(const SettingsChoices& choices, std::string (*value)(const CardAdvice&));

}  // namespace kirari::app::play
