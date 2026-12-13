// Les conseils des infobulles selon la carte ; le contrat est dans card_advice.h.
#include "app/play/ui/menu/card_advice.h"

#include <algorithm>
#include <format>

#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/menu/settings_panel.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/model_choice.h"

namespace kirari::app::play {

CardAdvice card_advice(const SettingsChoices& choices) {
  return {.tier = static_cast<Tier>(std::clamp(choices.machine_tier, 0, kTierCount - 1)),
          .tensor_cores = choices.tensor_cores,
          .display_height = choices.display_height,
          .slow_networks = choices.slow_networks};
}

std::string recommended_for(const CardAdvice& card, std::string_view value) {
  return i18n::tr_format("Recommended: {} (level {} of this card).", value, tier_label(card.tier));
}

std::string advice_line(const SettingsChoices& choices, std::string (*value)(const CardAdvice&)) {
  const CardAdvice card = card_advice(choices);
  return recommended_for(card, value(card));
}

std::string model_advice(const CardAdvice& card) {
  if (card.tier == Tier::Economy) return i18n::tr("upscaling off");
  if (card.slow_networks) return model_label(std::string(kLightestSpanModel));
  if (card.tier == Tier::Quality || card.tier == Tier::Ultra)
    return model_label(std::string(kQualitySpanModel));
  return i18n::tr("the default model");
}

std::string work_height_advice(const CardAdvice& card) {
  switch (card.tier) {
    case Tier::Economy:
      return i18n::tr("upscaling off");
    case Tier::Fast:
    case Tier::Normal:
      return std::format("{}p", level_work_height(card.tier, card.display_height));
    case Tier::Quality:
    case Tier::Ultra:
      return i18n::tr("the source, up to 1080p");
  }
  return i18n::tr("the source, up to 1080p");
}

std::string interpolation_level_advice(const CardAdvice& card) {
  switch (card.tier) {
    case Tier::Economy:
      return i18n::tr("interpolation off");
    case Tier::Fast:
    case Tier::Normal:
      return "RIFE 4.22 lite";
    case Tier::Quality:
    case Tier::Ultra:
      return "RIFE 4.25";
  }
  return "RIFE 4.22 lite";
}

}  // namespace kirari::app::play
