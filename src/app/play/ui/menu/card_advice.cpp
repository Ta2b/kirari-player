// The tooltips' advice according to the card; the contract is in card_advice.h.
#include "app/play/ui/menu/card_advice.h"

#include <algorithm>
#include <format>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/calibration_run.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/menu/settings_pages.h"
#include "app/play/ui/menu/settings_panel.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/interp_retired.h"
#include "chain/plan/model_choice.h"

namespace kirari::app::play {

bool CardAdvice::upscales() const {
  return measured && measured->tried_span ? measured->span : tier != Tier::Economy;
}

bool CardAdvice::interpolates() const {
  return measured && measured->tried_rife ? measured->rife : tier != Tier::Economy;
}

CardAdvice card_advice(const SettingsChoices& choices) {
  std::optional<CalibratedChain> measured;
  if (choices.profile) measured = auto_follows(choices, calibrated_profile(PlaySettings{}, *choices.profile));
  return {.tier = static_cast<Tier>(std::clamp(choices.machine_tier, 0, kTierCount - 1)),
          .tensor_cores = choices.tensor_cores,
          .display_height = choices.display_height,
          .slow_networks = choices.slow_networks,
          .measured = std::move(measured)};
}

std::string advice_line(const SettingsChoices& choices, Advised what) {
  const CardAdvice card = card_advice(choices);
  const bool motion = what == Advised::InterpolationLevel;
  const std::string value = motion                        ? interpolation_level_advice(card)
                            : what == Advised::WorkHeight ? work_height_advice(card)
                                                          : model_advice(card);
  if (card.measured && (motion ? card.measured->tried_rife : card.measured->tried_span))
    return i18n::tr_format("Recommended: {} (measured on this PC).", value);
  return i18n::tr_format("Recommended: {} (level {} of this card).", value, tier_label(card.tier));
}

std::string model_advice(const CardAdvice& card) {
  if (!card.upscales()) return i18n::tr("upscaling off");
  if (card.measured && card.measured->span)
    return card.measured->span_model.empty() ? i18n::tr("the default model")
                                             : model_label(card.measured->span_model);
  if (card.slow_networks) return model_label(std::string(kLightestSpanModel));
  if (card.tier == Tier::Quality || card.tier == Tier::Ultra)
    return model_label(std::string(kQualitySpanModel));
  return i18n::tr("the default model");
}

std::string work_height_advice(const CardAdvice& card) {
  if (!card.upscales()) return i18n::tr("upscaling off");
  if (card.measured && card.measured->span && card.measured->height > 0)
    return std::format("{}p", card.measured->height);
  switch (card.tier) {
    case Tier::Economy:
    case Tier::Fast:
    case Tier::Normal:
      return std::format("{}p", level_work_height(card.tier, card.display_height));
    case Tier::Quality:
    case Tier::Ultra:
      return i18n::tr("the source, up to 1080p");
  }
  return i18n::tr("the source, up to 1080p");
}

std::string_view advised_rife_model(const CardAdvice& card) {
  if (!card.measured || !card.measured->rife) return level_rife_model(card.tier);
  return card.measured->rife_model.empty() ? kLightRifeModel : nearest_rife_model(card.measured->rife_model);
}

std::string interpolation_level_advice(const CardAdvice& card) {
  if (!card.interpolates()) return i18n::tr("interpolation off");
  return rife_label(std::string(advised_rife_model(card)));
}

}  // namespace kirari::app::play
