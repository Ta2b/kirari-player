// The menu's advice, read in the chain of the Auto preset; the contract is in card_advice.h.
#include "app/play/ui/menu/card_advice.h"

#include <algorithm>
#include <format>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/menu/settings_pages.h"
#include "app/play/ui/menu/settings_panel.h"
#include "chain/plan/auto_config.h"

namespace kirari::app::play {

CardAdvice card_advice(const PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  const PlaySettings wanted = d.preset == Preset::Auto ? d : chosen_preset(d, Preset::Auto, choices);
  Machine machine = panel_machine(choices, wanted);
  const Tier tier = machine.tier;
  if (exporting) {
    machine.tier = std::max(tier, Tier::Fast);  // Economy leaves both stages out to keep up
    machine.calibrated.reset();
    machine.matrices = true;
    machine.display_hz = 0.0;
  }
  const auto ticked = [&](bool ChainSettings::* stage) {
    auto asked = static_cast<const ChainSettings&>(wanted);
    asked.*stage = true;
    const bool measured = machine.calibrated && covers(*machine.calibrated, asked);
    return std::pair(apply_preset(asked, machine, kTypicalSource), measured);
  };
  const auto [sharper, upscaling_measured] = ticked(&ChainSettings::auto_sharper);
  const auto [smoother, interpolation_measured] = ticked(&ChainSettings::auto_smoother);
  return {.tier = tier,
          .upscales = sharper.upscale,
          .model = sharper.model,
          .work_height = sharper.work_height,
          .interpolates = factor_of(smoother).num > factor_of(smoother).den,
          .rife_model = smoother.rife_model,
          .upscaling_measured = upscaling_measured,
          .interpolation_measured = interpolation_measured};
}

std::string model_advice(const CardAdvice& card) {
  if (!card.upscales) return i18n::tr("upscaling off");
  return card.model.empty() ? i18n::tr("the default model") : model_label(card.model);
}

std::string work_height_advice(const CardAdvice& card) {
  if (!card.upscales) return i18n::tr("upscaling off");
  if (card.work_height <= 0 || card.work_height >= kTypicalSource.height)
    return i18n::tr("the source, up to 1080p");
  return std::format("{}p", card.work_height);
}

std::string interpolation_level_advice(const CardAdvice& card) {
  return card.interpolates ? rife_label(card.rife_model) : i18n::tr("interpolation off");
}

std::string advice_line(const CardAdvice& card, Advised what) {
  const bool motion = what == Advised::InterpolationLevel;
  const std::string value = motion                        ? interpolation_level_advice(card)
                            : what == Advised::WorkHeight ? work_height_advice(card)
                                                          : model_advice(card);
  if (motion ? card.interpolation_measured : card.upscaling_measured)
    return i18n::tr_format("Recommended: {} (measured on this PC).", value);
  return i18n::tr_format("Recommended: {} (level {} of this card).", value, tier_label(card.tier));
}

}  // namespace kirari::app::play
