// The menu's advice, read in the chain of the Auto preset; the contract is in card_advice.h.
#include "app/play/ui/menu/card_advice.h"

#include <algorithm>
#include <format>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/menu/settings_pages.h"
#include "app/play/ui/menu/settings_panel.h"
#include "chain/plan/auto_config.h"

namespace kirari::app::play {

namespace {

bool interpolating(const ChainSettings& chain) {
  return factor_of(chain).num > factor_of(chain).den;
}

bool same_value(const ChainSettings& a, const ChainSettings& b, Advised what) {
  if (what == Advised::InterpolationLevel)
    return interpolating(a) == interpolating(b) && (!interpolating(a) || a.rife_model == b.rife_model);
  if (!a.upscale || !b.upscale) return a.upscale == b.upscale;
  return what == Advised::Model ? a.model == b.model : a.work_height == b.work_height;
}

// plays: what Auto gives with asked on this machine. by_level: the machine whose level alone would answer.
AdviceReason reason_of(const ChainSettings& plays, const ChainSettings& asked, const Machine& machine,
                       const Machine& by_level, Advised what) {
  if (what == Advised::InterpolationLevel && !display_shows_motion(machine.display_hz, kTypicalSource.fps))
    return AdviceReason::Display;
  if (machine.calibrated && covers(*machine.calibrated, asked)) return AdviceReason::Measured;
  if (same_value(plays, apply_preset(asked, by_level, kTypicalSource), what)) return AdviceReason::CardLevel;
  if (!machine.calibrated) return AdviceReason::Unstated;
  // The estimate of a chain the calibration did not measure keeps the bounds it proved (auto_config.cpp:
  // bounded_estimate): measured when the value is the one of the chain it did measure.
  const CalibratedChain& profile = *machine.calibrated;
  ChainSettings measured = asked;
  measured.auto_sharper = profile.tried_span;
  measured.auto_smoother = profile.tried_rife;
  return same_value(plays, apply_preset(measured, machine, kTypicalSource), what) ? AdviceReason::Measured
                                                                                  : AdviceReason::Unstated;
}

}  // namespace

CardAdvice card_advice(const PlaySettings& d, const SettingsChoices& choices, bool exporting) {
  const PlaySettings wanted = d.preset == Preset::Auto ? d : chosen_preset(d, Preset::Auto, choices);
  Machine machine = panel_machine(choices, wanted);
  if (exporting) {
    machine.calibrated.reset();
    machine.matrices = true;
    machine.display_hz = 0.0;
  }
  Machine by_level = machine;
  by_level.calibrated.reset();
  by_level.explored_work_height = 0;  // kirari bench raised them above the level
  by_level.explored_rife_model.clear();
  if (exporting) machine.tier = std::max(machine.tier, Tier::Fast);  // Economy leaves both stages out

  ChainSettings asked = static_cast<const ChainSettings&>(wanted);
  asked.auto_sharper = true;
  const ChainSettings sharper = apply_preset(asked, machine, kTypicalSource);
  const auto upscaling = [&](Advised what) { return reason_of(sharper, asked, machine, by_level, what); };
  CardAdvice card{.tier = by_level.tier,
                  .upscales = sharper.upscale,
                  .model = sharper.model,
                  .work_height = sharper.work_height,
                  .reasons = {upscaling(Advised::Model), upscaling(Advised::WorkHeight)}};

  asked.auto_sharper = wanted.auto_sharper;
  asked.auto_smoother = true;
  const ChainSettings smoother = apply_preset(asked, machine, kTypicalSource);
  card.interpolates = interpolating(smoother);
  card.rife_model = smoother.rife_model;
  card.reasons[static_cast<std::size_t>(Advised::InterpolationLevel)] =
      reason_of(smoother, asked, machine, by_level, Advised::InterpolationLevel);
  return card;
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
  const std::string value = what == Advised::InterpolationLevel ? interpolation_level_advice(card)
                            : what == Advised::WorkHeight       ? work_height_advice(card)
                                                                : model_advice(card);
  switch (card.reasons.at(static_cast<std::size_t>(what))) {
    case AdviceReason::Unstated:
      break;
    case AdviceReason::CardLevel:
      return i18n::tr_format("Recommended: {} (level {} of this card).", value, tier_label(card.tier));
    case AdviceReason::Measured:
      return i18n::tr_format("Recommended: {} (measured on this PC).", value);
    case AdviceReason::Display:
      return i18n::tr_format("Recommended: {} (this display shows no frame in between).", value);
  }
  return i18n::tr_format("Recommended: {}", value);
}

}  // namespace kirari::app::play
