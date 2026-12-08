// La logique de l'assistant (wizard.h) : écrans de la machine, navigation, résumé et réglages écrits.
#include "app/play/ui/wizard.h"

#include <algorithm>

#include "app/play/i18n/system_language.h"
#include "app/play/session/tracks.h"
#include "chain/plan/auto_config.h"

namespace kirari::app::play {

std::string_view title(WizardStep step) {
  switch (step) {
    case WizardStep::Welcome:
      return i18n::tr("Welcome");
    case WizardStep::Watching:
      return i18n::tr("What you watch");
    case WizardStep::Picture:
      return i18n::tr("Your picture");
    case WizardStep::Comfort:
      return i18n::tr("Finishing touches");
    case WizardStep::Bench:
      return i18n::tr("Measuring your card");
    case WizardStep::Result:
      return i18n::tr("Your settings");
  }
  return {};
}

std::vector<WizardStep> wizard_steps(const WizardFacts& /*facts*/) {
  std::vector<WizardStep> steps;
  for (int i = 1; i <= kWizardSteps; ++i) steps.push_back(static_cast<WizardStep>(i));
  return steps;
}

Wizard begin_wizard(const WizardFacts& facts, int last_step_seen) {
  Wizard wizard;
  wizard.steps = wizard_steps(facts);
  wizard.hdr_display = facts.hdr_display;
  wizard.reduce_motion = system_reduced_motion();  // le bureau d'abord ; play.toml, s'il existe, l'emporte
  // Le suivant du dernier écran vu : le premier écran de cette machine dont le rang dépasse last_step_seen.
  // Le banc ne se reprend pas en route : un assistant fermé pendant le banc revient aux goûts.
  for (std::size_t i = 0; i < wizard.steps.size(); ++i) {
    if (static_cast<int>(wizard.steps[i]) > last_step_seen) {
      wizard.at = i;
      if (wizard.steps[i] == WizardStep::Bench && i > 0) --wizard.at;
      return wizard;
    }
  }
  wizard.at = wizard.steps.size() - 1;
  return wizard;
}

WizardStep current(const Wizard& wizard) {
  return wizard.steps[wizard.at];
}
bool is_first(const Wizard& wizard) {
  return wizard.at == 0;
}
bool is_last(const Wizard& wizard) {
  return wizard.at + 1 == wizard.steps.size();
}
bool skipped(const Wizard& wizard, WizardStep step) {
  return std::ranges::find(wizard.skipped, step) != wizard.skipped.end();
}
void next(Wizard& wizard) {
  // « Suivant » sur un écran passé puis revu par « Précédent » : il ne compte plus comme passé (P3.16).
  std::erase(wizard.skipped, current(wizard));
  wizard.seen = std::max(wizard.seen, static_cast<int>(current(wizard)));
  if (!is_last(wizard)) ++wizard.at;
}
void previous(Wizard& wizard) {
  if (is_first(wizard)) return;
  --wizard.at;
  // Le banc ne se revoit pas en reculant : il se relance depuis les goûts.
  if (current(wizard) == WizardStep::Bench && !is_first(wizard)) --wizard.at;
}
void skip(Wizard& wizard) {
  const WizardStep step = current(wizard);
  next(wizard);
  if (!skipped(wizard, step)) wizard.skipped.push_back(step);
}

void keep_recommended(Wizard& wizard) {
  wizard.keep_recommended = true;
  for (const WizardStep step :
       {WizardStep::Watching, WizardStep::Picture, WizardStep::Comfort, WizardStep::Bench}) {
    if (!skipped(wizard, step)) wizard.skipped.push_back(step);
  }
  wizard.seen = std::max(wizard.seen, static_cast<int>(WizardStep::Bench));
  wizard.at = wizard.steps.size() - 1;
}

std::string progress_text(const Wizard& wizard) {
  return i18n::tr_format("Step {} of {}: {}", wizard.at + 1, wizard.steps.size(), title(current(wizard)));
}

CalibrationWish calibration_wish(const Wizard& wizard) {
  if (skipped(wizard, WizardStep::Picture)) return {};
  return CalibrationWish{.span = wizard.sharper, .rife = wizard.smoother};
}

bool bench_wanted(const Wizard& wizard) {
  const CalibrationWish wish = calibration_wish(wizard);
  return !wizard.keep_recommended && (wish.span || wish.rife);
}

namespace {

void watching_summary(const Wizard& wizard, std::vector<std::string>& out) {
  if (wizard.keep_recommended) return;  // rien de choisi : les réglages en place restent, sans le dire
  if (skipped(wizard, WizardStep::Watching)) {
    out.push_back(i18n::tr("Languages: skipped (Languages > Languages)"));
    return;
  }
  if (wizard.language_version == LanguageVersion::Dubbed)
    out.push_back(
        i18n::tr_format("Languages: {}, dubbed (Languages > Languages)", language_name(wizard.own_language)));
  else if (wizard.language_version == LanguageVersion::Original)
    out.push_back(i18n::tr_format("Languages: {}, original version with subtitles (Languages > Languages)",
                                  language_name(wizard.own_language)));
  else
    out.push_back(i18n::tr("Languages: chosen track by track (Languages > Languages)"));
  if (wizard.skip_offer)
    out.push_back(
        wizard.online_themes
            ? i18n::tr("Opening and ending: offered, found online too (General > Online)")
            : i18n::tr("Opening and ending: offered, found on this computer (General > Application)"));
}

}  // namespace

std::vector<std::string> wizard_summary(const Wizard& wizard) {
  std::vector<std::string> out;
  watching_summary(wizard, out);
  if (!skipped(wizard, WizardStep::Comfort)) {
    std::string_view mode = i18n::tr("notify me");
    if (wizard.update_mode == UpdateMode::Never) mode = i18n::tr("never");
    out.push_back(i18n::tr_format("Updates: {} (General > Application)", mode));
    if (make_default_requested(wizard))
      out.push_back(
          i18n::tr("Default video player: asked at the end of the assistant (General > Application)"));
  }
  return out;
}

bool make_default_requested(const Wizard& wizard) {
  return wizard.make_default && !skipped(wizard, WizardStep::Comfort);
}

core::Settings wizard_settings(core::Settings settings) {
  settings.first_run_done = true;
  settings.first_run_step = kWizardSteps;
  return settings;
}

PlaySettings wizard_play_settings(const Wizard& wizard, PlaySettings settings) {
  // Le niveau estimé pour la carte (gpu_tier.h), ou la chaîne que le banc a calibrée : Auto la prend à
  // l'ouverture de la vidéo.
  settings.preset = Preset::Auto;
  if (!wizard.interface_language.empty()) settings.language = wizard.interface_language;
  if (!skipped(wizard, WizardStep::Watching)) {
    settings.own_language = wizard.own_language;
    settings.language_version = wizard.language_version;
    settings.language_presets = wizard.language_presets;
    settings.skip_button = wizard.skip_offer;
    settings.online_themes = wizard.online_themes;
    settings.animethemes = wizard.online_themes;
    settings.autoplay_next = wizard.autoplay_next;
  }
  if (!skipped(wizard, WizardStep::Picture)) {
    // Un cran déjà choisi dans le menu reste ; cochée, la stabilité part du cran Normal.
    if (!wizard.steadier)
      settings.temporal_fix = TemporalFix::Off;
    else if (settings.temporal_fix == TemporalFix::Off)
      settings.temporal_fix = TemporalFix::Normal;
    if (wizard.hdr_display) settings.grade = wizard.hdr;
    settings.natural_lines = wizard.natural_lines;
  }
  if (!skipped(wizard, WizardStep::Comfort)) {
    settings.accent = wizard.accent;
    settings.reduce_motion = wizard.reduce_motion;
    settings.update_mode = wizard.update_mode;
  }
  return settings;
}

void resume_choices(Wizard& wizard, const PlaySettings& saved) {
  wizard.interface_language = saved.language;
  wizard.update_mode = saved.update_mode;
  wizard.own_language = saved.own_language;
  wizard.language_version = saved.language_version;
  wizard.language_presets = saved.language_presets;
  wizard.advanced_languages = saved.language_version == LanguageVersion::Custom;
  wizard.skip_offer = saved.skip_button;
  wizard.online_themes = saved.online_themes || saved.animethemes;
  wizard.autoplay_next = saved.autoplay_next;
  wizard.steadier = saved.temporal_fix != TemporalFix::Off;
  wizard.hdr = saved.grade;
  wizard.natural_lines = saved.natural_lines;
  wizard.accent = saved.accent;
  wizard.reduce_motion = saved.reduce_motion;
}

}  // namespace kirari::app::play
