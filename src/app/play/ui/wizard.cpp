// The assistant's logic (wizard.h): the machine's screens, navigation, summary and written settings.
#include "app/play/ui/wizard.h"

#include <algorithm>
#include <optional>
#include <utility>

#include "app/play/i18n/system_language.h"
#include "app/play/session/tracks.h"
#include "chain/plan/auto_config.h"

namespace kirari::app::play {

namespace {

PictureTastes& tastes(Wizard& wizard) {
  return wizard;
}

}  // namespace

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
      return i18n::tr("Settings for this PC");
    case WizardStep::Result:
      return i18n::tr("Your settings");
  }
  return {};
}

std::vector<WizardStep> wizard_steps() {
  std::vector<WizardStep> steps;
  for (int i = 1; i <= kWizardSteps; ++i) steps.push_back(static_cast<WizardStep>(i));
  return steps;
}

Wizard begin_wizard(const WizardFacts& facts, int last_step_seen) {
  Wizard wizard;
  wizard.steps = wizard_steps();
  wizard.hdr_display = facts.hdr_display;
  wizard.steady_recommended = facts.steady_recommended;
  wizard.steadier = facts.steady_recommended;
  wizard.in_place = tastes(wizard);
  wizard.reduce_motion = system_reduced_motion();  // the desktop first; play.toml, if it exists, wins
  // The one after the last screen seen: the first screen of this machine whose rank exceeds last_step_seen.
  // The bench does not resume midway: an assistant closed during the bench comes back to the tastes screen.
  // Closed on the result, it comes back to the bench: the way chosen there (measure, estimate, by hand) and
  // its measure are not kept, the result would show what was not chosen.
  for (std::size_t i = 0; i < wizard.steps.size(); ++i) {
    if (static_cast<int>(wizard.steps[i]) > last_step_seen) {
      wizard.at = i;
      if ((wizard.steps[i] == WizardStep::Bench || wizard.steps[i] == WizardStep::Result) && i > 0)
        --wizard.at;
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
  // Leaving Welcome by "Customize" or "Next" walks the taste screens: the recommended way, taken before then
  // left by "Back", is forgotten.
  if (current(wizard) == WizardStep::Welcome) wizard.keep_recommended = false;
  if (current(wizard) == WizardStep::Picture) wizard.in_place = tastes(wizard);
  // "Next" on a screen passed then seen again through "Previous": it no longer counts as passed.
  std::erase(wizard.skipped, current(wizard));
  wizard.seen = std::max(wizard.seen, static_cast<int>(current(wizard)));
  if (!is_last(wizard)) ++wizard.at;
}
void previous(Wizard& wizard) {
  if (is_first(wizard)) return;
  if (current(wizard) == WizardStep::Picture)
    wizard.in_place = tastes(wizard);  // "Back" keeps the choices too
  --wizard.at;
  // The fitting screen is a choice, seen again on the way back. The taste screens "Keep the recommended
  // settings" skipped were never seen: back goes past them to Welcome, which offers them.
  if (!wizard.keep_recommended) return;
  while (!is_first(wizard) && current(wizard) != WizardStep::Bench && skipped(wizard, current(wizard)))
    --wizard.at;
}
void skip(Wizard& wizard) {
  const WizardStep step = current(wizard);
  if (step == WizardStep::Picture) tastes(wizard) = wizard.in_place;
  next(wizard);
  if (!skipped(wizard, step)) wizard.skipped.push_back(step);
}

namespace {

void go_to_bench(Wizard& wizard) {
  const auto bench = std::ranges::find(wizard.steps, WizardStep::Bench);
  wizard.at = bench != wizard.steps.end() ? static_cast<std::size_t>(bench - wizard.steps.begin())
                                          : wizard.steps.size() - 1;
}

}  // namespace

void keep_recommended(Wizard& wizard) {
  wizard.keep_recommended = true;
  wizard.steadier = wizard.steady_recommended;
  wizard.in_place.steadier = wizard.steadier;
  wizard.steady_declined = false;
  for (const WizardStep step : {WizardStep::Watching, WizardStep::Picture, WizardStep::Comfort}) {
    if (!skipped(wizard, step)) wizard.skipped.push_back(step);
  }
  // Straight to the bench, with every stage: the recommended settings are the ones this card holds, the
  // stabilization the same as the picture screen and the menu recommend.
  go_to_bench(wizard);
  wizard.seen = std::max(wizard.seen, static_cast<int>(WizardStep::Comfort));
}

void take_estimate(Wizard& wizard) {
  wizard.by_hand = false;
  skip(wizard);
}
void set_by_hand(Wizard& wizard) {
  wizard.by_hand = true;
  skip(wizard);
}
void measure_without_steady(Wizard& wizard) {
  wizard.steadier = false;
  wizard.in_place.steadier = false;
  wizard.steady_declined = true;
  go_to_bench(wizard);
}

std::string progress_text(const Wizard& wizard) {
  return i18n::tr_format("Step {} of {}: {}", wizard.at + 1, wizard.steps.size(), title(current(wizard)));
}

CalibrationWish calibration_wish(const Wizard& wizard) {
  if (wizard.keep_recommended) return {};
  return CalibrationWish{.span = wizard.sharper, .rife = wizard.smoother};
}

bool bench_wanted(const Wizard& wizard) {
  const CalibrationWish wish = calibration_wish(wizard);
  return wish.span || wish.rife;
}

namespace {

void watching_summary(const Wizard& wizard, std::vector<std::string>& out) {
  if (wizard.keep_recommended) return;  // nothing chosen: the settings in place stay, silently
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
    std::string_view mode = i18n::tr("ask before installing");
    if (wizard.update_mode == UpdateMode::Auto) mode = i18n::tr("installed automatically");
    if (wizard.update_mode == UpdateMode::Never) mode = i18n::tr("never");
    out.push_back(i18n::tr_format("Updates: {} (General > Application)", mode));
    if (make_default_requested(wizard))
      out.push_back(i18n::tr("Default video player: asked at the end of the wizard (General > Application)"));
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
  // The tier estimated for the card (gpu_tier.h), or the chain the bench calibrated: Auto takes it when the
  // video opens.
  settings.preset = Preset::Auto;
  // The stages Auto plays and measures.
  const CalibrationWish wish = calibration_wish(wizard);
  settings.auto_sharper = wish.span;
  settings.auto_smoother = wish.rife;
  if (!wizard.interface_language.empty()) settings.language = wizard.interface_language;
  if (!skipped(wizard, WizardStep::Watching)) {
    settings.own_language = wizard.own_language;
    settings.language_version = wizard.language_version;
    settings.language_presets = wizard.language_presets;
    settings.skip_button = wizard.skip_offer;
    // One box for two services: left as the settings have it, it keeps the one refused in the menu.
    if (wizard.online_themes != (settings.online_themes || settings.animethemes)) {
      settings.online_themes = wizard.online_themes;
      settings.animethemes = wizard.online_themes;
    }
    settings.autoplay_next = wizard.autoplay_next;
  }
  // A notch already chosen in the menu stays; when checked, stability starts from the Normal notch. "Keep the
  // recommended settings" sets it too, to the recommendation, and the bench measures with it.
  if (!skipped(wizard, WizardStep::Picture) || wizard.keep_recommended) {
    if (!wizard.steadier)
      settings.temporal_fix = TemporalFix::Off;
    else if (settings.temporal_fix == TemporalFix::Off)
      settings.temporal_fix = TemporalFix::Normal;
  } else if (wizard.steady_declined) {
    settings.temporal_fix = TemporalFix::Off;
  }
  if (!skipped(wizard, WizardStep::Picture)) {
    if (wizard.hdr_display) settings.grade = wizard.hdr;
    settings.natural_lines = wizard.natural_lines;
  }
  if (!skipped(wizard, WizardStep::Comfort)) {
    settings.theme = wizard.theme;
    settings.accent = wizard.accent;
    settings.reduce_motion = wizard.reduce_motion;
    settings.update_mode = wizard.update_mode;
  }
  return settings;
}

PlaySettings wizard_progress_settings(const Wizard& wizard, PlaySettings settings) {
  const Preset kept = settings.preset;
  settings = wizard_play_settings(wizard, std::move(settings));
  settings.preset = kept;
  return settings;
}

bool profile_followed(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                      const PlaySettings& wanted) {
  if (!measured) return false;
  const std::optional<CalibratedChain> followed = followed_chain(*measured, host);
  return followed && covers(*followed, wanted);
}

bool profile_kept(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                  const PlaySettings& wanted) {
  return measured && profile_followed(measured, host, wanted) &&
         !stability_differs(*measured, wanted.temporal_fix != TemporalFix::Off, wanted.temporal_fix_full) &&
         !kernel_check_differs(*measured, wanted.kernel_check, host.on_cuda) &&
         !precision_differs(*measured, wanted.fast_precision, host.on_cuda);
}

PlaySettings settings_by_hand(PlaySettings settings, const Machine& machine) {
  // The source is not known yet: the chain is this display's; each opening still applies the source's rules
  // (source_fit.h, chain_work_size).
  settings.preset = Preset::Auto;
  const ChainSettings chain = apply_preset(settings, machine, core::SourceInfo{});
  settings = with_chain(std::move(settings), chain);
  settings.preset = Preset::Custom;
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
  wizard.sharper = saved.auto_sharper;
  wizard.smoother = saved.auto_smoother;
  wizard.hdr = saved.grade;
  wizard.natural_lines = saved.natural_lines;
  wizard.in_place = tastes(wizard);
  wizard.theme = saved.theme;
  wizard.accent = saved.accent;
  wizard.reduce_motion = saved.reduce_motion;
}

}  // namespace kirari::app::play
