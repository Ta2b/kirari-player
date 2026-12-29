// The first-run assistant: six screens, tastes first, then how to fit this PC (calibrate it, take the card's
// estimate, or set it oneself) and the result explained. The engine picks itself (CUDA on a card that takes
// it, Vulkan elsewhere). Here the logic, without drawing: which screens, in which order, what was chosen or
// skipped, the summary and what applies at the end. The drawing is in first_run_wizard.cpp and
// wizard_screens.cpp, the calibration in calibration_run.h.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/bench/machine_calibration.h"
#include "app/play/settings/settings.h"
#include "core/settings.h"

namespace kirari::app::play {

struct Machine;  // auto_config.h

// In the assistant's order. The value is first_run_step's (1 to 6); a higher value from an earlier version
// resumes at the last screen.
enum class WizardStep : std::uint8_t {
  Welcome = 1,  // interface language, what is detected; customize or keep the recommended
  Watching,     // version and subtitles, openings and endings, next episode
  Picture,      // stages as tastes: sharpness, smoothness, stability, HDR
  Comfort,      // optional: accent, animations, updates, default player
  Bench,        // fitting this PC: the calibration (bounded by the tastes), the estimate, or by hand
  Result,       // what is kept or removed, and why
};
inline constexpr int kWizardSteps = 6;

std::string_view title(WizardStep step);

// What the machine allows or shows.
struct WizardFacts {
  bool hdr_display = false;  // the screen is in HDR: "HDR colours" is offered
  // CUDA on an RTX card: stabilization is recommended there only, as the menu says; without CUDA it runs
  // unfused and costs much more.
  bool steady_recommended = false;
};

// The assistant's screens, in order: the same on every machine.
std::vector<WizardStep> wizard_steps();

// The boxes of the picture screen: tastes, not models or notches.
struct PictureTastes {
  bool sharper = true;         // upscaling (SPAN, or Anime4K on a small card)
  bool natural_lines = false;  // AnimeJaNai's line drawing: natural, or Sharp1 (the default)
  bool smoother = true;        // interpolation up to the screen's refresh rate
  bool steadier = false;       // TemporalFix
  bool hdr = true;             // anime HDR grade, when the screen is in HDR
};

// The assistant's state: the current screen, what is chosen, what is skipped.
struct Wizard : PictureTastes {
  // The boxes as they were before the visit of the picture screen: "Skip" gives them back.
  PictureTastes in_place;
  std::vector<WizardStep> steps;
  std::size_t at = 0;
  std::vector<WizardStep> skipped;
  int seen = 0;                     // the furthest reached (WizardStep rank), to resume midway
  bool hdr_display = false;         // WizardFacts::hdr_display: "HDR colours" is only written if it is shown
  bool steady_recommended = false;  // WizardFacts::steady_recommended: "Steadier picture" starts from it
  // Welcome.
  std::string interface_language;  // "system", "en" or "fr"; empty: play.toml's, unchanged
  bool keep_recommended = false;   // "Keep the recommended settings": the tastes skipped, the bench kept
  // What you watch. The language choice (system_language.h): its language (the system's by default), the
  // version, and the track preferences that follow from it; advanced_languages shows them one by one.
  std::string own_language = std::string(system_language());
  LanguageVersion language_version = LanguageVersion::Original;
  std::vector<media::LanguagePreset> language_presets = default_language_presets();
  bool advanced_languages = false;
  bool skip_offer = true;      // offer to skip the opening and the ending
  bool online_themes = false;  // complete with AniSkip and AnimeThemes (the title goes over the network)
  bool autoplay_next = true;   // the next episode at the end
  // "Measure without stabilization" pressed on the result: it holds even when the picture screen, which
  // otherwise decides, was skipped.
  bool steady_declined = false;
  // Fitting this PC: "I'll set it myself" (Custom settings that Kirari never changes by itself); otherwise
  // Auto, calibrated or estimated.
  bool by_hand = false;
  // Comfort.
  UiTheme theme = UiTheme::Classic;
  AccentColor accent = AccentColor::Theme;
  bool reduce_motion = false;
  UpdateMode update_mode = UpdateMode::Ask;
  bool make_default = false;  // default video player, asked at the end
};

bool skipped(const Wizard& wizard, WizardStep step);
// Is the default player asked for? Not if the screen that offers it was skipped.
bool make_default_requested(const Wizard& wizard);

// Resumes at the screen noted in first_run_step (the one after the last seen), without going past the result.
Wizard begin_wizard(const WizardFacts& facts, int last_step_seen);

WizardStep current(const Wizard& wizard);
bool is_first(const Wizard& wizard);
bool is_last(const Wizard& wizard);
void next(Wizard& wizard);      // Next
void previous(Wizard& wizard);  // Back
void skip(Wizard& wizard);      // Skip: the screen is noted as skipped, moving on
// "Keep the recommended settings": the taste screens are skipped, straight to the bench with every stage and
// the stabilization recommended for this card.
void keep_recommended(Wizard& wizard);
// The fitting screen's ways besides the calibration, which then moves on: "Use the estimated settings" (Auto
// without a measure) and "I'll set it myself".
void take_estimate(Wizard& wizard);
void set_by_hand(Wizard& wizard);
// "Measure without stabilization", on the result: back to the bench, which measures without it, even when the
// picture screen was skipped.
void measure_without_steady(Wizard& wizard);
// "Step 3 of 6": the rank among this machine's screens.
std::string progress_text(const Wizard& wizard);

// The stages the bench tries: the ones the tastes keep, every one with "Keep the recommended settings".
CalibrationWish calibration_wish(const Wizard& wizard);
// Does the bench have anything to measure? Neither sharpness nor smoothness: nothing.
bool bench_wanted(const Wizard& wizard);

// The final summary: one line per choice made or skipped, with where to change it.
std::vector<std::string> wizard_summary(const Wizard& wizard);

// What the end writes: the last screen seen.
core::Settings wizard_settings(core::Settings settings);
// The chosen playback settings: languages, openings and endings, picture tastes, comfort, and the Auto preset
// (the estimated tier, or the calibrated chain calibration_run then applies). A skipped screen overwrites
// nothing, except "Measure without stabilization", asked on the result, and "Keep the recommended settings",
// which plays every stage, as its bench measures them; an unticked stage stays off in Auto (auto_sharper,
// auto_smoother).
PlaySettings wizard_play_settings(const Wizard& wizard, PlaySettings settings);
// What each "Next", "Skip" or "Back" writes: the choices made so far, under the preset read (Custom stays
// Custom). Auto is only chosen on the fitting screen, and written at the end: an assistant closed or opened
// to look does not replace the user's own settings.
PlaySettings wizard_progress_settings(const Wizard& wizard, PlaySettings settings);
// Without a new measure, does Auto play a profile already measured on this display? As playback decides it:
// one Auto follows here, that measured the stages ticked (covers). One measured with another stability is
// followed too, and the assistant says so instead of announcing the estimate.
bool profile_followed(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                      const PlaySettings& wanted);
// Is keeping that profile the recommended way? Only one measured for these choices, the stability and, under
// Vulkan, the kernel check included. Otherwise its bounds are those of another chain, and measuring again is
// the recommended way.
bool profile_kept(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                  const PlaySettings& wanted);
// "I'll set it myself": the chain Auto estimates for this card and these tastes, kept as Custom settings,
// which neither a calibration, nor another card, nor another display changes by itself. machine: the card's
// estimated level and this display, without a calibration.
PlaySettings settings_by_hand(PlaySettings settings, const Machine& machine);
// The assistant resumed midway or started again finds the recorded choices.
void resume_choices(Wizard& wizard, const PlaySettings& saved);

}  // namespace kirari::app::play
