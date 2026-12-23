#include "app/play/ui/wizard.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/ui/calibration_run.h"
#include "app/play/ui/calibration_view.h"
#include "app/play/ui/engine_screen.h"
#include "app/play/ui/loading_settings.h"
#include "chain/plan/auto_config.h"
#include "french_ui.h"

using namespace kirari::app::play;

TEST_CASE("the wizard: six screens, preferences before the bench, the result at the end", "[wizard]") {
  const auto all = wizard_steps();
  CHECK(all == std::vector<WizardStep>{WizardStep::Welcome, WizardStep::Watching, WizardStep::Picture,
                                       WizardStep::Comfort, WizardStep::Bench, WizardStep::Result});
}

TEST_CASE("the wizard moves forward, back, skips and resumes midway", "[wizard]") {
  kirari::app::play::FrenchUi french;
  const WizardFacts facts{};
  Wizard wizard = begin_wizard(facts, 0);
  CHECK(current(wizard) == WizardStep::Welcome);
  previous(wizard);
  CHECK(current(wizard) == WizardStep::Welcome);
  next(wizard);
  skip(wizard);  // what you watch: skipped
  CHECK(current(wizard) == WizardStep::Picture);
  CHECK(progress_text(wizard) == "Étape 3 sur 6 : Votre image");
  CHECK(wizard.skipped == std::vector<WizardStep>{WizardStep::Watching});
  previous(wizard);  // back then "Next": it is no longer skipped
  next(wizard);
  CHECK(wizard.skipped.empty());
  next(wizard);
  next(wizard);
  CHECK(current(wizard) == WizardStep::Bench);
  next(wizard);
  CHECK(current(wizard) == WizardStep::Result);
  previous(wizard);  // the fitting screen is a choice: seen again when going back
  CHECK(current(wizard) == WizardStep::Bench);
  previous(wizard);
  CHECK(current(wizard) == WizardStep::Comfort);
  // Closed during the bench, the assistant resumes at the tastes, not in the middle of the trials.
  CHECK(current(begin_wizard(facts, 4)) == WizardStep::Comfort);
  // Closed on the result (D38-07): back to the bench, where the way is chosen again.
  CHECK(current(begin_wizard(facts, 5)) == WizardStep::Bench);
  CHECK(current(begin_wizard(facts, 8)) == WizardStep::Result);  // rank from an earlier version
}

TEST_CASE("the end: the Auto preset; a skipped screen overwrites nothing", "[wizard]") {
  kirari::app::play::FrenchUi french;
  Wizard wizard = begin_wizard({}, 0);
  wizard.update_mode = UpdateMode::Never;
  wizard.interface_language = "fr";
  CHECK(wizard_settings({}).first_run_step == kWizardSteps);
  const PlaySettings play = wizard_play_settings(wizard, PlaySettings{});
  CHECK(play.update_mode == UpdateMode::Never);
  CHECK(play.language == "fr");
  PlaySettings custom;
  custom.preset = Preset::Custom;
  CHECK(wizard_play_settings(wizard, custom).preset == Preset::Auto);
  // Languages: the chosen version and its language, stated in the summary.
  wizard.own_language = "fre";
  wizard.language_version = LanguageVersion::Dubbed;
  wizard.language_presets = language_presets_for("fre", LanguageVersion::Dubbed);
  const PlaySettings dubbed = wizard_play_settings(wizard, PlaySettings{});
  CHECK(dubbed.language_version == LanguageVersion::Dubbed);
  CHECK(dubbed.language_presets.front() == kirari::media::LanguagePreset{"fre", ""});
  CHECK(wizard_summary(wizard).front() == "Langues : Français, doublé (Langues > Langues)");
  wizard.skipped = {WizardStep::Comfort};
  CHECK(wizard_play_settings(wizard, PlaySettings{}).update_mode == UpdateMode::Ask);
}

TEST_CASE("Wizard, \"Keep the recommended settings\": preferences skipped, the bench measures every stage",
          "[wizard]") {
  Wizard wizard = begin_wizard({}, 0);
  wizard.sharper = false;  // unticked then back to Welcome: no effect once the tastes are skipped
  keep_recommended(wizard);
  CHECK(current(wizard) == WizardStep::Bench);
  CHECK(bench_wanted(wizard));
  CHECK(calibration_wish(wizard) == CalibrationWish{});
  CHECK_FALSE(skipped(wizard, WizardStep::Bench));
  // Closed during that bench, the assistant resumes before it, at the last taste screen.
  CHECK(current(begin_wizard({}, wizard.seen)) == WizardStep::Comfort);
  next(wizard);
  CHECK(current(wizard) == WizardStep::Result);
  PlaySettings saved;
  saved.temporal_fix = TemporalFix::Off;
  saved.update_mode = UpdateMode::Never;
  saved.language_version = LanguageVersion::Dubbed;
  saved.language_presets = {kirari::media::LanguagePreset{"ita", ""}};
  saved.autoplay_next = false;
  saved.skip_button = false;
  const PlaySettings written = wizard_play_settings(wizard, saved);
  CHECK(written.preset == Preset::Auto);
  // The stabilization recommended for this card: off without CUDA, whatever the picture screen showed.
  CHECK(written.temporal_fix == TemporalFix::Off);
  // The "What you watch" screen skipped: the languages and playback chosen before stay.
  CHECK(written.language_version == LanguageVersion::Dubbed);
  CHECK(written.language_presets == saved.language_presets);
  CHECK_FALSE(written.autoplay_next);
  CHECK_FALSE(written.skip_button);
  CHECK(written.update_mode == UpdateMode::Never);
  CHECK(settings_after_calibration(written, std::nullopt).preset == Preset::Auto);
}

TEST_CASE("Your picture: the preferences bound the bench and are written", "[wizard]") {
  Wizard wizard = begin_wizard({.hdr_display = true}, 0);
  CHECK(bench_wanted(wizard));
  wizard.smoother = false;
  wizard.steadier = false;
  wizard.hdr = false;
  CHECK(calibration_wish(wizard) == CalibrationWish{.span = true, .rife = false});
  PlaySettings saved;
  saved.temporal_fix = TemporalFix::Strong;
  saved.grade = true;
  PlaySettings written = wizard_play_settings(wizard, saved);
  CHECK(written.temporal_fix == TemporalFix::Off);
  CHECK_FALSE(written.grade);
  // When ticked, stability keeps the notch chosen in the menu, and starts from Normal if it was off.
  wizard.steadier = true;
  CHECK(wizard_play_settings(wizard, saved).temporal_fix == TemporalFix::Strong);
  saved.temporal_fix = TemporalFix::Off;
  CHECK(wizard_play_settings(wizard, saved).temporal_fix == TemporalFix::Normal);
  // Without a calibration, the estimated Auto, which keeps the unticked stage off (play.toml: auto_smoother);
  // Calibrate now, in Video > General, measures whenever the user likes.
  written = settings_after_calibration(wizard_play_settings(wizard, saved), std::nullopt);
  CHECK(written.preset == Preset::Auto);
  wizard.sharper = false;
  CHECK_FALSE(bench_wanted(wizard));
}

TEST_CASE("HDR colours are offered on an HDR display before anything was shown on it", "[wizard]") {
  FirstRunView view;
  follow_display(view, HdrMode::Auto, false, 800.0);
  CHECK(view.facts.hdr_display);
  CHECK(view.wizard.hdr_display);
  // HDR turned off in the system between two screens of the assistant.
  follow_display(view, HdrMode::Auto, false, std::nullopt);
  CHECK_FALSE(view.facts.hdr_display);
  CHECK_FALSE(view.wizard.hdr_display);
  // An output the settings or --sdr keep in SDR.
  follow_display(view, HdrMode::Off, false, 800.0);
  CHECK_FALSE(view.wizard.hdr_display);
  follow_display(view, HdrMode::Auto, true, 800.0);
  CHECK_FALSE(view.wizard.hdr_display);
}

TEST_CASE("the picture screen skipped: the Auto stages in place stay, turned off included", "[wizard]") {
  PlaySettings saved;
  saved.auto_smoother = false;  // turned off by the user, who runs the assistant again for something else
  Wizard wizard = begin_wizard({}, 0);
  resume_choices(wizard, saved);
  next(wizard);
  next(wizard);
  REQUIRE(current(wizard) == WizardStep::Picture);
  SECTION("untouched") {}
  SECTION("ticked then skipped: nothing of the screen is taken") {
    wizard.sharper = false;
    wizard.smoother = true;
  }
  skip(wizard);
  const PlaySettings written = wizard_play_settings(wizard, saved);
  CHECK(written.auto_sharper);
  CHECK_FALSE(written.auto_smoother);
  // The calibration measures what plays.
  CHECK(calibration_wish(wizard) == CalibrationWish{.span = true, .rife = false});
  // "Keep the recommended settings" promises every stage.
  wizard.at = 0;
  keep_recommended(wizard);
  CHECK(wizard_play_settings(wizard, saved).auto_smoother);
}

TEST_CASE("the bench's result: the chain calibrated in Auto, the stages kept or removed", "[wizard]") {
  kirari::app::play::FrenchUi french;
  Wizard wizard = begin_wizard({}, 0);
  MachineCalibration calibration;
  calibration.chosen = ChainCandidate{.span = true, .rife = false, .height = 720};
  calibration.tried = {{.chain = calibration.chosen, .holds = true, .fps = 23.9, .target_fps = 24.0}};
  const PlaySettings applied = settings_after_calibration(PlaySettings{}, calibration);
  CHECK(applied.preset == Preset::Auto);
  CHECK(applied.work_height == 720);
  CHECK(applied.rife_factor < 2);
  const std::vector<StageVerdict> stages = stage_verdicts(calibration, calibration_wish(wizard), true, false);
  REQUIRE(stages.size() == 3);  // sharpness, smoothness, stability; no HDR on an SDR screen
  CHECK(stages[0].kept);
  CHECK(stages[0].detail.contains("720p"));
  CHECK_FALSE(stages[1].kept);
  CHECK(stages[2].kept);
  // An unticked stage has no line; HDR has one when the grade played during the trials.
  CHECK(stage_verdicts(calibration, {.span = true, .rife = false}, false, true).size() == 2);
  // A 24 Hz display: the display removes the smoothness, not the card.
  CHECK(stages[1].detail.contains("La carte"));
  calibration.display_hz = 24.0;
  calibration.motion_unseen = true;
  CHECK(stage_verdicts(calibration, calibration_wish(wizard), false, false).at(1).detail.contains("24 Hz"));
}

TEST_CASE("the wizard resumed midway finds its choices again (P3.3)", "[wizard]") {
  PlaySettings saved;
  saved.update_mode = UpdateMode::Never;
  saved.language_presets = {{.audio = "fra", .subtitles = ""}};
  saved.language_version = LanguageVersion::Custom;
  Wizard wizard = begin_wizard(WizardFacts{}, 3);
  resume_choices(wizard, saved);
  CHECK(wizard.update_mode == UpdateMode::Never);
  CHECK(wizard.language_presets == saved.language_presets);
  CHECK(wizard.advanced_languages);  // choices made one by one are shown one by one
  CHECK(wizard_play_settings(wizard, PlaySettings{}).update_mode == UpdateMode::Never);
}

TEST_CASE("the relaunched wizard starts from the current settings and does not erase them (A25-09)",
          "[wizard]") {
  PlaySettings saved;
  saved.update_mode = UpdateMode::Never;
  saved.language = "fr";
  saved.language_presets = {{.audio = "fra", .subtitles = "eng"}};
  saved.language_version = LanguageVersion::Custom;
  // --first-run: from the first screen, with the machine's choices; "Next" on Welcome rewrites play.toml with
  // the screens not yet seen, which therefore keep what was set.
  Wizard wizard = begin_wizard(WizardFacts{}, 0);
  resume_choices(wizard, saved);
  const PlaySettings written = wizard_play_settings(wizard, saved);
  CHECK(written.update_mode == UpdateMode::Never);
  CHECK(written.language == "fr");
  REQUIRE(written.language_presets.size() == 1);
  CHECK(written.language_presets[0].audio == "fra");
  CHECK(written.language_presets[0].subtitles == "eng");
}

TEST_CASE("Default player: not asked when the Comfort screen is skipped (A25-04)", "[wizard]") {
  Wizard wizard = begin_wizard({}, 0);
  CHECK_FALSE(make_default_requested(wizard));
  wizard.make_default = true;
  CHECK(make_default_requested(wizard));
  wizard.skipped.push_back(WizardStep::Comfort);
  CHECK_FALSE(make_default_requested(wizard));
}

TEST_CASE("Welcome: at rest the screen no longer redraws 60 times per second (A25-15)", "[app][wizard]") {
  using kirari::app::play::welcome_wait_ms;
  CHECK(welcome_wait_ms(0, false) == 16);
  CHECK(welcome_wait_ms(999'999, false) == 16);
  CHECK(welcome_wait_ms(1'000'000, false) == 250);
  // A trial (--keys, --snapshot) keeps its precision.
  CHECK(welcome_wait_ms(5'000'000, true) == 16);
}

TEST_CASE("the calibration: a stage removed with stability on is offered a measure without it", "[wizard]") {
  Wizard wizard = begin_wizard({.steady_recommended = true}, 0);
  wizard.natural_lines = true;
  MachineCalibration calibration;
  calibration.chosen = ChainCandidate{.span = true, .rife = false, .height = 720};
  const PlaySettings base = wizard_play_settings(wizard, PlaySettings{});
  CHECK(base.natural_lines);
  CHECK(base.temporal_fix == TemporalFix::Normal);
  // The stability the user chose stays: the calibration never turns it off on its own.
  CHECK(settings_after_calibration(base, calibration).temporal_fix == TemporalFix::Normal);
  CHECK(stage_dropped(calibration, calibration_wish(wizard)));
  CHECK_FALSE(stage_dropped(calibration, {.span = true, .rife = false}));
  calibration.motion_unseen = true;  // nothing the stabilization costs would bring it back
  CHECK_FALSE(stage_dropped(calibration, calibration_wish(wizard)));
}

TEST_CASE("back to the calibrated profile: Auto with the choices it was measured with", "[wizard]") {
  MachineCalibration calibration;
  calibration.chosen = ChainCandidate{.span = true, .rife = true, .height = 540};
  calibration.tried = {{.chain = {.span = true, .rife = true, .height = 540}, .holds = true},
                       {.chain = {.span = true, .rife = true, .height = 720}, .holds = false}};
  calibration.steady = false;
  PlaySettings mine;
  mine.preset = Preset::Custom;
  mine.auto_smoother = false;
  mine.temporal_fix = TemporalFix::Strong;
  const PlaySettings back = calibrated_profile(mine, calibration);
  CHECK(back.preset == Preset::Auto);
  CHECK(back.auto_sharper);
  CHECK(back.auto_smoother);
  CHECK(back.temporal_fix == TemporalFix::Off);
  calibration.steady = true;
  mine.temporal_fix = TemporalFix::Off;
  CHECK(calibrated_profile(mine, calibration).temporal_fix == TemporalFix::Normal);
  // The precision of the Vulkan engines only counts for a profile measured under Vulkan.
  mine.fast_precision = false;
  calibration.engine = "cuda";
  CHECK_FALSE(calibrated_profile(mine, calibration).fast_precision);
  calibration.engine = "vulkan";
  CHECK(calibrated_profile(mine, calibration).fast_precision);
}

TEST_CASE("Stop: the screen waits for the run's end without joining it, then keeps a finished profile only",
          "[wizard][calibration]") {
  // E38-01: Stop joined the calibration thread on the interface thread; the screen now draws "Stopping…"
  // while the thread ends, and reads its result once it is there.
  CHECK(stop_end(std::nullopt) == StopEnd::Waiting);
  CHECK(stop_end(std::expected<MachineCalibration, kirari::Refusal>(MachineCalibration{})) ==
        StopEnd::KeepProfile);
  CHECK(stop_end(std::expected<MachineCalibration, kirari::Refusal>(std::unexpected(
            kirari::Refusal{kirari::RefusalCode::Cancelled, "stopped"}))) == StopEnd::Unchanged);
}

TEST_CASE("the calibration bar follows the time, keeps moving past it, and is never full before the end",
          "[wizard][calibration]") {
  CHECK(calibration_fraction(0.0) == 0.0F);
  constexpr double kUsual = kUsualCalibrationSeconds;
  CHECK(calibration_fraction(kUsual / 2) < calibration_fraction(kUsual));
  CHECK(calibration_fraction(kUsual) < calibration_fraction(kUsual + 30.0));
  CHECK(calibration_fraction(kUsual + 30.0) < calibration_fraction(kUsual + 300.0));
  CHECK(calibration_fraction(3600.0) < 0.98F);
  CHECK(calibration_fraction(-5.0) == 0.0F);
}

TEST_CASE("the reason of another engine names the engine of the measure", "[wizard][calibration]") {
  kirari::app::play::FrenchUi french;
  MachineCalibration cuda{.gpu = "RTX 3070", .engine = "cuda", .requested_engine = "cuda"};
  // CUDA asked for, but the kernel verdict sent the chain to Vulkan: Vulkan plays now.
  const CalibrationHost fell_back{.gpu = "RTX 3070", .on_cuda = false, .asks_cuda = true};
  const std::string vulkan_now = profile_reason(ProfileState::OtherEngine, cuda, fell_back, {});
  CHECK(vulkan_now.find("Vulkan au lieu de CUDA") != std::string::npos);
  MachineCalibration vulkan{.gpu = "RTX 3070", .engine = "vulkan", .requested_engine = "vulkan"};
  const CalibrationHost on_cuda{.gpu = "RTX 3070", .on_cuda = true, .asks_cuda = true};
  CHECK(profile_reason(ProfileState::OtherEngine, vulkan, on_cuda, {}).find("CUDA au lieu de Vulkan") !=
        std::string::npos);
}

TEST_CASE("Settings for this PC: the estimate or by hand, each one click that moves on", "[wizard]") {
  Wizard wizard = begin_wizard({}, 0);
  keep_recommended(wizard);
  REQUIRE(current(wizard) == WizardStep::Bench);
  set_by_hand(wizard);
  CHECK(current(wizard) == WizardStep::Result);
  CHECK(skipped(wizard, WizardStep::Bench));
  CHECK(wizard.by_hand);
  // Back from the result: the fitting screen again, where the estimate replaces the choice by hand.
  previous(wizard);
  REQUIRE(current(wizard) == WizardStep::Bench);
  take_estimate(wizard);
  CHECK(current(wizard) == WizardStep::Result);
  CHECK_FALSE(wizard.by_hand);
  CHECK(wizard_play_settings(wizard, PlaySettings{}).preset == Preset::Auto);
}

TEST_CASE("Back: the fitting screen is a choice seen again, the screens never seen are not", "[wizard]") {
  Wizard wizard = begin_wizard({}, 0);
  keep_recommended(wizard);
  take_estimate(wizard);
  REQUIRE(current(wizard) == WizardStep::Result);
  previous(wizard);
  CHECK(current(wizard) == WizardStep::Bench);
  // The taste screens "Keep the recommended settings" skipped: back to Welcome, which offers them.
  previous(wizard);
  CHECK(current(wizard) == WizardStep::Welcome);
  // "Customize", or "Next", then walks them one by one, the recommended way forgotten: the summary names the
  // languages again.
  next(wizard);
  CHECK(current(wizard) == WizardStep::Watching);
  CHECK_FALSE(wizard.keep_recommended);
  next(wizard);
  CHECK_FALSE(wizard_summary(wizard).empty());
  previous(wizard);
  // Walked by hand, a skipped screen is seen again on the way back.
  skip(wizard);
  REQUIRE(current(wizard) == WizardStep::Picture);
  previous(wizard);
  CHECK(current(wizard) == WizardStep::Watching);
}

TEST_CASE("By hand: the estimate for this card and these tastes, kept as Custom settings", "[wizard]") {
  Wizard wizard = begin_wizard({}, 0);
  const Machine machine{.tier = Tier::Normal, .display_height = 2160, .display_hz = 60.0};
  PlaySettings automatic = wizard_play_settings(wizard, PlaySettings{});
  const PlaySettings by_hand = settings_by_hand(automatic, machine);
  CHECK(by_hand.preset == Preset::Custom);
  // The same chain as the estimated Auto on this display: only who changes it differs.
  CHECK_FALSE(preset_chain_differs(by_hand, apply_preset(automatic, machine, {})));
  CHECK(by_hand.upscale);
  // An unticked taste stays off in the Custom settings too.
  wizard.smoother = false;
  automatic = wizard_play_settings(wizard, PlaySettings{});
  const PlaySettings steady_motion = settings_by_hand(automatic, machine);
  CHECK_FALSE(steady_motion.rife_auto);
  CHECK(steady_motion.rife_factor == 0);
  // Custom is never rebuilt: neither a calibration nor another card changes it (apply_preset).
  const Machine other{.tier = Tier::Ultra, .display_height = 1080, .display_hz = 144.0};
  CHECK_FALSE(preset_chain_differs(apply_preset(steady_motion, other, {}), steady_motion));
}

TEST_CASE("Copy the results: the trials and their frame rates as a table, nothing about the user",
          "[wizard][calibration]") {
  const MachineCalibration calibration{.chosen = {.span = true, .rife = true, .height = 720},
                                       .tried = {{.chain = {.span = true, .rife = true, .height = 1080},
                                                  .holds = false,
                                                  .lost_percent = 9.0,
                                                  .fps = 52.4,
                                                  .low_fps = 41.0,
                                                  .target_fps = 60.0},
                                                 {.chain = {.span = true, .rife = true, .height = 720},
                                                  .holds = true,
                                                  .lost_percent = 0.0,
                                                  .fps = 60.0,
                                                  .low_fps = 58.2,
                                                  .target_fps = 60.0}},
                                       .gpu = "RTX 3070",
                                       .date = "2026-12-20",
                                       .display_height = 1440,
                                       .engine = "cuda",
                                       .driver = std::to_string(580U << 22U),
                                       .display_hz = 165.0};
  const std::string report = calibration_report(calibration);
  // The version that measured, not only the one installed: a profile pasted months later says which.
  CHECK(report.contains("measured on 2026-12-20 (measure version " + std::to_string(kCalibrationVersion) +
                        ")"));
  CHECK(report.contains("RTX 3070 · driver branch 580 · CUDA · display 1440p, 165 Hz"));
  CHECK(report.contains("| Settings tried | Frames per second | 1 % low | Frames lost | Target | Verdict |"));
  // The losses say why a trial at its target still does not hold.
  CHECK(
      report.contains("| Sharper from 1080p, smoother motion | 52.4 | 41.0 | 9.0 % | 60 | does not hold |"));
  CHECK(report.contains("| Sharper from 720p, smoother motion | 60.0 | 58.2 | 0.0 % | 60 | holds |"));
  CHECK(std::ranges::count(report, '\n') == 8);  // three lines, a blank, the header, its rule, two trials
  kirari::app::play::FrenchUi french;
  CHECK(calibration_report(calibration).contains("| Réglages essayés |"));
}

TEST_CASE("Copy the results: the losses and the frame rates on the verdict's scale",
          "[wizard][calibration]") {
  // At 144 Hz, three presentations per target frame: 4 frames lost of 432 presentations, 144 target frames.
  const MachineCalibration calibration{.chosen = {.span = true, .rife = false, .height = 720},
                                       .tried = {{.chain = {.span = true, .rife = true, .height = 720},
                                                  .holds = false,
                                                  .lost_percent = 0.9,
                                                  .fps = 48.0,
                                                  .low_fps = 144.0,
                                                  .target_fps = 48.0,
                                                  .lost_per_image = 0.027}}};
  const std::string report = calibration_report(calibration);
  CHECK(report.contains("| Sharper from 720p, smoother motion | 48.0 | 48.0 | 2.7 % | 48 | does not hold |"));
}

TEST_CASE("Copy the results after a failure: why, and the trials played before it", "[wizard][calibration]") {
  MachineCalibration attempt{.tried = {{.chain = {.span = true, .rife = true, .height = 1080},
                                        .holds = false,
                                        .lost_percent = 12.5,
                                        .fps = 40.0,
                                        .low_fps = 31.0,
                                        .target_fps = 48.0},
                                       {.chain = {.span = true, .rife = true, .height = 720}}},
                             .gpu = "RX 6500 XT",
                             .date = "2026-12-20",
                             .display_height = 1080,
                             .engine = "vulkan",
                             .display_hz = 60.0};
  const std::string report = calibration_report(attempt, "a test player stopped");
  CHECK(report.contains("Did not finish: a test player stopped"));
  CHECK_FALSE(report.contains("Kept:"));
  CHECK(
      report.contains("| Sharper from 1080p, smoother motion | 40.0 | 31.0 | 12.5 % | 48 | does not hold |"));
  // A trial that never read: its chain only.
  CHECK(report.contains("| Sharper from 720p, smoother motion | | | | | did not play |"));
}

TEST_CASE("Stabilization: one recommendation, whichever way the assistant is walked", "[wizard]") {
  // Without CUDA it costs the card much more: unticked on the picture screen, off when kept recommended.
  Wizard plain = begin_wizard({}, 0);
  CHECK_FALSE(plain.steadier);
  keep_recommended(plain);
  CHECK(wizard_play_settings(plain, PlaySettings{}).temporal_fix == TemporalFix::Off);
  // CUDA on an RTX card: ticked, and on when kept recommended, which the bench then measures.
  Wizard rtx = begin_wizard({.steady_recommended = true}, 0);
  CHECK(rtx.steadier);
  keep_recommended(rtx);
  CHECK(wizard_play_settings(rtx, PlaySettings{}).temporal_fix == TemporalFix::Normal);
  // Unticked on the picture screen by someone who walked it before: kept recommended puts it back.
  Wizard back = begin_wizard({.steady_recommended = true}, 0);
  back.steadier = false;
  keep_recommended(back);
  CHECK(back.steadier);
  // "Measure without stabilization" on the result of that way is followed.
  back.steadier = false;
  CHECK(wizard_play_settings(back, PlaySettings{}).temporal_fix == TemporalFix::Off);
}

TEST_CASE("the wizard follows \"Measure without stabilization\" after \"Skip\" on the picture screen",
          "[wizard]") {
  // An RTX card: "Customize" writes the recommended stabilization to play.toml before the picture screen.
  Wizard wizard = begin_wizard({.steady_recommended = true}, 0);
  next(wizard);
  PlaySettings saved = wizard_progress_settings(wizard, PlaySettings{});
  REQUIRE(saved.temporal_fix == TemporalFix::Normal);
  next(wizard);
  REQUIRE(current(wizard) == WizardStep::Picture);
  skip(wizard);
  next(wizard);
  // Skipped, the screen leaves the settings in place: the first measure plays the stabilization.
  REQUIRE(current(wizard) == WizardStep::Bench);
  CHECK(wizard_play_settings(wizard, saved).temporal_fix == TemporalFix::Normal);
  next(wizard);
  measure_without_steady(wizard);
  CHECK(current(wizard) == WizardStep::Bench);
  const PlaySettings plain = wizard_play_settings(wizard, saved);
  CHECK(plain.temporal_fix == TemporalFix::Off);
  // Only the stabilization: the screen skipped still leaves the grade and the lines as they were.
  saved.natural_lines = !wizard.natural_lines;
  CHECK(wizard_play_settings(wizard, saved).natural_lines == saved.natural_lines);
  // Back on the picture screen, its own box decides again.
  wizard.at = static_cast<std::size_t>(WizardStep::Picture) - 1;
  wizard.steadier = true;
  next(wizard);
  CHECK(wizard_play_settings(wizard, plain).temporal_fix == TemporalFix::Normal);
}

TEST_CASE("the wizard forgets \"Measure without stabilization\" once the recommended settings are kept",
          "[wizard]") {
  Wizard wizard = begin_wizard({.steady_recommended = true}, 0);
  keep_recommended(wizard);
  measure_without_steady(wizard);
  CHECK(wizard_play_settings(wizard, PlaySettings{}).temporal_fix == TemporalFix::Off);
  wizard.at = 0;
  keep_recommended(wizard);
  const PlaySettings recommended = wizard_play_settings(wizard, PlaySettings{});
  CHECK(recommended.temporal_fix == TemporalFix::Normal);
  // "Customize" from there, then "Skip" on the picture screen: the settings in place stay.
  wizard.at = 0;
  next(wizard);
  next(wizard);
  skip(wizard);
  CHECK(wizard_play_settings(wizard, recommended).temporal_fix == TemporalFix::Normal);
}

// D38-13: what a preparation stopped by the menu reopens with: a restart before a reload before the live
// part.
TEST_CASE("a stopped preparation reopens with restart, then reopen, then live settings", "[wizard]") {
  PlaySettings current;
  LoadingChange change;
  CHECK(change.settings_or(current) == current);
  CHECK_FALSE(change.stops());
  PlaySettings live = current;
  live.sharpness = current.sharpness + 1;
  change.live = live;
  CHECK(change.settings_or(current) == live);
  CHECK_FALSE(change.stops());
  PlaySettings reopen = current;
  reopen.work_height = 720;
  change.reopen = reopen;
  CHECK(change.settings_or(current) == reopen);
  CHECK(change.stops());
  PlaySettings restart = current;
  restart.gpu = "other";
  change.restart = restart;
  CHECK(change.settings_or(current) == restart);
}

// D38-11: a running measure draws twice a second, or at once on a click or a key, never on a mouse move.
TEST_CASE("a running measure draws at most twice a second", "[wizard]") {
  CHECK_FALSE(measuring_frame_due(1'200'000, 1'000'000, false));
  CHECK(measuring_frame_due(1'200'000, 1'000'000, true));
  CHECK(measuring_frame_due(1'500'000, 1'000'000, false));
}

// F38-01: each "Next" writes the choices made so far, but not Auto over the user's own settings: the preset
// is chosen on the fitting screen and written at the end.
TEST_CASE("progress keeps Custom until the end of the assistant", "[wizard]") {
  Wizard wizard = begin_wizard({}, 0);
  next(wizard);
  wizard.update_mode = UpdateMode::Never;
  PlaySettings custom;
  custom.preset = Preset::Custom;
  const PlaySettings written = wizard_progress_settings(wizard, custom);
  CHECK(written.preset == Preset::Custom);
  CHECK(written.update_mode == UpdateMode::Never);
  CHECK(wizard_play_settings(wizard, custom).preset == Preset::Auto);  // the end
}

// F38-03: "Keep the calibrated profile" is only recommended for a profile measured with these choices.
TEST_CASE("the calibrated profile is kept only when measured with the stability wanted", "[wizard]") {
  MachineCalibration measured{
      .chosen = {.span = true, .rife = true, .height = 720},
      .tried = {{.chain = {.span = true, .rife = true, .height = 720}, .holds = true}},
      .gpu = "RTX 4070 Ti",
      .display_height = 1440,
      .version = kCudaCalibrationVersion,
      .engine = "cuda",
      .steady = false};
  const CalibrationHost host{.gpu = "RTX 4070 Ti", .display_height = 1440, .on_cuda = true};
  PlaySettings wanted;
  wanted.temporal_fix = TemporalFix::Off;
  CHECK(profile_kept(measured, host, wanted));
  CHECK_FALSE(profile_kept(std::nullopt, host, wanted));
  wanted.temporal_fix = TemporalFix::Normal;  // "Keep the recommended settings" turned it on
  CHECK_FALSE(profile_kept(measured, host, wanted));
  // Another card: not followed at all.
  wanted.temporal_fix = TemporalFix::Off;
  CHECK_FALSE(profile_kept(measured, {.gpu = "RTX 3060", .display_height = 1440, .on_cuda = true}, wanted));
  // Under Vulkan, the kernel check it was measured with.
  measured.engine = "vulkan";
  measured.version = kCalibrationVersion;
  const CalibrationHost vulkan{.gpu = "RTX 4070 Ti", .display_height = 1440};
  CHECK(profile_kept(measured, vulkan, wanted));
  wanted.kernel_check = false;
  CHECK_FALSE(profile_kept(measured, vulkan, wanted));
  // And the precision.
  wanted.kernel_check = true;
  wanted.fast_precision = false;
  CHECK_FALSE(profile_kept(measured, vulkan, wanted));
}

// F38-04: "Calibrate now" during a preparation stops it, the calibration runs, then the video reopens.
TEST_CASE("Calibrate now during a preparation stops it for the calibration", "[wizard]") {
  LoadingChange change;
  CHECK_FALSE(change.stops());
  change.calibrate = true;
  CHECK(change.stops());
}

// F38-05, F38-06, F12-04: a measure on battery saves nothing and says so on both screens; nothing to apply
// after it or after a failure.
TEST_CASE(
    "the result says a measure on battery or that nothing held, and offers Apply only after a saved one",
    "[wizard][calibration]") {
  MachineCalibration done;
  done.chosen = {.span = true, .rife = true, .height = 720};
  done.tried = {{.chain = done.chosen, .holds = true, .fps = 48.0, .target_fps = 48.0}};
  CHECK(result_note(done).contains("Calibration done"));
  done.on_battery = true;
  CHECK(result_note(done).contains("battery"));
  CHECK(result_headline(done).contains("battery"));
  done.on_battery = false;
  CHECK(result_headline(done).contains("saved for this display"));
  // The disk refused the file: neither the title nor the sentence says it is saved.
  done.unsaved = true;
  CHECK(result_headline(done).contains("could not be saved"));
  CHECK(result_note(done).contains("could not be written"));
  done.unsaved = false;
  done.chosen = {.span = false, .rife = false};
  CHECK(result_note(done).contains("Nothing held"));
  CalibrationView view{.custom = true};
  view.stage = CalibrationStage::Done;
  CHECK(apply_offered(view));
  view.failed = true;
  CHECK_FALSE(apply_offered(view));
  view.failed = false;
  view.not_saved = true;
  CHECK_FALSE(apply_offered(view));
  CHECK_FALSE(apply_offered(CalibrationView{}));  // Auto: "Continue"
}

TEST_CASE("the online box left as found keeps the choice of each service", "[wizard]") {
  PlaySettings saved;
  saved.online_themes = true;
  saved.animethemes = false;  // refused in the menu
  Wizard wizard = begin_wizard(WizardFacts{}, 0);
  resume_choices(wizard, saved);
  CHECK(wizard.online_themes);
  // Each step writes play.toml and the next one starts from it.
  PlaySettings written = wizard_progress_settings(wizard, saved);
  written = wizard_play_settings(wizard, written);
  CHECK(written.online_themes);
  CHECK_FALSE(written.animethemes);
  // The box changed: it speaks for both.
  wizard.online_themes = false;
  written = wizard_play_settings(wizard, saved);
  CHECK_FALSE(written.online_themes);
  CHECK_FALSE(written.animethemes);
  wizard.online_themes = true;
  written = wizard_play_settings(wizard, PlaySettings{});
  CHECK(written.online_themes);
  CHECK(written.animethemes);
}

TEST_CASE("a stage a trial could not play is said as such, not blamed on the card", "[wizard]") {
  MachineCalibration calibration;
  calibration.chosen = ChainCandidate{.span = true, .rife = false, .height = 720};
  CandidateTrial kept{.chain = calibration.chosen,
                      .holds = true,
                      .lost_percent = 0.0,
                      .fps = 24.0,
                      .target_fps = 24.0,
                      .lost_per_image = 0.0};
  CandidateTrial heavier{.chain = {.span = true, .rife = true, .height = 720},
                         .lost_percent = 0.0,
                         .fps = 47.9,
                         .target_fps = 48.0,
                         .lost_per_image = 0.0,
                         .unplayed = "stabilization"};
  calibration.tried = {kept, heavier};
  std::vector<StageVerdict> stages = stage_verdicts(calibration, {}, true, false);
  REQUIRE(stages.size() == 3);
  CHECK_FALSE(stages[1].kept);
  CHECK(stages[1].detail == "Its trials could not run in full on this PC (stabilization).");
  CHECK(stages[2].detail == "Could not run in every trial: the measures above do not all include it.");
  CHECK(calibration_report(calibration).contains("| could not run in full (stabilization) |"));
  // A trial that ran in full and did not hold: the card is the reason.
  CandidateTrial slow = heavier;
  slow.unplayed.clear();
  slow.chain.height = 540;
  slow.fps = 40.0;
  calibration.tried.push_back(slow);
  stages = stage_verdicts(calibration, {}, true, false);
  CHECK(stages[1].detail.contains("The card does not keep up"));
  // Without stabilization nothing changes, and a trial of another part does not question it.
  calibration.tried[1].unplayed = "interpolation";
  CHECK(stage_verdicts(calibration, {}, true, false)[2].detail.contains("Played during every trial"));
}
