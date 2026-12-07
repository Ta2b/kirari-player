#include "app/play/ui/wizard.h"

#include <algorithm>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/ui/engine_screen.h"
#include "app/play/ui/wizard_bench.h"
#include "french_ui.h"

using namespace kirari::app::play;

TEST_CASE("l'assistant : six écrans, les goûts avant le banc, le résultat à la fin", "[wizard]") {
  const auto all = wizard_steps({});
  CHECK(all == std::vector<WizardStep>{WizardStep::Welcome, WizardStep::Watching, WizardStep::Picture,
                                       WizardStep::Comfort, WizardStep::Bench, WizardStep::Result});
}

TEST_CASE("l'assistant avance, recule, passe et reprend en route", "[wizard]") {
  kirari::app::play::FrenchUi french;
  const WizardFacts facts{};
  Wizard wizard = begin_wizard(facts, 0);
  CHECK(current(wizard) == WizardStep::Welcome);
  previous(wizard);
  CHECK(current(wizard) == WizardStep::Welcome);
  next(wizard);
  skip(wizard);  // ce que l'on regarde : passé
  CHECK(current(wizard) == WizardStep::Picture);
  CHECK(progress_text(wizard) == "Étape 3 sur 6 : Votre image");
  CHECK(wizard.skipped == std::vector<WizardStep>{WizardStep::Watching});
  previous(wizard);  // revenu puis « Suivant » : il n'est plus passé (P3.16)
  next(wizard);
  CHECK(wizard.skipped.empty());
  next(wizard);
  next(wizard);
  CHECK(current(wizard) == WizardStep::Bench);
  next(wizard);
  CHECK(current(wizard) == WizardStep::Result);
  previous(wizard);  // le banc ne se revoit pas en reculant : retour aux goûts
  CHECK(current(wizard) == WizardStep::Comfort);
  // Fermé pendant le banc, l'assistant reprend aux goûts, pas au milieu des essais.
  CHECK(current(begin_wizard(facts, 4)) == WizardStep::Comfort);
  CHECK(current(begin_wizard(facts, 5)) == WizardStep::Result);
  CHECK(current(begin_wizard(facts, 8)) == WizardStep::Result);  // rang d'une version d'avant
}

TEST_CASE("la fin : le préréglage Auto ; un écran sauté n'écrase rien", "[wizard]") {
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
  // Les langues : la version choisie et sa langue, dites au résumé.
  wizard.own_language = "fre";
  wizard.language_version = LanguageVersion::Dubbed;
  wizard.language_presets = language_presets_for("fre", LanguageVersion::Dubbed);
  const PlaySettings dubbed = wizard_play_settings(wizard, PlaySettings{});
  CHECK(dubbed.language_version == LanguageVersion::Dubbed);
  CHECK(dubbed.language_presets.front() == kirari::media::LanguagePreset{"fre", ""});
  CHECK(wizard_summary(wizard).front() == "Langues : Français, doublé (Langues > Langues)");
  wizard.skipped = {WizardStep::Comfort};
  CHECK(wizard_play_settings(wizard, PlaySettings{}).update_mode == UpdateMode::Notify);
}

TEST_CASE("« Garder les réglages recommandés » : les goûts et le banc sautés, l'Auto estimé", "[wizard]") {
  Wizard wizard = begin_wizard({}, 0);
  wizard.sharper = false;  // décoché puis revenu à Bienvenue : sans effet une fois tout sauté
  keep_recommended(wizard);
  CHECK(current(wizard) == WizardStep::Result);
  CHECK_FALSE(bench_wanted(wizard));
  CHECK(calibration_wish(wizard) == CalibrationWish{});
  PlaySettings saved;
  saved.temporal_fix = TemporalFix::Off;
  saved.update_mode = UpdateMode::Never;
  saved.language_version = LanguageVersion::Dubbed;
  saved.language_presets = {kirari::media::LanguagePreset{"ita", ""}};
  saved.autoplay_next = false;
  saved.skip_button = false;
  const PlaySettings written = wizard_play_settings(wizard, saved);
  CHECK(written.preset == Preset::Auto);
  CHECK(written.temporal_fix == TemporalFix::Off);  // l'écran de l'image sauté : rien d'écrasé
  // L'écran « Ce que vous regardez » sauté : les langues et la lecture choisies avant restent.
  CHECK(written.language_version == LanguageVersion::Dubbed);
  CHECK(written.language_presets == saved.language_presets);
  CHECK_FALSE(written.autoplay_next);
  CHECK_FALSE(written.skip_button);
  CHECK(written.update_mode == UpdateMode::Never);
  CHECK(settings_after_bench(wizard, written, std::nullopt, Tier::Normal).preset == Preset::Auto);
}

TEST_CASE("Votre image : les goûts bornent le banc et s'écrivent", "[wizard]") {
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
  // Cochée, la stabilité garde le cran choisi au menu, et part de Normal s'il était éteint.
  wizard.steadier = true;
  CHECK(wizard_play_settings(wizard, saved).temporal_fix == TemporalFix::Strong);
  saved.temporal_fix = TemporalFix::Off;
  CHECK(wizard_play_settings(wizard, saved).temporal_fix == TemporalFix::Normal);
  // Sans banc, un étage décoché n'est pas joué : Personnalisé, la chaîne du niveau sans RIFE.
  written = settings_after_bench(wizard, wizard_play_settings(wizard, saved), std::nullopt, Tier::Normal);
  CHECK(written.preset == Preset::Custom);
  CHECK(written.upscale);
  CHECK_FALSE(written.rife_auto);
  wizard.sharper = false;
  CHECK_FALSE(bench_wanted(wizard));
}

TEST_CASE("le résultat du banc : la chaîne calibrée en Auto, les étages gardés ou retirés", "[wizard]") {
  kirari::app::play::FrenchUi french;
  Wizard wizard = begin_wizard({}, 0);
  MachineCalibration calibration;
  calibration.chosen = ChainCandidate{.span = true, .rife = false, .height = 720};
  calibration.tried = {{.chain = calibration.chosen, .holds = true, .fps = 23.9, .target_fps = 24.0}};
  const PlaySettings applied = settings_after_bench(wizard, PlaySettings{}, calibration, Tier::Normal);
  CHECK(applied.preset == Preset::Auto);
  const std::vector<StageVerdict> stages = stage_verdicts(wizard, calibration);
  REQUIRE(stages.size() == 3);  // netteté, fluidité, stabilité ; pas de HDR sur un écran SDR
  CHECK(stages[0].kept);
  CHECK(stages[0].detail.contains("720p"));
  CHECK_FALSE(stages[1].kept);
  CHECK(stages[2].kept);
}

TEST_CASE("l'assistant repris en route retrouve ses choix (P3.3)", "[wizard]") {
  PlaySettings saved;
  saved.update_mode = UpdateMode::Never;
  saved.language_presets = {{.audio = "fra", .subtitles = ""}};
  saved.language_version = LanguageVersion::Custom;
  Wizard wizard = begin_wizard(WizardFacts{}, 3);
  resume_choices(wizard, saved);
  CHECK(wizard.update_mode == UpdateMode::Never);
  CHECK(wizard.language_presets == saved.language_presets);
  CHECK(wizard.advanced_languages);  // des choix faits un à un se montrent un à un
  CHECK(wizard_play_settings(wizard, PlaySettings{}).update_mode == UpdateMode::Never);
}

TEST_CASE("l'assistant relancé part des réglages en place et ne les efface pas (A25-09)", "[wizard]") {
  PlaySettings saved;
  saved.update_mode = UpdateMode::Never;
  saved.language = "fr";
  saved.language_presets = {{.audio = "fra", .subtitles = "eng"}};
  saved.language_version = LanguageVersion::Custom;
  // --first-run : depuis le premier écran, avec les choix du poste ; « Suivant » sur Bienvenue récrit
  // play.toml avec les écrans pas encore vus, qui gardent donc ce qui était réglé.
  Wizard wizard = begin_wizard(WizardFacts{}, 0);
  resume_choices(wizard, saved);
  const PlaySettings written = wizard_play_settings(wizard, saved);
  CHECK(written.update_mode == UpdateMode::Never);
  CHECK(written.language == "fr");
  REQUIRE(written.language_presets.size() == 1);
  CHECK(written.language_presets[0].audio == "fra");
  CHECK(written.language_presets[0].subtitles == "eng");
}

TEST_CASE("Lecteur par défaut : pas demandé quand l'écran Confort est passé (A25-04)", "[wizard]") {
  Wizard wizard = begin_wizard({}, 0);
  CHECK_FALSE(make_default_requested(wizard));
  wizard.make_default = true;
  CHECK(make_default_requested(wizard));
  wizard.skipped.push_back(WizardStep::Comfort);
  CHECK_FALSE(make_default_requested(wizard));
}

TEST_CASE("Bienvenue : au repos l'écran ne se redessine plus 60 fois par seconde (A25-15)", "[app][wizard]") {
  using kirari::app::play::welcome_wait_ms;
  CHECK(welcome_wait_ms(0, false) == 16);
  CHECK(welcome_wait_ms(999'999, false) == 16);
  CHECK(welcome_wait_ms(1'000'000, false) == 250);
  // Un essai (--keys, --snapshot) garde sa précision.
  CHECK(welcome_wait_ms(5'000'000, true) == 16);
}

TEST_CASE("le banc : la stabilité retirée au second passage s'écrit éteinte et se dit", "[wizard]") {
  kirari::app::play::FrenchUi french;
  Wizard wizard = begin_wizard({}, 0);
  wizard.natural_lines = true;
  MachineCalibration calibration;
  calibration.chosen = ChainCandidate{.span = true, .rife = true, .height = 720};
  PlaySettings base = wizard_play_settings(wizard, PlaySettings{});
  CHECK(base.natural_lines);
  CHECK(base.temporal_fix == TemporalFix::Normal);
  CHECK(settings_after_bench(wizard, base, calibration, Tier::Normal, true).temporal_fix == TemporalFix::Off);
  CHECK(settings_after_bench(wizard, base, calibration, Tier::Normal).temporal_fix == TemporalFix::Normal);
  const std::vector<StageVerdict> stages = stage_verdicts(wizard, calibration, true);
  REQUIRE(stages.size() == 3);
  CHECK_FALSE(stages[2].kept);  // moins de scintillement : retiré le premier
}
