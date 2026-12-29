// The settings tree (settings_panel.h: settings_pages): its size, its consistency, and the references the
// other screens (first-run assistant) make to it.
#include "app/play/ui/menu/settings_pages.h"

#include <algorithm>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/loading_settings.h"
#include "app/play/ui/menu/host_choices.h"
#include "app/play/ui/menu/panel_tip.h"
#include "app/play/ui/menu/settings_calibration.h"
#include "app/play/ui/menu/settings_color_tabs.h"
#include "app/play/ui/menu/settings_export.h"
#include "app/play/ui/menu/settings_languages.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/wizard.h"
#include "chain/plan/auto_config.h"

using namespace kirari::app::play;

TEST_CASE("the settings menu fits in six categories, General first", "[settings][pages]") {
  const auto pages = settings_pages();
  CHECK(pages.size() <= 11);
  std::vector<std::string_view> categories;
  std::set<std::pair<std::string_view, std::string_view>> names;
  std::string_view previous;
  for (const SettingsPage& page : pages) {
    CHECK_FALSE(std::string_view(page.name).empty());
    CHECK(names.insert({page.category, page.name}).second);  // a tab is only given once per category
    // A category's tabs follow one another: the panel deduces the categories from the change of `category`.
    if (page.category != previous) {
      CHECK(std::ranges::find(categories, std::string_view(page.category)) == categories.end());
      categories.emplace_back(page.category);
    }
    previous = page.category;
  }
  CHECK(categories ==
        std::vector<std::string_view>{"General", "Video", "Audio", "Subtitles", "Languages", "Export"});
  // The panel opens on Video > General (settings_panel.h: page_ = 3).
  CHECK(pages[3].id == Page::VideoGeneral);
}

TEST_CASE("the settings menu keeps the tabs the other screens quote", "[settings][pages]") {
  const auto pages = settings_pages();
  const auto has = [&](std::string_view category, std::string_view name) {
    return std::ranges::any_of(pages, [&](const SettingsPage& page) {
      return std::string_view(page.category) == category && std::string_view(page.name) == name;
    });
  };
  CHECK(has("General", "Application"));
  CHECK(has("General", "On screen"));  // FPS and statistics
  CHECK(has("Video", "General"));      // the engine and the preset
  CHECK(has("Video", "Upscaling"));
  CHECK(has("Video", "Interpolation"));
  CHECK(has("Video", "Image"));  // colours and HDR
  CHECK(has("Languages", "Languages"));
  CHECK(has("Subtitles", "Subtitles"));
  CHECK(has("Video", "General"));        // the engines' messages point to it (Settings > Video > General)
  CHECK(has("General", "Online"));       // everything that goes through the Internet, in one tab
  CHECK_FALSE(has("Video", "Engines"));  // the engine and the card are a box of Video > General
  CHECK_FALSE(has("General", "Export"));
}

TEST_CASE("the wizard's summary points to pages that exist", "[settings][pages][wizard]") {
  const auto pages = settings_pages();
  i18n::set_language(i18n::Language::French);  // the assistant's summary is still in French
  Wizard wizard = begin_wizard({}, 0);
  const auto lines = wizard_summary(wizard);
  REQUIRE(lines.size() >= 2);
  for (const std::string& line : lines) {
    const std::size_t open = line.rfind('(');
    const std::size_t close = line.rfind(')');
    REQUIRE(open != std::string::npos);
    REQUIRE(close > open);
    const std::string path = line.substr(open + 1, close - open - 1);
    const std::size_t arrow = path.find(" > ");
    REQUIRE(arrow != std::string::npos);  // "Category > Page"
    const std::string category = path.substr(0, arrow);
    const std::string name = path.substr(arrow + 3);
    INFO(line);
    CHECK(std::ranges::any_of(pages, [&](const SettingsPage& page) {
      return category == i18n::tr(page.category) && name == i18n::tr(page.name);
    }));
  }
  i18n::set_language(i18n::Language::English);
}

// The two boxes under Auto promise an upscaled picture and added frames: at the Economy level, Auto plays
// neither, ticked or not.
TEST_CASE("the Auto stage boxes say when this card's level plays neither", "[settings][pages]") {
  SettingsChoices choices;
  choices.display_height = 1080;
  choices.display_hz = 144.0;
  choices.source_width = 1920;
  choices.source_height = 1080;
  choices.source_fps = 23.976;
  const auto unticking_changes = [&] {
    const PlaySettings ticked = with_preset_chain({}, choices);
    PlaySettings unticked;
    unticked.auto_sharper = false;
    unticked.auto_smoother = false;
    return preset_chain_differs(ticked, with_preset_chain(unticked, choices));
  };
  choices.machine_tier = static_cast<int>(Tier::Economy);
  CHECK_FALSE(unticking_changes());
  CHECK_FALSE(auto_stages_unavailable(choices, {}).empty());
  const ChainCandidate held{.span = true, .rife = true, .height = 720};
  choices.profile = MachineCalibration{
      .chosen = held, .tried = {{.chain = held, .holds = true}}, .display_height = 1080, .engine = "vulkan"};
  CHECK(unticking_changes());
  CHECK(auto_stages_unavailable(choices, {}).empty());
  choices.profile.reset();
  choices.machine_tier = static_cast<int>(Tier::Fast);
  CHECK(unticking_changes());
  CHECK(auto_stages_unavailable(choices, {}).empty());
}

TEST_CASE("Menu: under --no-kernel-check, the profile is compared with the checks playback runs",
          "[settings][pages]") {
  const ChainCandidate held{.span = true, .rife = true, .height = 720};
  SettingsChoices choices;
  choices.profile =
      MachineCalibration{.chosen = held, .tried = {{.chain = held, .holds = true}}, .kernel_check = true};
  CHECK(auto_follows(choices, {}));
  choices.kernel_check_allowed = false;
  CHECK_FALSE(auto_follows(choices, {}));
  choices.profile->kernel_check = false;
  CHECK(auto_follows(choices, {}));
}

// "kirari bench" may put the card on another level than its name: a calibration starts from the name's.
TEST_CASE("Menu: a calibration trial applies the models it was played with", "[settings][pages]") {
  SettingsChoices choices;
  choices.estimated_tier = static_cast<int>(Tier::Normal);
  choices.machine_tier = static_cast<int>(Tier::Quality);
  const CalibrationModels level = calibration_models(Tier::Normal, true);
  REQUIRE(level != calibration_models(Tier::Quality, true));
  MachineCalibration profile{.chosen = {.finer = true},
                             .models = {.span = "played.onnx", .rife = "too.onnx"}};
  CHECK(trial_models({.finer = false}, profile, choices) == level);
  CHECK(trial_models({.finer = true}, profile, choices) == profile.models);
  profile.chosen.finer = false;
  CHECK(trial_models({.finer = true}, profile, choices) == finer_models(true));
}

// A chain whose stage did not run read as a machine that cannot keep up.
TEST_CASE("Menu: a trial that left a stage out is incomplete, not slow", "[settings][pages]") {
  CandidateTrial slow{.chain = {.span = true, .rife = true, .height = 720},
                      .lost_percent = 50.0,
                      .fps = 20.0,
                      .low_fps = 15.0,
                      .target_fps = 48.0};
  CHECK(trial_rating(slow, false) == TrialRating::Poor);
  CandidateTrial partial = slow;
  partial.unplayed = std::string(kUnplayedMotion);
  CHECK(trial_rating(partial, false) == TrialRating::Incomplete);
  // A run that returned nothing did not play at all.
  partial.lost_percent = -1.0;
  CHECK(trial_rating(partial, false) == TrialRating::Poor);
  slow.holds = true;
  CHECK(trial_rating(slow, true) == TrialRating::Good);
  CHECK(trial_rating(slow, false) == TrialRating::Fair);

  MachineCalibration profile{.tried = {slow}};
  CHECK(unplayed_parts(profile).empty());
  profile.tried.insert(profile.tried.end(), {partial, partial});
  profile.tried.push_back(slow);
  profile.tried.back().unplayed = "SPAN";
  CHECK(unplayed_parts(profile) == std::string(i18n::tr("interpolation")) + ", SPAN");
}

TEST_CASE("notes keep quotation marks and high punctuation with their word", "[settings][typo]") {
  using kirari::app::play::french_spaces;
  CHECK(french_spaces("bouton « Préparer » plus bas : voir") ==
        "bouton «\xC2\xA0Préparer\xC2\xA0» plus bas\xC2\xA0: voir");
  CHECK(french_spaces("Quoi ? Oui ! 3 % ; fin") == "Quoi\xC2\xA0? Oui\xC2\xA0! 3\xC2\xA0%\xC2\xA0; fin");
  CHECK(french_spaces("rien à changer") == "rien à changer");
  CHECK(french_spaces("") == "");
}

TEST_CASE("the bar's tooltips and messages keep English names as written (E37-11)", "[settings][typo]") {
  using kirari::app::play::localized_spaces;
  CHECK(localized_spaces("Next episode (N): Show : final") == "Next episode (N): Show : final");
  i18n::set_language(i18n::Language::French);
  CHECK(localized_spaces("Suivant : fin") == "Suivant\xC2\xA0: fin");
  i18n::set_language(i18n::Language::English);
}

TEST_CASE("a tooltip splits into description, speed, quality and recommendation", "[settings][tip]") {
  using kirari::app::play::panel::split_tip;
  const auto parts = split_tip(
      "In-between frames read the source with a sharper filter. Speed: about −3 %. Quality impact: minor "
      "gain. "
      "Recommended: on. RIFE only.");
  CHECK(parts.text == "In-between frames read the source with a sharper filter.");
  CHECK(parts.speed == "about −3 %");
  CHECK(parts.quality == "minor gain");
  CHECK(parts.recommended == "on");
  CHECK(parts.after == "RIFE only.");
  // The French markers, and a text without a marker stays whole.
  const auto french = split_tip("Un filtre plus net. Vitesse : environ −3 %. Recommandé : activé.");
  CHECK(french.speed == "environ −3 %");
  CHECK(french.recommended == "activé");
  CHECK(split_tip("Une phrase seule.").text == "Une phrase seule.");
}

TEST_CASE("every tooltip that speaks of the quality impact uses the marker the box reads (E36-12)",
          "[settings][tip]") {
  using kirari::app::play::panel::split_tip;
  int seen = 0;
  for (const i18n::Entry& entry : i18n::french_entries()) {
    // The marker's own entry (the bold label) is not a tooltip.
    if (!entry.english.contains("Quality impact") || entry.english.starts_with("Quality impact")) continue;
    ++seen;
    INFO(entry.english);
    CHECK_FALSE(split_tip(std::string(entry.english)).quality.empty());
    CHECK_FALSE(split_tip(std::string(entry.french)).quality.empty());
  }
  CHECK(seen > 0);
}

TEST_CASE("track choices: a blank box after the kept ones never moves above them (E36-15)",
          "[settings][languages]") {
  // Two kept choices, three blank boxes shown after them.
  CHECK_FALSE(can_move_choice(0, -1, 2));
  CHECK(can_move_choice(1, -1, 2));
  CHECK(can_move_choice(0, 1, 2));
  CHECK_FALSE(can_move_choice(1, 1, 2));   // down would put a blank box above it
  CHECK_FALSE(can_move_choice(2, -1, 2));  // before: the blank box went up and cut the fallback
  CHECK_FALSE(can_move_choice(3, 1, 2));
}

TEST_CASE("the menu during a build reopens with the settings it confirmed", "[settings][loading]") {
  PlaySettings current;
  LoadingChange change;
  CHECK_FALSE(change.stops());
  PlaySettings live = current;
  live.look_contrast = 20;
  change.live = live;
  CHECK_FALSE(change.stops());  // a live setting waits for playback, without stopping the preparation
  CHECK(change.settings_or(current) == live);
  PlaySettings reopen = live;
  reopen.work_height = 540;
  change.reopen = reopen;
  CHECK(change.stops());
  CHECK(change.settings_or(current) == reopen);
}

// D36-02: Reset all, the calibrated profile or a trial row that carries another graphics card restarts the
// player; a reload would write the card and keep playing on the old one.
TEST_CASE("a confirmed choice carrying a new graphics card restarts", "[settings][pages]") {
  PlaySettings running;
  running.gpu = "A";
  PlaySettings draft = running;
  draft.gpu.clear();
  const SettingsChoices choices;
  SettingsPanel::Result result;
  SettingsPanel::confirm(running, draft, choices, result);
  CHECK(result.restart.has_value());
  CHECK_FALSE(result.reopen.has_value());
  SettingsPanel::Result plain;
  PlaySettings louder = running;
  louder.sharpness = running.sharpness + 10;
  SettingsPanel::confirm(running, louder, choices, plain);
  CHECK(plain.reopen.has_value());
  CHECK_FALSE(plain.restart.has_value());
}

TEST_CASE("Reset all during playback plays the chain of the preset it puts back", "[settings][pages]") {
  // An Economy card: Auto turns off the upscale and the interpolation that the raw defaults ask for.
  SettingsChoices choices{.source_width = 1920,
                          .source_height = 1080,
                          .source_fps = 24000.0 / 1001.0,
                          .display_hz = 144.0,
                          .machine_tier = 0,
                          .display_height = 1080,
                          .display_width = 1920};
  PlaySettings current;
  current.preset = Preset::Custom;
  current.language = "fr";
  current.look_contrast = 20;
  const PlaySettings reset = reset_settings(current, choices);
  CHECK(reset.preset == Preset::Auto);
  CHECK(reset.language == "fr");
  CHECK(reset.look_contrast == PlaySettings{}.look_contrast);
  CHECK_FALSE(reset.upscale);
  CHECK(reset.rife_factor == 0);
  // An RTX: the working height of its level, and nothing to reload when Auto already plays the defaults.
  choices.machine_tier = 3;
  choices.display_height = 2160;
  choices.display_width = 3840;
  const PlaySettings opened = with_preset_chain(PlaySettings{}, choices);
  CHECK(reset_settings(opened, choices) == opened);
}

TEST_CASE("the menu follows a screen change without a reopen", "[settings][pages]") {
  const auto dir = kirari::test::scratch_root() / "kirari-menu-screen";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  // Calibrated on the second screen only.
  REQUIRE(save_calibration(
      calibration_file(dir, 1440, 60.0),
      MachineCalibration{.chosen = {.span = true, .rife = true, .height = 540},
                         .tried = {{.chain = {.span = true, .rife = true, .height = 540}, .holds = true}},
                         .gpu = "RTX 4070 Ti",
                         .display_height = 1440,
                         .version = kCudaCalibrationVersion,
                         .models = calibration_models(Tier::Quality, true),
                         .engine = "cuda",
                         .display_hz = 60.0}));
  SettingsChoices choices{.calibration_host = {.gpu = "RTX 4070 Ti", .on_cuda = true}, .settings_dir = dir};
  fill_screen_choices(choices, {.hz = 144.0, .height = 2160, .width = 3840, .facts = DisplayFacts{}});
  CHECK(choices.display_hz == 144.0);
  CHECK_FALSE(auto_follows(choices, {}));
  CHECK_FALSE(choices.display_oled);
  CHECK_FALSE(choices.profile);

  DisplayFacts oled;
  oled.name = "OLED 27";
  oled.oled = true;
  fill_screen_choices(choices, {.hz = 60.0, .height = 1440, .width = 2560, .facts = oled});
  CHECK(choices.display_hz == 60.0);
  CHECK(choices.display_height == 1440);
  CHECK(choices.display_width == 2560);
  CHECK(choices.display_oled);
  CHECK(choices.display_text.contains("OLED 27"));
  CHECK(auto_follows(choices, {}));  // "Auto (calibrated)", and the chain it builds
  CHECK(choices.profile);            // the Calibration box, open or not during the move

  // A screen that does not read (dock): unknown, not the previous one's.
  fill_screen_choices(choices, {.hz = 60.0, .height = 1080, .width = 1920, .facts = std::nullopt});
  CHECK_FALSE(choices.display_oled);
  CHECK_FALSE(choices.display_text.contains("OLED 27"));
  std::filesystem::remove_all(dir);
}

// D36-03: the export's chain follows playback until it is changed in the Export tab.
TEST_CASE("the export chain follows playback until edited in the tab", "[settings][pages]") {
  ExportDraft draft;
  PlaySettings running;
  running.upscale = false;
  follow_playback(draft, running);
  CHECK_FALSE(draft.job.chain.upscale);
  running.upscale = true;  // AnimeJaNai applied to playback afterwards
  follow_playback(draft, running);
  CHECK(draft.job.chain.upscale);
  draft.job.chain.sharpness = running.sharpness + 5;  // changed in the tab: it stays the export's
  running.grain = running.grain + 1;
  follow_playback(draft, running);
  CHECK(draft.job.chain.sharpness == running.sharpness + 5);
  CHECK(draft.job.chain.grain != running.grain);
}

// D36-06: the empty boxes that fill the five choices are not saved.
TEST_CASE("track choices save without the padding", "[settings][pages]") {
  using kirari::media::LanguagePreset;
  const std::vector<LanguagePreset> shown{{.audio = "jpn", .subtitles = "fre"},
                                          {.audio = "", .subtitles = ""},
                                          {.audio = "eng", .subtitles = ""},
                                          {.audio = "", .subtitles = ""},
                                          {.audio = "", .subtitles = ""}};
  const auto kept = without_padding(shown);
  REQUIRE(kept.size() == 3);
  CHECK(kept[2].audio == "eng");
}

// Under GNOME, Hyprland or Windows, a PQ picture is displayed as it is: a KDE factor there would have a right
// peak corrected.
TEST_CASE("Display peak: only a KDE session speaks of KDE's brightness", "[settings][pages]") {
  CHECK(std::string_view(display_peak_tip(true)).contains("KDE"));
  CHECK_FALSE(std::string_view(display_peak_tip(false)).contains("KDE"));
}
