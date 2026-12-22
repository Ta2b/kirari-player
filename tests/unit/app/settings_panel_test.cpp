// The real settings menu, clicked: what goes through at once, what waits for "Apply", what "Discard changes"
// takes back, and what it writes on screen.
#include "app/play/ui/menu/settings_panel.h"

#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_pages.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/chain_shape.h"
#include "chain/plan/model_choice.h"
#include "panel_rig.h"

namespace kirari::app::play {
namespace {

using test::PanelRig;

constexpr const char* kApply = "Apply (reloads the video)";
constexpr const char* kDiscard = "Discard changes";

// A 1080p episode on a 144 Hz display of 1440 lines, every model installed, on a card of the Quality level.
SettingsChoices episode() {
  SettingsChoices choices;
  choices.source_width = 1920;
  choices.source_height = 1080;
  choices.source_fps = 24000.0 / 1001.0;
  choices.display_hz = 144.0;
  choices.display_height = 1440;
  choices.display_width = 2560;
  choices.machine_tier = static_cast<int>(Tier::Quality);
  choices.rife_available = true;
  choices.distil_drba_available = true;
  choices.gmfss_available = true;
  choices.rife_models = {std::string(kRife422LiteFile), std::string(kRife425File)};
  choices.default_rife_model = kRife425File;
  return choices;
}

// The menu over a video that plays with these settings.
SettingsChoices playing(SettingsChoices choices, const PlaySettings& s) {
  OpenedChain opened{.display_hz = choices.display_hz,
                     .source_fps = choices.source_fps,
                     .output_height = choices.display_height,
                     .span = s.upscale,
                     .rife_loaded = s.rife_factor >= 2};
  if (opened.rife_loaded) opened.loaded = loaded_by(s);
  opened.shape = chain_shape(s, opened);
  choices.rife_loaded = opened.rife_loaded;
  choices.opened = opened;
  return choices;
}

}  // namespace

TEST_CASE("Menu: an interpolation level chosen again after Off reaches the video", "[app][settings][panel]") {
  PlaySettings settings = with_preset_chain(PlaySettings{}, episode());
  REQUIRE(settings.rife_factor >= 2);
  settings.preset = Preset::Custom;
  settings.rife_model.clear();  // the default: RIFE 4.25
  PanelRig menu(settings, playing(episode(), settings));
  menu.press("Interpolation", "##onglets");
  menu.choose("Interpolation", "RIFE 4.22 lite");
  menu.choose("Interpolation", "Off");
  CHECK(menu.running.rife_factor == 0);
  SECTION("the level waiting before: \"Apply\" reloads the video with it") {
    menu.choose("Interpolation", "RIFE 4.22 lite");
    CHECK(menu.running.rife_factor == 0);  // the engine loaded is another one: it does not play in its place
    CHECK(menu.text().contains("the RIFE model loads"));
    menu.press(kApply);
    REQUIRE(menu.reopen);
    CHECK(menu.reopen->rife_model == kRife422LiteFile);
    CHECK(menu.reopen->rife_factor >= 2);
  }
  SECTION("the level loaded: it plays at once, and play.toml keeps it") {
    menu.choose("Interpolation", "RIFE 4.25 (recommended)");
    CHECK(menu.running.rife_factor >= 2);
    CHECK(menu.running.rife_model.empty());
    CHECK_FALSE(menu.text().contains("To apply:"));
  }
}

TEST_CASE("Menu: \"Discard changes\" takes an Auto stage box back with the chain it rebuilds",
          "[app][settings][panel]") {
  const PlaySettings settings = with_preset_chain(PlaySettings{}, episode());
  REQUIRE(settings.preset == Preset::Auto);
  REQUIRE(settings.upscale);
  PanelRig menu(settings, playing(episode(), settings));
  menu.press("Auto: sharper picture");
  REQUIRE(menu.text().contains("To apply:"));
  CHECK(menu.running == settings);  // nothing of it before "Apply": the next video keeps SPAN
  SECTION("Discard changes") {
    menu.press(kDiscard);
    CHECK_FALSE(menu.text().contains("To apply:"));
    CHECK(menu.running == settings);
  }
  SECTION("closing the menu") {
    menu.open();
    CHECK_FALSE(menu.text().contains("To apply:"));
    CHECK(menu.running == settings);
  }
  SECTION("Apply") {
    menu.press(kApply);
    REQUIRE(menu.reopen);
    CHECK_FALSE(menu.reopen->auto_sharper);
    CHECK_FALSE(menu.reopen->upscale);
    CHECK(menu.reopen->preset == Preset::Auto);
  }
}

TEST_CASE("Menu: back from another upscaler, AnimeJaNai is the model it recommends",
          "[app][settings][panel]") {
  SettingsChoices offered = episode();
  for (const std::string_view model : kSpanCatalogue) offered.models.emplace_back(model);
  offered.default_model = kDefaultSpanModel;
  PlaySettings settings;
  settings.preset = Preset::Custom;
  // The lines chosen for AnimeJaNai: sharper, the default, or natural.
  settings.natural_lines = GENERATE(false, true);
  settings.model = settings.natural_lines ? std::string(kSpanCatalogue[1]) : std::string();
  const char* other = GENERATE("Anime4K", "ArtCNN");
  CAPTURE(settings.natural_lines, other);
  PanelRig menu(settings, playing(offered, settings));
  menu.press("Upscaling", "##onglets");
  menu.choose("Upscaling", other);
  REQUIRE(menu.text().contains("To apply:"));
  menu.choose("Upscaling", "AnimeJaNai (recommended)");
  // The model that plays, neither softer nor crisper: nothing to reload.
  CHECK_FALSE(menu.text().contains("To apply:"));
  CHECK(menu.running == settings);
}

}  // namespace kirari::app::play
