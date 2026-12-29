// The settings menu at the widths it takes: whatever the language, the interface scale and the length of a
// text, its buttons, boxes and lists stay inside their box.
#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_vector.hpp>

#include "../../support/eventually.h"
#include "../../support/scratch_dir.h"
#include "app/play/i18n/i18n.h"
#include "app/play/session/episode_name.h"
#include "app/play/session/list_accounts.h"
#include "app/play/session/list_tracker.h"
#include "app/play/session/series_folders.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings.h"
#include "app/play/system/update_install.h"
#include "app/play/system/updater.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/model_choice.h"
#include "panel_rig.h"

namespace kirari::app::play {
namespace {

using test::PanelRig;
using test::RigWindow;

// The language of the menu for a scope.
struct Speaks {
  explicit Speaks(i18n::Language language) { i18n::set_language(language); }
  ~Speaks() { i18n::set_language(i18n::Language::English); }
  Speaks(const Speaks&) = delete;
  Speaks& operator=(const Speaks&) = delete;
};

i18n::Language any_language() {
  return GENERATE(i18n::Language::English, i18n::Language::French);
}

// The default panel over a video, and the narrowest one (520 points), at 100 and 150 %. Tall enough for every
// box to be on screen; the page's scrollbar, absent then, is taken off the width.
RigWindow any_window() {
  return GENERATE(RigWindow{.size = {1912.0F, 3000.0F}, .scale = 1.0F},
                  RigWindow{.size = {548.0F, 3000.0F}, .scale = 1.0F},
                  RigWindow{.size = {2868.0F, 4500.0F}, .scale = 1.5F},
                  RigWindow{.size = {822.0F, 4500.0F}, .scale = 1.5F});
}

// A machine that shows every row of the menu, with names as long as a system gives them.
SettingsChoices everything() {
  SettingsChoices choices;
  choices.source_width = 1920;
  choices.source_height = 1080;
  choices.source_fps = 24000.0 / 1001.0;
  choices.source_rate = {.num = 24000, .den = 1001};
  choices.display_hz = 144.0;
  choices.display_height = 1440;
  choices.display_width = 2560;
  choices.display_vrr = true;
  choices.display_oled = true;
  choices.machine_tier = static_cast<int>(Tier::Quality);
  choices.models = {std::string(kDefaultModelFile)};
  choices.default_model = kDefaultModelFile;
  choices.rife_available = true;
  choices.distil_drba_available = true;
  choices.gmfss_versions = {GmfssVersion::FortunaUnion, GmfssVersion::AnimeRun};
  choices.rife_models = {std::string(kRife422LiteFile), std::string(kRife425File)};
  choices.default_rife_model = kRife425File;
  choices.engine_in_use = core::EngineId::Cuda;
  choices.switchable = {core::EngineId::Cuda, core::EngineId::Vulkan};
  choices.span_tiers.quality = true;
  choices.auto_peak = 1000;
  choices.gpu_name = "NVIDIA GeForce RTX 4070 Ti SUPER Founders Edition";
  choices.gpus = {choices.gpu_name, "Intel(R) UHD Graphics 770 (Raptor Lake-S GT1)"};
  choices.audio_outputs = {{.name = "Starship/Matisse HD Audio Controller, Analog Stereo (front panel)",
                            .channels = 2,
                            .is_default = true},
                           {.name = "WH-1000XM5 Hands-Free Headset of the living room", .channels = 2}};
  return choices;
}

// Every setting away from its default: a changed one is written in bold, which is wider.
PlaySettings all_changed() {
  PlaySettings s;
  s.preset = Preset::Custom;
  s.reduce_motion = !s.reduce_motion;
  s.autoplay_next = !s.autoplay_next;
  s.skip_button = !s.skip_button;
  s.auto_skip = !s.auto_skip;
  s.seek_previews = !s.seek_previews;
  s.stats.fps = !s.stats.fps;
  s.stats.pairs = !s.stats.pairs;
  s.stats.chain = !s.stats.chain;
  s.online_themes = !s.online_themes;
  s.animethemes = !s.animethemes;
  s.discord = !s.discord;
  s.kernel_check = !s.kernel_check;
  s.card_clock = !s.card_clock;
  s.deband = !s.deband;
  s.oled_care = !s.oled_care;
  s.steady_cadence = !s.steady_cadence;
  s.restore_lines = !s.restore_lines;
  s.cubic_warp = !s.cubic_warp;
  s.strong_middle = !s.strong_middle;
  s.auto_off = !s.auto_off;
  s.flash_guard = !s.flash_guard;
  s.grade_values.emitters = !s.grade_values.emitters;
  s.audio_night = !s.audio_night;
  s.display_sync = !s.display_sync;
  s.ui_scale = 125;
  s.temporal_fix = TemporalFix::Strong;
  s.span_precision = PrecisionTier::Quality;
  s.gpu = "NVIDIA GeForce RTX 4070 Ti SUPER Founders Edition";
  s.audio_device = "WH-1000XM5 Hands-Free Headset of the living room";
  return s;
}

}  // namespace

TEST_CASE("Menu: nothing goes past the edge of its box", "[app][settings][layout]") {
  const Speaks speaks(any_language());
  const RigWindow window = any_window();
  const bool changed = GENERATE(false, true);
  const PlaySettings settings = changed ? all_changed() : PlaySettings{};
  SettingsChoices choices = everything();
  if (changed) {
    choices.source_file = "/videos/Series/episode.mkv";
    choices.engine_in_use = core::EngineId::Vulkan;
    choices.card_clock_offered = true;
  }
  PanelRig menu(settings, choices, window);
  constexpr std::array<std::pair<int, const char*>, 11> kPages{{{0, "Application"},
                                                                {0, "On screen"},
                                                                {0, "Online"},
                                                                {1, "General"},
                                                                {1, "Upscaling"},
                                                                {1, "Interpolation"},
                                                                {1, "Image"},
                                                                {2, nullptr},
                                                                {3, nullptr},
                                                                {4, nullptr},
                                                                {5, nullptr}}};
  for (const auto& [category, tab] : kPages) {
    CAPTURE(window.size.x, window.scale, category, tab == nullptr ? "" : tab, changed);
    menu.page(category, tab);
    CHECK_THAT(menu.cut(), Catch::Matchers::Equals(std::vector<std::string>{}));
  }
}

TEST_CASE("Menu: the update buttons stay inside their box", "[app][settings][layout]") {
  const Speaks speaks(any_language());
  const RigWindow window = any_window();
  const kirari::test::ScratchDir dir("menu-updates");
  // A copy the player updates itself has "Install now", the others "Skip this version".
  const bool installs = GENERATE(false, true);
  if (installs) std::ofstream(dir / std::string(kPackageMarker)) << "linux-x64\n";
  SettingsChoices choices = everything();
  choices.place = {.executable = dir / "kirari", .home = dir.path(), .app_data = dir.path()};
  choices.place.installs = installs;
  REQUIRE(save_update_state(paths::update_state(dir.path()),
                            {.last_check_unix = 1'766'400'000, .latest_version = "99.13.9"}));
  PanelRig menu(PlaySettings{}, choices, window);
  menu.page(0, "Application");
  CHECK(menu.text().contains(i18n::tr("Download page")));
#ifndef _WIN32
  CHECK(menu.text().contains(installs ? i18n::tr("Install now") : i18n::tr("Skip this version")));
#endif
  CHECK_THAT(menu.cut(), Catch::Matchers::Equals(std::vector<std::string>{}));
}

TEST_CASE("Menu: the folder's series can be changed whatever the length of its title",
          "[app][settings][layout]") {
  const Speaks speaks(any_language());
  const RigWindow window = any_window();
  const std::string title =
      GENERATE(as<std::string>{}, "Bocchi", "Tensei Shitara Slime Datta Ken 2nd Season Part 2",
               "Re:Zero kara Hajimeru Isekai Seikatsu 3rd Season: Shuugeki-hen");
  const kirari::test::ScratchDir dir("menu-lists");
  const std::filesystem::path file = dir / "Series" / "Series - 03.mkv";
  std::filesystem::create_directories(file.parent_path());
  REQUIRE(save_list_accounts(
      dir / "list-accounts.tsv",
      {.anilist = ListAccount{.token = "a", .user = "An account with quite a long name of its own"}}));
  REQUIRE(remember_folder_series(dir / "series.tsv", file.parent_path(),
                                 FolderSeries{.track = true, .anilist_id = 7, .title = title}));
  auto tracker = std::make_shared<ListTracker>(dir.path(), WebQueries{});
  tracker->follow({.file = file, .name = file_episode_name(file), .anilist = true});
  REQUIRE(kirari::test::eventually([&] { return tracker->folder_series().has_value(); }));
  SettingsChoices choices = everything();
  choices.settings_dir = dir.path();
  choices.lists = tracker;
  PlaySettings settings;
  settings.anilist_list = true;
  PanelRig menu(settings, choices, window);
  menu.page(0, "Online");
  CAPTURE(window.size.x, title);
  CHECK(menu.text().contains(i18n::tr("Change")));
  CHECK_THAT(menu.cut(), Catch::Matchers::Equals(std::vector<std::string>{}));
}

}  // namespace kirari::app::play
