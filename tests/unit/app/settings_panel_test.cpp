// The real settings menu, clicked: what goes through at once, what waits for "Apply", what "Discard changes"
// takes back, and what it writes on screen.
#include "app/play/ui/menu/settings_panel.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "../../support/eventually.h"
#include "../../support/machine_lag.h"
#include "../../support/scratch_dir.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/i18n/i18n.h"
#include "app/play/session/user_keys.h"
#include "app/play/settings/paths.h"
#include "app/play/settings/settings.h"
#include "app/play/system/updater.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/menu/host_choices.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_calibration.h"
#include "app/play/ui/menu/settings_languages.h"
#include "app/play/ui/menu/settings_pages.h"
#include "app/play/ui/menu/settings_subtitles.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/chain_shape.h"
#include "chain/plan/model_choice.h"
#include "chain/plan/temporal_fix.h"
#include "core/utf8_path.h"
#include "french_ui.h"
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
  choices.gmfss_versions = {GmfssVersion::FortunaUnion, GmfssVersion::AnimeRun};
  choices.rife_models = {std::string(kRife422LiteFile), std::string(kRife425File)};
  choices.default_rife_model = kRife425File;
  return choices;
}

// The profile of an RX 7900 XTX on this display, measured under Vulkan with the default precision and checks.
MachineCalibration vulkan_profile() {
  const ChainCandidate chain{.span = true, .rife = true, .height = 540};
  return {.chosen = chain,
          .tried = {{.chain = chain, .holds = true, .lost_percent = 0.0, .fps = 144.0, .target_fps = 144.0}},
          .gpu = "RX 7900 XTX",
          .display_height = 1440,
          .version = kCalibrationVersion,
          .models = calibration_models(Tier::Quality, true),
          .engine = "vulkan",
          .display_hz = 144.0};
}

const MenuScreen kScreen{.hz = 144.0, .height = 1440, .width = 2560, .facts = DisplayFacts{}};

// This display's profile, or none, in a folder of settings.
std::filesystem::path settings_folder(const char* name, bool calibrated) {
  const std::filesystem::path dir = kirari::test::scratch_root() / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  if (calibrated) REQUIRE(save_calibration(calibration_file(dir, 1440, 144.0), vulkan_profile()));
  return dir;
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
  menu.press("Interpolation", "##tabs");
  menu.choose("Version", "4.22 lite");
  menu.choose("Engine", "Off##engine");
  CHECK(menu.running.rife_factor == 0);
  SECTION("the level waiting before: \"Apply\" reloads the video with it") {
    menu.choose("Engine", "RIFE");
    CHECK(menu.running.rife_factor == 0);  // the engine loaded is another one: it does not play in its place
    CHECK(menu.text().contains("the RIFE model loads"));
    menu.press(kApply);
    REQUIRE(menu.reopen);
    CHECK(menu.reopen->rife_model == kRife422LiteFile);
    CHECK(menu.reopen->rife_factor >= 2);
  }
  SECTION("the level loaded: it plays at once, and play.toml keeps it") {
    menu.choose("Engine", "RIFE");
    menu.choose("Version", "4.25");
    CHECK(menu.running.rife_factor >= 2);
    CHECK(menu.running.rife_model.empty());
    CHECK_FALSE(menu.text().contains("To apply:"));
  }
}

TEST_CASE("Menu: the GMFSS version, under GMFSS alone and when there is a choice", "[app][settings][panel]") {
  PlaySettings settings = with_preset_chain(PlaySettings{}, episode());
  settings.preset = Preset::Custom;
  settings.motion_engine = MotionEngine::Gmfss;
  SettingsChoices choices = playing(episode(), settings);
  SECTION("another version reloads the video with it") {
    PanelRig menu(settings, choices);
    menu.press("Interpolation", "##tabs");
    menu.choose("Version", "AnimeRun");
    CHECK(menu.running.gmfss_version == GmfssVersion::FortunaUnion);
    CHECK(menu.text().contains("the GMFSS version changes"));
    menu.press(kApply);
    REQUIRE(menu.reopen);
    CHECK(menu.reopen->gmfss_version == GmfssVersion::AnimeRun);
    CHECK(menu.reopen->motion_engine == MotionEngine::Gmfss);
  }
  SECTION("one version installed: nothing to choose") {
    choices.gmfss_versions = {GmfssVersion::FortunaUnion};
    PanelRig menu(settings, choices);
    menu.press("Interpolation", "##tabs");
    CHECK_FALSE(menu.text().contains("GMFSS version"));
  }
  SECTION("another engine: the version is not shown") {
    settings.motion_engine = MotionEngine::Rife;
    PanelRig menu(settings, playing(episode(), settings));
    menu.press("Interpolation", "##tabs");
    CHECK_FALSE(menu.text().contains("GMFSS version"));
  }
}

TEST_CASE("Menu: every value the FPS limit rail gives can be saved", "[app][settings][panel]") {
  for (const double hz : {144.0, 480.0, 500.0, 540.0}) {
    INFO("display at " << hz << " Hz");
    SettingsChoices choices = episode();
    choices.display_hz = hz;
    const PlaySettings settings = with_preset_chain(PlaySettings{}, choices);
    PanelRig menu(settings, playing(choices, settings));
    menu.press("Interpolation", "##tabs");
    int lowest = 0;
    int refused = 0;
    menu.drag_left("FPS limit", [&] {
      if (menu.running.auto_cap > 0) lowest = menu.running.auto_cap;
      if (!validate(menu.running)) ++refused;
      return true;
    });
    CHECK(lowest == kAutoCapMin);  // the whole rail was travelled
    CHECK(refused == 0);
  }
}

TEST_CASE("Menu: the FPS limit just under the display is one step away from its maximum",
          "[app][settings][panel]") {
  for (const double hz : {144.0, 480.0}) {
    INFO("display at " << hz << " Hz");
    SettingsChoices choices = episode();
    choices.display_hz = hz;
    const PlaySettings settings = with_preset_chain(PlaySettings{}, choices);
    REQUIRE(settings.auto_cap == 0);
    PanelRig menu(settings, playing(choices, settings));
    menu.press("Interpolation", "##tabs");
    // Three pixels past the first value: the frame after it is the one where a rail that grows would jump.
    int below = 0;
    menu.drag_left("FPS limit", [&] { return menu.running.auto_cap == 0 || ++below < 3; });
    CHECK(menu.running.auto_cap >= std::lround(hz * 0.96));
  }
}

TEST_CASE("Menu: the Export tab proposes a name and starts once the disk has answered",
          "[app][settings][panel][export]") {
  const kirari::test::ScratchDir dir("export-tab");
  std::ofstream(dir / "episode.mkv") << 'x';
  SettingsChoices choices = episode();
  choices.source_file = dir / "episode.mkv";
  const PlaySettings settings = with_preset_chain(PlaySettings{}, choices);
  PanelRig menu(settings, playing(choices, settings));
  menu.category(5);
  std::filesystem::path output;
  for (int i = 0; i < 500 && output.empty(); ++i) {
    menu.press("Start export");
    for (const Input& input : menu.actions)
      if (const auto* start = std::get_if<StartExport>(&input)) output = start->job.output;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  CHECK(output.parent_path() == dir.path());
  CHECK(core::to_utf8(output.filename()).starts_with("episode [kirari "));
}

TEST_CASE("Menu: \"Discard changes\" takes an Auto stage box back with the chain it rebuilds",
          "[app][settings][panel]") {
  const PlaySettings settings = with_preset_chain(PlaySettings{}, episode());
  REQUIRE(settings.preset == Preset::Auto);
  REQUIRE(settings.upscale);
  PanelRig menu(settings, playing(episode(), settings));
  menu.press("Auto: sharper picture", "##auto");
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

TEST_CASE("Menu: the working resolution is that of the chain shown, with upscaling or without",
          "[app][settings][panel]") {
  PlaySettings playing;
  playing.upscale = GENERATE(true, false);
  SettingsChoices choices = episode();
  choices.models = {std::string(kDefaultModelFile)};
  choices.default_model = kDefaultModelFile;
  PanelRig menu(playing, choices);
  menu.page(1, "Upscaling");
  menu.choose("Resolution", "480p");
  menu.press(kApply);
  REQUIRE(menu.reopen);
  CHECK(menu.reopen->upscale == playing.upscale);
  // The other one keeps its value.
  CHECK(menu.reopen->work_height == (playing.upscale ? 480 : playing.work_height));
  CHECK(menu.reopen->work_height_off == (playing.upscale ? playing.work_height_off : 480));
}

TEST_CASE("Menu: a right click takes back CUDA's precision and the interface's language",
          "[app][settings][panel]") {
  PlaySettings playing;
  playing.span_precision = PrecisionTier::Quality;
  playing.language = "en";
  SettingsChoices choices = episode();
  choices.models = {std::string(kDefaultModelFile)};
  choices.default_model = kDefaultModelFile;
  choices.engine_in_use = core::EngineId::Cuda;
  choices.span_tiers.quality = true;
  // Tall enough for the box of the precision, at the bottom of its page, to be on screen.
  PanelRig menu(playing, choices, test::RigWindow{.size = {1912.0F, 3000.0F}});
  menu.page(1, "Upscaling");
  menu.reset("Precision", "##filter");
  menu.press(kApply);
  REQUIRE(menu.reopen);
  CHECK(menu.reopen->span_precision == PrecisionTier::Balanced);
  menu.page(0, "Application");
  menu.reset("Language");
  CHECK(menu.running.language == PlaySettings{}.language);
}

// The wizard's "HDR colours" turns the grade off for good: the menu gives it back, and says why its sliders
// do nothing meanwhile.
TEST_CASE("Menu: the anime grade has its box, and greys its settings when it is off",
          "[app][settings][panel]") {
  constexpr std::string_view kGreyed = "Greyed out: the anime grade is off";
  PlaySettings settings;
  settings.grade = false;
  settings.grade_values.anime_saturation = 80;
  settings.look_contrast = 40;
  SettingsChoices choices = episode();
  choices.hdr_output = true;
  PanelRig menu(settings, choices);
  menu.page(1, "Image");
  CHECK(menu.text().contains(kGreyed));
  const auto move_all = [&menu] {
    menu.press("Defaults##couleurs");
    menu.press("Defaults##lut");
    menu.press("Bright lights (experimental)");
  };
  move_all();
  CHECK(menu.running == settings);
  menu.press("Anime grade");
  CHECK(menu.running.grade);
  CHECK_FALSE(menu.reopen);
  CHECK_FALSE(menu.text().contains(kGreyed));
  move_all();
  CHECK(menu.running.grade_values.anime_saturation == PlaySettings{}.grade_values.anime_saturation);
  CHECK(menu.running.look_contrast == PlaySettings{}.look_contrast);
  CHECK(menu.running.grade_values.emitters);
  // An HDR source is not graded, box ticked or not.
  menu.choices.source_hdr = true;
  menu.press("Anime grade");
  CHECK(menu.running.grade);
}

// Vulkan stands in for a CUDA this card does not play: picking it there is how to give CUDA up.
TEST_CASE("Menu: on the home screen, the engine shown can be chosen in place of the preferred one",
          "[app][settings][panel]") {
  SettingsChoices home = episode();
  home.no_video = true;
  home.engine_in_use = core::EngineId::Vulkan;
  home.engine_note = "why CUDA does not play";
  home.switchable = {core::EngineId::Vulkan};
  SECTION("Vulkan alone here: named, with the reason") {
    PanelRig menu({}, home);
    menu.page(1, "General");
    CHECK(menu.text().contains("Vulkan"));
    CHECK(menu.text().contains(home.engine_note));
  }
  SECTION("an RTX elsewhere in the machine") {
    home.switchable.push_back(core::EngineId::Cuda);
    const core::EngineId picked = GENERATE(core::EngineId::Vulkan, core::EngineId::Cuda);
    PanelRig menu({}, home);
    menu.page(1, "General");
    menu.choose("Backend", std::string(engine_label(picked)).c_str());
    REQUIRE(menu.actions.size() == 1);
    const auto* use = std::get_if<UseEngine>(menu.actions.data());
    REQUIRE(use != nullptr);
    CHECK(use->id == picked);
  }
}

// The setting keeps the card's name: a second line of the same name could not mean the second card.
TEST_CASE("Menu: two graphics cards of the same model are listed once", "[app][settings][panel]") {
  SettingsChoices choices = episode();
  choices.gpus = {"GeForce RTX 4090", "GeForce RTX 4090", "UHD Graphics 770"};
  SECTION("next to another card") {
    PanelRig menu(PlaySettings{}, choices);
    menu.press("##Graphics card");
    const std::string listed = menu.text();
    const std::size_t first = listed.find("GeForce RTX 4090");
    REQUIRE(first != std::string::npos);
    CHECK(listed.find("GeForce RTX 4090", first + 1) == std::string::npos);
  }
  SECTION("alone, there is nothing to choose") {
    choices.gpus.pop_back();
    PanelRig menu(PlaySettings{}, choices);
    CHECK_FALSE(menu.text().contains("Graphics card"));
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
  menu.press("Upscaling", "##tabs");
  menu.choose("Engine", other);
  REQUIRE(menu.text().contains("To apply:"));
  menu.choose("Engine", "AnimeJaNai");
  // The model that plays, neither softer nor crisper: nothing to reload.
  CHECK_FALSE(menu.text().contains("To apply:"));
  CHECK(menu.running == settings);
}

TEST_CASE("Menu: the Calibration box reads the profile a calibration has just written",
          "[app][settings][panel]") {
  const std::filesystem::path dir = settings_folder("kirari-menu-calibration", false);
  SettingsChoices home = episode();
  home.no_video = true;
  home.settings_dir = dir;
  home.calibration_host = {.gpu = "RX 7900 XTX"};
  fill_screen_choices(home, kScreen);
  PanelRig menu(with_preset_chain(PlaySettings{}, home), home);
  REQUIRE(menu.text().contains("Not calibrated on this display yet"));
  menu.press("Calibrate now");
  CHECK(std::ranges::any_of(
      menu.actions, [](const Input& input) { return std::holds_alternative<StartCalibration>(input); }));
  // The calibration screen, or the assistant, writes the profile; the home screen then fills the choices
  // again under the menu, which stayed open.
  REQUIRE(save_calibration(calibration_file(dir, 1440, 144.0), vulkan_profile()));
  fill_screen_choices(menu.choices, kScreen);
  const std::string text = menu.text();
  CHECK(text.contains("Auto (calibrated)"));
  CHECK_FALSE(text.contains("Not calibrated on this display yet"));
  CHECK(text.contains("Up to date"));
  CHECK(text.contains("144.0 / 144"));  // the row of its trial
  std::filesystem::remove_all(dir);
}

TEST_CASE("Menu: the Auto line follows a Vulkan profile only as playback does", "[app][settings][panel]") {
  const std::filesystem::path dir = settings_folder("kirari-menu-auto-line", true);
  SettingsChoices choices = episode();
  choices.settings_dir = dir;
  choices.calibration_host = {.gpu = "RX 7900 XTX"};
  fill_screen_choices(choices, kScreen);
  PlaySettings settings;
  settings.kernel_check = GENERATE(true, false);
  settings.fast_precision = GENERATE(true, false);
  CAPTURE(settings.kernel_check, settings.fast_precision);
  // What playback builds: machine_playing compares the profile with these two settings.
  CalibrationHost host = choices.calibration_host;
  host.kernel_check = settings.kernel_check;
  host.fast_precision = settings.fast_precision;
  const Machine machine{.tier = Tier::Quality,
                        .display_height = 1440,
                        .display_hz = 144.0,
                        .calibrated = calibrated_chain(dir, host),
                        .display_width = 2560};
  const ChainSettings played =
      apply_preset(settings, machine, {.width = 1920, .height = 1080, .fps = 24000.0 / 1001.0});
  settings = with_chain(settings, played);
  CHECK(with_preset_chain(settings, choices) == settings);
  PanelRig menu(settings, playing(choices, settings));
  CHECK(menu.text().contains("Auto (calibrated)") == machine.calibrated.has_value());
  CHECK(menu.text().contains("Auto plays the settings estimated") == !machine.calibrated.has_value());
  std::filesystem::remove_all(dir);
}

// UPower that no longer answers: the video stopped at each question.
TEST_CASE("Menu: a battery slow to answer does not hold the window's thread", "[app][settings][panel]") {
  PanelRig menu(PlaySettings{}, SettingsChoices{});
  std::atomic<int> asked = 0;
  CalibrationNote note{.battery = BatteryWatch([&asked] {
                         ++asked;
                         std::this_thread::sleep_for(std::chrono::milliseconds(600));
                         return true;
                       })};
  PlaySettings draft;
  std::vector<Input> actions;
  const auto draw = [&] {
    ImGui::NewFrame();
    ImGui::Begin("Calibration box");
    calibration_rows(draft, SettingsChoices{}, note, actions);
    ImGui::End();
    ImGui::EndFrame();
  };
  const kirari::test::MachineLag lag;
  const auto from = std::chrono::steady_clock::now();
  draw();
  CHECK(std::chrono::steady_clock::now() - from < std::chrono::milliseconds(300) + lag.total());
  CHECK(note.battery.waiting());
  CHECK(kirari::test::eventually([&] {
    draw();
    return note.battery.on_battery();
  }));
  CHECK_FALSE(note.battery.waiting());
  CHECK(asked == 1);  // a question every few seconds, not one per frame
}

TEST_CASE("Menu: \"Calibrate now\" can be pressed while a video is prepared", "[app][settings][panel]") {
  SettingsChoices choices = episode();
  choices.preparing = true;
  PanelRig menu(with_preset_chain(PlaySettings{}, choices), choices);
  menu.press("Calibrate now");
  CHECK(std::ranges::any_of(
      menu.actions, [](const Input& input) { return std::holds_alternative<StartCalibration>(input); }));
}

#ifdef __linux__  // elsewhere, the action writes to the system's registration
// Paused, the menu is drawn again only while it is busy: a task that did not count left "Working…" on screen.
TEST_CASE("Menu: an action of the Application page keeps the menu drawn until its answer shows",
          "[app][settings][panel]") {
  const kirari::test::ScratchDir home("menu-registration");
  SettingsChoices choices = episode();
  choices.place = {.executable = home / "kirari", .home = home.path(), .app_data = home.path()};
  PanelRig menu(PlaySettings{}, choices);
  menu.page(0, "Application");
  // The page the menu opened on asked for the battery: its answer comes from another thread.
  REQUIRE(kirari::test::eventually([&] {
    menu.round();
    return !menu.panel.busy();
  }));
  menu.asked_frames = false;
  menu.press("Remove from \"Open with\"");
  CHECK(menu.asked_frames);
  // Another page meanwhile: the answer is taken all the same, and the menu rests.
  menu.page(1, "Image");
  CHECK(kirari::test::eventually([&] {
    menu.round();
    return !menu.panel.busy();
  }));
  menu.page(0, "Application");
  CHECK(menu.text().contains("nothing to remove"));
}
#endif

#ifndef _WIN32  // a named pipe holds the task until the test opens its other end
// The player draws a paused menu only while it is busy; a task often ends between two of these frames.
TEST_CASE("Menu: paused, the answer of a task that ends between two frames is drawn",
          "[app][settings][panel]") {
  const kirari::test::ScratchDir dir("menu-sync");
  SettingsChoices choices = episode();
  choices.source_file = dir / "ep.mkv";
  choices.subtitle_file = dir / "ep.srt";
  std::ofstream(choices.subtitle_file) << "1\n00:00:01,000 --> 00:00:02,000\nHello\n";
  REQUIRE(mkfifo(choices.source_file.c_str(), 0600) == 0);
  PanelRig menu(PlaySettings{}, choices);
  menu.page(3, nullptr);
  menu.press("Sync to the audio");
  std::string drawn = menu.text();
  REQUIRE(drawn.contains("Syncing to the audio"));
  int end = -1;
  REQUIRE(kirari::test::eventually([&] {
    end = open(choices.source_file.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC);
    return end >= 0;
  }));
  close(end);
  CHECK(kirari::test::eventually([&] {
    if (!menu.panel.busy()) return true;
    drawn = menu.text();
    return false;
  }));
  CHECK_FALSE(drawn.contains("Syncing to the audio"));
}
#endif

TEST_CASE("Menu: the subtitles' style applies at once and goes back whole", "[app][settings][panel]") {
  SettingsChoices choices = episode();
  choices.subtitle_styled = true;
  const PlaySettings settings = with_preset_chain(PlaySettings{}, choices);
  PanelRig menu(settings, playing(choices, settings));
  menu.panel.show(Page::Subtitles);
  for (int i = 0; i < 4; ++i) menu.round();
  const auto style = [&]() -> const subs::SubtitleStyle& { return menu.running.subtitle_style; };
  // A styled track: the page says why the rest of the box changes nothing yet.
  CHECK(menu.text().contains("This track is styled (ASS)"));
  menu.press("All dialogue", "##Apply to");
  CHECK(style().on_styled);
  CHECK_FALSE(menu.text().contains("This track is styled (ASS)"));
  menu.press("Bold");
  CHECK_FALSE(style().bold);
  CHECK(menu.text().contains("Undo: Bold"));
  CHECK_FALSE(menu.reopen);
  menu.press("Reset the style");
  CHECK(style() == subs::SubtitleStyle{});
  CHECK(menu.text().contains("Undo: Reset the style"));
}

TEST_CASE("Menu: a font the system no longer has stays chosen and says so", "[app][settings][panel]") {
  PlaySettings settings = with_preset_chain(PlaySettings{}, episode());
  settings.subtitle_style.font = "No Such Family 7F3A";
  PanelRig menu(settings, playing(episode(), settings));
  menu.panel.show(Page::Subtitles);
  REQUIRE(kirari::test::eventually([&] { return menu.text().contains("(not found)"); }));
  CHECK(menu.running.subtitle_style.font == "No Such Family 7F3A");
  menu.press("Reset the style");
  CHECK(menu.running.subtitle_style.font.empty());
}

// The panel takes it each time it draws, whatever the page.
TEST_CASE("Menu: the delay the subtitle sync finds goes into the settings once", "[app][settings][panel]") {
  PanelRig menu(PlaySettings{},
                SettingsChoices{});  // the menu's state, where "Undo" reads the setting's name
  SubtitleSyncNote sync{.job = SubtitleSyncJob([](const std::filesystem::path&, const std::filesystem::path&,
                                                  const std::stop_token&) {
                          return audio::OffsetFound{.offset_us = 1'500'000};
                        }),
                        .file = "ep.srt",
                        .text = {}};
  PlaySettings draft;
  sync.job.start("ep.mkv", "ep.srt");
  REQUIRE(kirari::test::eventually([&] { return !sync.job.running(); }));
  SECTION("for the subtitles it was asked for") {
    take_sync(draft, "ep.srt", sync);
    CHECK(draft.subtitle_delay_ms == 1500);
    CHECK_FALSE(sync.text.empty());
    CHECK(panel::state().changed_label == "Delay");
    draft.subtitle_delay_ms = 0;  // "Undo": not set again
    take_sync(draft, "ep.srt", sync);
    CHECK(draft.subtitle_delay_ms == 0);
  }
  SECTION("not for others chosen meanwhile") {
    take_sync(draft, "other.srt", sync);
    CHECK(draft.subtitle_delay_ms == 0);
    CHECK(sync.text.empty());
  }
}

TEST_CASE("Menu: the audio delay names its device when it is not connected", "[app][settings][panel]") {
  PlaySettings settings;
  settings.audio_device = "Headphones";
  SettingsChoices choices = episode();
  choices.audio_outputs = {{.name = "Speakers", .channels = 2, .is_default = true}};
  const bool connected = GENERATE(false, true);
  if (connected) choices.audio_outputs.push_back({.name = "Headphones", .channels = 2});
  PanelRig menu(settings, choices);
  menu.category(2);
  const std::string shown = menu.text();
  REQUIRE(shown.contains("Audio delay"));
  CHECK(shown.contains("Audio delay of Headphones, which is not connected") == !connected);
}

TEST_CASE("Menu: \"Undo\" names the setting that was changed", "[app][settings][panel]") {
  const PlaySettings settings = with_preset_chain(PlaySettings{}, episode());
  PanelRig menu(settings, playing(episode(), settings));
  SECTION("an Auto stage box, which rebuilds the chain") {
    menu.press("Auto: sharper picture", "##auto");
    CHECK(menu.text().contains("Undo: Auto: sharper picture"));
  }
  SECTION("\"Reset all settings\"") {
    menu.running.sharpness = 40;
    menu.open();
    menu.category(0);
    menu.press("Reset all settings");
    menu.press("Yes, reset everything");
    REQUIRE(menu.reopen);
    CHECK(menu.reopen->sharpness == PlaySettings{}.sharpness);
    CHECK(menu.text().contains("Undo: Reset all settings"));
  }
}

TEST_CASE("Menu: the strengths of the stabilization agree with it in French", "[app][settings][panel]") {
  const FrenchUi french;
  PlaySettings settings;
  PanelRig menu(settings, playing(episode(), settings));
  menu.category(1);
  menu.press(i18n::tr("Upscaling"), "##tabs");
  const std::string shown = menu.text();
  for (const char* name : {"Aucune", "Légère", "Normale", "Forte"})
    CHECK(shown.contains(std::format("[ {} ]", name)));
}

TEST_CASE("Menu: the statistics name the key [keys] binds to them", "[app][settings][panel]") {
  struct DefaultKeys {
    ~DefaultKeys() { apply_user_keys(""); }
  };
  const DefaultKeys back{};
  const auto page = [](std::string_view user_toml) {
    apply_user_keys(user_toml);
    PanelRig menu({}, episode());
    menu.category(0);
    menu.press("On screen", "##tabs");
    return menu.text();
  };
  CHECK(page("").contains("All statistics (Tab)"));
  CHECK(page("[keys]\ntoggle_osd = \"F1\"\n").contains("All statistics (F1)"));
  const std::string unbound = page("[keys]\ntoggle_osd = \"\"\n");
  CHECK(unbound.contains("All statistics"));
  CHECK_FALSE(unbound.contains("All statistics ("));
}

// The disk answers after the frame that asked it: the menu is gone by then, or shows another page.
TEST_CASE("Menu: a folder typed just before leaving its page is taken all the same",
          "[app][settings][panel]") {
  const kirari::test::ScratchDir dir("typed-folder");
  const std::string folder = core::to_utf8(dir.path());
  PlaySettings settings;
  settings.subtitle_delay_ms = 250;
  PanelRig menu(settings, SettingsChoices{});
  menu.category(0);
  menu.type("##captures", folder.c_str());
  REQUIRE(menu.running.screenshot_dir.empty());
  SECTION("closed") {
    menu.panel.close();
  }
  SECTION("closed, then opened again on another page") {
    menu.open();
    menu.category(2);
  }
  SECTION("on another page") {
    menu.category(2);
  }
  CHECK(kirari::test::eventually([&] {
    menu.round();
    return menu.running.screenshot_dir == folder;
  }));
  CHECK(menu.running.subtitle_delay_ms == 250);
  // Opened again, the field shows the folder in service.
  menu.open();
  menu.category(0);
  CHECK(menu.running.screenshot_dir == folder);
}

TEST_CASE("Menu: a folder refused after the menu closed says why when it opens again",
          "[app][settings][panel]") {
  const kirari::test::ScratchDir dir("typed-refused");
  std::ofstream(dir / "file.txt") << 'x';
  PanelRig menu(PlaySettings{}, SettingsChoices{});
  menu.category(0);
  menu.type("##captures", core::to_utf8(dir / "file.txt").c_str());
  menu.panel.close();
  // Read past the closing, without the menu.
  CHECK_FALSE(kirari::test::eventually(
      [&] {
        menu.round();
        return !menu.running.screenshot_dir.empty();
      },
      std::chrono::milliseconds(500)));
  menu.open();
  menu.category(0);
  CHECK(menu.text().contains("This is a file, not a folder."));
  CHECK(menu.running.screenshot_dir.empty());
}

TEST_CASE("Menu: a few short choices stay side by side as buttons, in both languages",
          "[app][settings][panel]") {
  const bool in_french = GENERATE(false, true);
  std::optional<FrenchUi> french;
  if (in_french) french.emplace();
  const float width = GENERATE(700.0F, 1100.0F, 1440.0F, 1920.0F);
  CAPTURE(in_french, width);
  PlaySettings playing;
  playing.preset = Preset::Custom;
  playing.model = std::string(kSpanCatalogue[3]);
  playing.rife_factor = 2;
  SettingsChoices choices = episode();
  choices.models.assign(kSpanCatalogue.begin(), kSpanCatalogue.end());
  choices.default_model = kDefaultModelFile;
  choices.rife_models = {std::string(kRife422LiteFile), std::string(kRife425File)};
  choices.rife_available = true;
  PanelRig menu(playing, choices, test::RigWindow{.size = {width, 810.0F}});
  const auto buttons = [&](std::initializer_list<const char*> names) {
    std::string row;
    for (const char* name : names) row += std::format("{}[ {} ]", row.empty() ? "" : " ", i18n::tr(name));
    INFO(row);
    CHECK(menu.text().contains(row));
  };
  menu.page(1, i18n::tr("General"));
  buttons({"Auto", "On", "Off"});
  menu.page(1, i18n::tr("Upscaling"));
  buttons({"Performance", "Balanced"});
  buttons({"Standard", "Sharper"});
  menu.page(1, i18n::tr("Interpolation"));
  buttons({"Steady", "Highest rate"});
}

TEST_CASE("Menu: back on Stable, or its defaults, a test version is no longer offered",
          "[app][settings][panel]") {
  const kirari::test::ScratchDir home("menu-channel");
  const std::filesystem::path file = paths::update_state(home.path());
  REQUIRE(save_update_state(file, {.latest_version = "99.0.0-rc.2"}));
  PlaySettings playing;
  playing.update_mode = UpdateMode::Never;  // no check: the change alone is judged
  playing.update_channel = UpdateChannel::Test;
  SettingsChoices choices = episode();
  choices.place = {.executable = home / "kirari", .home = home.path(), .app_data = home.path()};
  PanelRig menu(playing, choices);
  menu.page(0, "Application");
  REQUIRE(menu.text().contains("99.0.0-rc.2"));
  SECTION("by its button") {
    menu.choose("Versions offered", "Stable##channel");
  }
  SECTION("by a reset") {
    menu.reset("Versions offered");
  }
  CHECK(menu.running.update_channel == UpdateChannel::Stable);
  CHECK_FALSE(menu.text().contains("99.0.0-rc.2"));
  CHECK(load_update_state(file).latest_version.empty());
}

TEST_CASE("Menu: a press on a button of AnimeJaNai changes its variant, not its lines",
          "[app][settings][panel]") {
  PlaySettings playing;
  playing.preset = Preset::Custom;
  playing.model = std::string(kSpanCatalogue[3]);
  SettingsChoices choices = episode();
  choices.models.assign(kSpanCatalogue.begin(), kSpanCatalogue.end());
  choices.default_model = kDefaultModelFile;
  PanelRig menu(playing, choices);
  menu.page(1, "Upscaling");
  menu.press("Balanced", "##Variant");
  menu.press(kApply);
  REQUIRE(menu.reopen);
  CHECK(menu.reopen->model == kSpanCatalogue[2]);
}

TEST_CASE("Menu: a press on a swatch takes its accent", "[app][settings][panel]") {
  PanelRig menu(PlaySettings{}, SettingsChoices{});
  menu.page(0, "Application");
  // The theme's own colour, blue and violet: cyan is the theme's, shown once.
  menu.press_swatch("Accent", 2);
  CHECK(menu.running.accent == AccentColor::Violet);
  CHECK(menu.text().contains("Violet"));
}

}  // namespace kirari::app::play
