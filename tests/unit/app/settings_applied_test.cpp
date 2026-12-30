// The menu's settings are applied or announced, never lost.
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/live/chain.h"
#include "app/play/player/options.h"
#include "app/play/settings/settings.h"
#include "app/play/settings/settings_options.h"

namespace kirari::app::play {

TEST_CASE("D50-08: a language preference reloads the video to choose the tracks again", "[app][settings]") {
  const PlaySettings running;
  PlaySettings wanted = running;
  wanted.language_version = running.language_version == LanguageVersion::Original ? LanguageVersion::Dubbed
                                                                                  : LanguageVersion::Original;
  wanted.language_presets = language_presets_for(wanted.own_language, wanted.language_version);
  const Change change = change_between(running, wanted, true);
  CHECK(change.cost == ChangeCost::Reopen);
  CHECK(change.reason.contains("tracks are chosen again"));
  CHECK(live_part(running, wanted, true).language_version == running.language_version);
}

TEST_CASE("Trials are read back and reloaded", "[app][settings]") {
  const PlaySettings started;
  CHECK(started.experimental.sharp1_winograd);
  PlaySettings wanted = started;
  wanted.experimental.sharp1_winograd = false;
  CHECK(change_between(started, wanted, true).cost == ChangeCost::Reopen);
  CHECK(live_part(started, wanted, true).experimental == started.experimental);
  CHECK(follow_running(wanted, started, started).experimental == wanted.experimental);
  const auto reparsed = parse_settings(format_settings(wanted));
  REQUIRE(reparsed);
  CHECK(reparsed->experimental == wanted.experimental);
}

TEST_CASE("An old play.toml with fast GMFlow reads back, the key ignored", "[app][settings]") {
  // Fast GMFlow became the default: the box and the experimental.gmflow_fast key were removed.
  const auto legacy = parse_settings(R"toml(version = 2
[experimental]
gmflow_fast = true
sharp1_winograd = false
)toml");
  REQUIRE(legacy);
  CHECK_FALSE(legacy->experimental.sharp1_winograd);
  CHECK(format_settings(*legacy).find("gmflow_fast") == std::string::npos);
}

TEST_CASE("An old play.toml with GMFSS's composite tail reads back, the key ignored", "[app][settings]") {
  // Nothing set GMFSS's composed tail any more: the experimental.gmfss_folded_tail box is removed.
  const auto legacy = parse_settings(R"toml(version = 2
[experimental]
gmfss_folded_tail = false
sharp1_winograd = false
)toml");
  REQUIRE(legacy);
  CHECK_FALSE(legacy->experimental.sharp1_winograd);
  CHECK(format_settings(*legacy).find("gmfss_folded_tail") == std::string::npos);
}

TEST_CASE("The old NVOF settings can no longer enable the map or the overlays", "[app][settings]") {
  const auto legacy = parse_settings(R"toml(
[interpolation]
layers = true
background_plate = true
[experimental]
fused_layers = true
nvof_layer_guard = true
guided_glows = true
map_effects = true
effect_glow = true
)toml");
  REQUIRE(legacy);
  CHECK(legacy->experimental == PlaySettings{}.experimental);
  const auto saved = format_settings(*legacy);
  CHECK(saved.find("background_plate") == std::string::npos);
  CHECK(saved.find("layers") == std::string::npos);
  CHECK(saved.find("nvof_layer_guard") == std::string::npos);
  CHECK(saved.find("map_effects") == std::string::npos);
  CHECK(saved.find("guided_glows") == std::string::npos);
}

// Each setting the menu changes is applied live, or announced by "Apply" (the reopening): never neither,
// otherwise it is lost when the panel closes.
TEST_CASE("Menu settings: \"Restore features\", the map and the fused engines are not lost",
          "[app][settings]") {
  PlaySettings running;
  running.rife_factor = 0;

  PlaySettings lines = running;
  lines.restore_lines = false;
  CHECK(change_between(running, lines, true).cost == ChangeCost::Reopen);

  // The card is only chosen at launch: "Apply" restarts the player on the video, and says so.
  PlaySettings card = running;
  card.gpu = "Another card";
  CHECK(live_part(running, card, true).gpu == running.gpu);
  const Change restart = change_between(running, card, true);
  CHECK(restart.cost == ChangeCost::Restart);
  CHECK_FALSE(restart.reason.empty());

  // Without interpolation, nothing to reload: both fused settings go live.
  PlaySettings fused = running;
  fused.rife_fused = false;
  fused.drba_fused = false;
  const PlaySettings applied = live_part(running, fused, true);
  CHECK_FALSE(applied.rife_fused);
  CHECK_FALSE(applied.drba_fused);
  CHECK(change_between(applied, fused, true).cost != ChangeCost::Reopen);

  // With RIFE, changing it reopens playback and says so.
  running.rife_factor = 3;
  PlaySettings whole = running;
  whole.rife_fused = false;
  CHECK(change_between(running, whole, true).cost == ChangeCost::Reopen);
}

// `--rife` cuts auto mode for playback; play.toml keeps the file's auto mode.
TEST_CASE("Home: fixed ×2 chosen instead of Auto ×3, RIFE not loaded, is applied", "[app][settings]") {
  const PlaySettings running;  // default play.toml: Auto, ×3
  PlaySettings draft = running;
  draft.rife_auto = false;
  draft.rife_factor = 2;
  const PlaySettings live = live_part(running, draft, false);
  CHECK(live.rife_factor == 2);
  CHECK_FALSE(live.rife_auto);
  CHECK(change_between(live, draft, false).cost == ChangeCost::None);  // nothing stays pending
  // From nothing to ×2 without an engine: loading stays announced, the multiplier is not set live.
  PlaySettings off = running;
  off.rife_factor = 0;
  PlaySettings on = off;
  on.rife_factor = 2;
  CHECK(live_part(off, on, false).rife_factor == 0);
  CHECK(change_between(off, on, false).cost == ChangeCost::Reopen);
}

TEST_CASE("The --rife option does not save the auto mode's cut", "[app][settings]") {
  PlaySettings from_file;
  from_file.rife_auto = true;
  from_file.rife_factor = 4;
  PlayOptions options;
  options.rife_factor = 3;
  options.rife_factor_den = 1;
  options.given.push_back("--rife");
  const PlaySettings started = settings_for(from_file, options);
  REQUIRE_FALSE(started.rife_auto);
  const PlaySettings saved = settings_to_save(started, from_file, started, options);
  CHECK(saved.rife_auto);
  CHECK(saved.rife_factor == 4);
}

}  // namespace kirari::app::play

namespace kirari::app::play {
namespace {

// Each setting the menu changes comes out of live_part (applied, therefore saved) or of change_between
// ("Apply" reopens it); none is lost when the panel closes. The exceptions are stated: what the menu does not
// change itself.
TEST_CASE("Each menu setting is applied or announced", "[app][settings]") {
  PlaySettings base;
  base.rife_factor = 3;
  base.rife_auto = false;
  using Mutation = void (*)(PlaySettings&);
  const std::vector<std::pair<std::string_view, Mutation>> changes{
      {"preset", [](PlaySettings& s) { s.preset = Preset::Custom; }},
      {"upscale", [](PlaySettings& s) { s.upscale = false; }},
      {"restore_lines", [](PlaySettings& s) { s.restore_lines = false; }},
      {"model", [](PlaySettings& s) { s.model = "other.onnx"; }},
      {"work_height", [](PlaySettings& s) { s.work_height = 540; }},
      {"work_height_off", [](PlaySettings& s) { s.work_height_off = 540; }},
      {"downscale", [](PlaySettings& s) { s.downscale = Downscale::Spline36; }},
      {"rife_model", [](PlaySettings& s) { s.rife_model = "other.onnx"; }},
      {"gmfss_version", [](PlaySettings& s) { s.gmfss_version = GmfssVersion::AnimeRun; }},
      {"motion_engine", [](PlaySettings& s) { s.motion_engine = MotionEngine::DistilDrba; }},
      {"keep_poses", [](PlaySettings& s) { s.keep_poses = !s.keep_poses; }},
      {"smooth_drawings", [](PlaySettings& s) { s.smooth_drawings = !s.smooth_drawings; }},
      {"cubic_warp", [](PlaySettings& s) { s.cubic_warp = !s.cubic_warp; }},
      {"auto_off", [](PlaySettings& s) { s.auto_off = !s.auto_off; }},
      {"strong_middle", [](PlaySettings& s) { s.strong_middle = !s.strong_middle; }},
      {"span_precision", [](PlaySettings& s) { s.span_precision = PrecisionTier::Quality; }},
      {"final_scaler", [](PlaySettings& s) { s.final_scaler = FinalScaler::EwaLanczos; }},
      {"deband", [](PlaySettings& s) { s.deband = !s.deband; }},
      {"trim_bars", [](PlaySettings& s) { s.trim_bars = !s.trim_bars; }},
      {"sharpness", [](PlaySettings& s) { s.sharpness = 40; }},
      {"grain", [](PlaySettings& s) { s.grain = 40; }},
      {"gpu", [](PlaySettings& s) { s.gpu = "A card"; }},
      {"fast_precision", [](PlaySettings& s) { s.fast_precision = !s.fast_precision; }},
      {"language", [](PlaySettings& s) { s.language = "fr"; }},
      {"ui_scale", [](PlaySettings& s) { s.ui_scale = 150; }},
      {"accent", [](PlaySettings& s) { s.accent = AccentColor::Violet; }},
      {"system_hdr", [](PlaySettings& s) { s.system_hdr = !s.system_hdr; }},
      {"reduce_motion", [](PlaySettings& s) { s.reduce_motion = !s.reduce_motion; }},
      {"audio_delay_ms", [](PlaySettings& s) { s.audio_delay_ms = 80; }},
      {"audio_device", [](PlaySettings& s) { s.audio_device = "headset"; }},
      {"display_sync", [](PlaySettings& s) { s.display_sync = !s.display_sync; }},
      {"video_latency_ms", [](PlaySettings& s) { s.video_latency_ms = 30; }},
      {"volume", [](PlaySettings& s) { s.volume = 0.5F; }},
      {"subtitle_scale", [](PlaySettings& s) { s.subtitle_scale = 1.5F; }},
      {"subtitle_position", [](PlaySettings& s) { s.subtitle_position = 10; }},
      {"subtitle_style", [](PlaySettings& s) { s.subtitle_style.box = true; }},
      {"ui_font", [](PlaySettings& s) { s.ui_font = "Noto Sans"; }},
      {"subtitle_delay_ms", [](PlaySettings& s) { s.subtitle_delay_ms = 200; }},
      {"grade", [](PlaySettings& s) { s.grade = !s.grade; }},
      {"look_contrast", [](PlaySettings& s) { s.look_contrast = 20; }},
      {"flash_guard", [](PlaySettings& s) { s.flash_guard = !s.flash_guard; }},
      {"emitters", [](PlaySettings& s) { s.grade_values.emitters = !s.grade_values.emitters; }},
      {"white_level", [](PlaySettings& s) { s.white_level = 85; }},
      {"hdr_mode", [](PlaySettings& s) { s.hdr_mode = HdrMode::Off; }},
      {"stats.fps", [](PlaySettings& s) { s.stats.fps = !s.stats.fps; }},
      {"oled_care", [](PlaySettings& s) { s.oled_care = !s.oled_care; }},
      {"autoplay_next", [](PlaySettings& s) { s.autoplay_next = !s.autoplay_next; }},
      {"seek_previews", [](PlaySettings& s) { s.seek_previews = !s.seek_previews; }},
      {"remaining_time", [](PlaySettings& s) { s.remaining_time = !s.remaining_time; }},
      {"skip_button", [](PlaySettings& s) { s.skip_button = !s.skip_button; }},
      {"auto_skip", [](PlaySettings& s) { s.auto_skip = !s.auto_skip; }},
      {"auto_skip_delay", [](PlaySettings& s) { s.auto_skip_delay_s = 7; }},
      {"screenshot_dir", [](PlaySettings& s) { s.screenshot_dir = "/srv/captures"; }},
      {"online_themes", [](PlaySettings& s) { s.online_themes = !s.online_themes; }},
      {"animethemes", [](PlaySettings& s) { s.animethemes = !s.animethemes; }},
      {"discord", [](PlaySettings& s) { s.discord = !s.discord; }},
      {"anilist_list", [](PlaySettings& s) { s.anilist_list = !s.anilist_list; }},
      {"mal_list", [](PlaySettings& s) { s.mal_list = !s.mal_list; }},
      {"update_mode", [](PlaySettings& s) { s.update_mode = UpdateMode::Never; }},
      {"update_channel", [](PlaySettings& s) { s.update_channel = UpdateChannel::Test; }},
  };
  for (const auto& [name, change] : changes) {
    CAPTURE(name);
    PlaySettings wanted = base;
    change(wanted);
    REQUIRE(wanted != base);
    const bool applied = live_part(base, wanted, true) != base;
    const ChangeCost cost = change_between(base, wanted, true).cost;
    const bool announced = cost == ChangeCost::Reopen || cost == ChangeCost::Restart;
    CHECK((applied || announced));
  }
  // Without interpolation, nothing to reload: the fused settings go live.
  PlaySettings off = base;
  off.rife_factor = 0;
  PlaySettings off_wanted = off;
  off_wanted.drba_fused = false;
  CHECK(live_part(off, off_wanted, false) != off);
}

// A setting of a stage that is off reloads nothing: it must go live instead of being lost.
TEST_CASE("Settings of a turned-off stage: natural features, the stabilization size, fused DistilDRBA",
          "[app][settings]") {
  PlaySettings base;
  base.rife_factor = 3;
  base.rife_auto = false;
  base.temporal_fix = TemporalFix::Off;
  const auto kept = [](const PlaySettings& running, const PlaySettings& wanted) {
    const ChangeCost cost = change_between(running, wanted, true).cost;
    CHECK(cost != ChangeCost::Reopen);
    CHECK(cost != ChangeCost::Restart);
    CHECK(live_part(running, wanted, true) == wanted);
  };
  PlaySettings no_upscale = base;
  no_upscale.upscale = false;
  PlaySettings lines = no_upscale;
  lines.natural_lines = !lines.natural_lines;
  kept(no_upscale, lines);
  PlaySettings full = base;
  full.temporal_fix_full = !full.temporal_fix_full;
  kept(base, full);
  PlaySettings rife = base;
  rife.motion_engine = MotionEngine::Rife;
  PlaySettings drba = rife;
  drba.drba_fused = !drba.drba_fused;
  kept(rife, drba);
}

// "Smooth held drawings": reloads the chain with RIFE (the stage reads five frames ahead), goes live without
// interpolation, wins over kept poses, and --smooth-drawings is not saved.
TEST_CASE("Settings: \"Smooth held drawings\" reopens playback, the session option is not written",
          "[app][settings][smooth]") {
  PlaySettings running;
  running.rife_factor = 3;
  running.smooth_drawings = false;
  PlaySettings smooth = running;
  smooth.smooth_drawings = true;
  const Change change = change_between(running, smooth, true);
  CHECK(change.cost == ChangeCost::Reopen);
  CHECK(change.reason.find("held drawings are smoothed") != std::string::npos);
  // The open chain loaded Smooth: reopening it to keep it serves no purpose.
  OpenedChain opened;
  opened.rife_loaded = true;
  opened.loaded = loaded_by(smooth);
  opened.shape = chain_shape(smooth, opened);
  CHECK(change_between(smooth, smooth, true, &opened).cost != ChangeCost::Reopen);

  PlaySettings off = running;
  off.rife_factor = 0;
  PlaySettings off_smooth = off;
  off.smooth_drawings = false;
  off_smooth.smooth_drawings = true;
  CHECK(live_part(off, off_smooth, true).smooth_drawings);

  // Kept poses give way to Smooth, their setting stays as is.
  CHECK(poses_kept(running));
  CHECK_FALSE(poses_kept(smooth));
  CHECK(smooth.keep_poses);

  // GMFSS offers the same choice as RIFE; DistilDRBA always keeps the poses.
  smooth.motion_engine = MotionEngine::Gmfss;
  CHECK(smooth_drawings_requested(smooth));
  CHECK_FALSE(poses_kept(smooth));
  for (MotionEngine engine : {MotionEngine::DistilDrba, MotionEngine::Apple}) {
    smooth.motion_engine = engine;
    CHECK(smooth.smooth_drawings);
    CHECK_FALSE(smooth_drawings_requested(smooth));
    CHECK(poses_kept(smooth));
  }

  PlaySettings from_file;
  from_file.smooth_drawings = false;
  PlayOptions options;
  options.smooth_drawings = true;
  const PlaySettings started = settings_for(from_file, options);
  CHECK(started.smooth_drawings);
  CHECK_FALSE(settings_to_save(started, from_file, started, options).smooth_drawings);
  // Without the option, the file's choice stays.
  from_file.smooth_drawings = true;
  CHECK(settings_to_save(started, from_file, started, PlayOptions{}).smooth_drawings);
}

TEST_CASE(
    "The --no-emitters option: cuts the highlights for playback, without overwriting the file's setting",
    "[app][settings]") {
  PlaySettings from_file;
  from_file.grade_values.emitters = true;  // on in the file
  PlayOptions options;
  options.no_emitters = true;
  const PlaySettings started = settings_for(from_file, options);
  CHECK_FALSE(started.grade_values.emitters);
  CHECK(settings_to_save(started, from_file, started, options).grade_values.emitters);
  // The menu turns highlights back on during playback: this choice is saved.
  PlaySettings running = started;
  running.grade_values.emitters = true;
  CHECK(settings_to_save(running, from_file, started, options).grade_values.emitters);
  // Without the option, the menu's setting is saved as is.
  PlaySettings off = from_file;
  off.grade_values.emitters = false;
  CHECK_FALSE(settings_to_save(off, from_file, off, PlayOptions{}).grade_values.emitters);
}

TEST_CASE("An option holds for the next videos until its setting is changed in the player",
          "[app][settings]") {
  struct Case {
    std::string_view option;
    void (*change)(PlaySettings& running);  // what the menu or a key does
  };
  const std::vector<Case> cases{
      {"--mute", [](PlaySettings& s) { s.volume = 0.2F; }},
      {"--no-upscale", [](PlaySettings& s) { s.upscale = true; }},
      {"--no-restore-lines", [](PlaySettings& s) { s.restore_lines = true; }},
      {"--model=/m/2x_a.onnx", [](PlaySettings& s) { s.model = "2x_b.onnx"; }},
      {"--work-height=540", [](PlaySettings& s) { s.work_height = 1080; }},
      {"--work-height=540", [](PlaySettings& s) { s.work_height_off = 0; }},
      {"--rife-model=/m/rife_a.onnx", [](PlaySettings& s) { s.rife_model = "rife_b.onnx"; }},
      {"--rife-model=/m/rife_a.onnx", [](PlaySettings& s) { s.motion_engine = MotionEngine::Gmfss; }},
      {"--motion=drba", [](PlaySettings& s) { s.motion_engine = MotionEngine::Gmfss; }},
      {"--rife=2", [](PlaySettings& s) { s.rife_auto = true; }},
      {"--truehdr-peak=600", [](PlaySettings& s) { s.true_hdr_peak = 800; }},
      {"--smooth-drawings", [](PlaySettings& s) { s.smooth_drawings = false; }},
      {"--no-emitters", [](PlaySettings& s) { s.grade_values.emitters = true; }},
      {"--anime-contrast=120", [](PlaySettings& s) { s.grade_values.anime_contrast = 90; }},
      {"--anime-saturation=120", [](PlaySettings& s) { s.grade_values.anime_saturation = 90; }},
  };
  for (const Case& test : cases) {
    INFO(test.option);
    const std::vector<std::string_view> args{"--debug", test.option, "/v/a.mkv"};
    const PlayOptions options = parse_play_options(args).value();
    const PlaySettings from_file;
    const PlaySettings started = settings_for(from_file, options);

    const std::vector<std::string> none = options_left(started, started, options);
    CHECK(none.empty());
    CHECK(settings_for(from_file, without_options(options, none)) == started);

    PlaySettings running = started;
    test.change(running);
    const std::string name(test.option.substr(0, test.option.find('=')));
    const std::vector<std::string> left = options_left(running, started, options);
    REQUIRE(left == std::vector<std::string>{name});
    // The next video plays play.toml, where the change went, and the option stays left after it.
    const PlaySettings saved = settings_to_save(running, from_file, started, options);
    const PlayOptions next = without_options(options, left);
    CHECK(settings_for(saved, next) == saved);
    CHECK(options_left(saved, saved, next) == left);
  }
}

TEST_CASE("Refused write: save_settings says so instead of staying silent", "[app][settings]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-settings-refused";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  // The file's "folder" is a file: the write cannot succeed.
  std::ofstream(dir / "not-a-folder") << "x";
  const auto written = save_settings(dir / "not-a-folder" / "play.toml", PlaySettings{});
  CHECK_FALSE(written);
  std::filesystem::remove_all(dir);
}

TEST_CASE("An absurd screenshots folder is refused at write (A22-09)", "[app][settings]") {
  PlaySettings s;
  s.screenshot_dir = std::string(kMaxFolderBytes + 1, 'x');
  CHECK_FALSE(validate(s));
  s.screenshot_dir = "/tmp/a\nb";
  CHECK_FALSE(validate(s));
  // A full path in the system's form: under Windows, "/srv/captures" has no drive and is refused.
#ifdef _WIN32
  s.screenshot_dir = "C:/srv/captures";
#else
  s.screenshot_dir = "/srv/captures";
#endif
  CHECK(validate(s));
}

// "Speed over precision" (speed_before_precision): ticked by default and without the key; unticked, it is
// written.
TEST_CASE("play.toml: \"Speed over precision\", absent from the file", "[app][settings]") {
  CHECK(PlaySettings{}.fast_precision);
  const auto old = parse_settings("version = 2\n[video]\ngpu = \"A card\"\n");
  REQUIRE(old);
  CHECK(old->fast_precision);
  PlaySettings strict;
  strict.fast_precision = false;
  const std::string text = format_settings(strict);
  CHECK(text.find("speed_before_precision = false") != std::string::npos);
  const auto reread = parse_settings(text);
  REQUIRE(reread);
  CHECK_FALSE(reread->fast_precision);
}

}  // namespace
}  // namespace kirari::app::play

namespace kirari::app::play {

// DistilDRBA's native tail is no longer a trial. A v2 play.toml that turned it off reads back without a
// refusal, its other trials intact.
TEST_CASE("play.toml v2 from before TensorRT's removal: drba_native_tail is ignored", "[app][settings]") {
  const auto old =
      parse_settings("version = 2\n[experimental]\ndrba_native_tail = false\nsharp1_winograd = false\n");
  REQUIRE(old);
  CHECK_FALSE(old->experimental.sharp1_winograd);
  CHECK(format_settings(*old).find("drba_native_tail") == std::string::npos);
}

// The flow-based pose instant is no longer a fallback. A v2 play.toml that turned it off reads back without a
// refusal, its other trials intact, and the key is not rewritten.
TEST_CASE("play.toml v2 from before decision Q8: pose_field is ignored", "[app][settings]") {
  const auto old =
      parse_settings("version = 2\n[experimental]\npose_field = false\nsharp1_winograd = false\n");
  REQUIRE(old);
  CHECK_FALSE(old->experimental.sharp1_winograd);
  CHECK(format_settings(*old).find("pose_field") == std::string::npos);
}

TEST_CASE("play.toml: the CUDA kernels verdict, on by default, is kept off", "[app][settings]") {
  const auto fresh = parse_settings("version = 2\n");
  REQUIRE(fresh);
  CHECK(fresh->kernel_check);
  const auto off = parse_settings("version = 2\n[video]\nkernel_check = false\n");
  REQUIRE(off);
  CHECK_FALSE(off->kernel_check);
  const auto again = parse_settings(format_settings(*off));
  REQUIRE(again);
  CHECK_FALSE(again->kernel_check);
}

TEST_CASE("play.toml: the card's clock in motion, on by default, is kept off", "[app][settings]") {
  const auto fresh = parse_settings("version = 2\n");
  REQUIRE(fresh);
  CHECK(fresh->card_clock);
  const auto off = parse_settings("version = 2\n[video]\nraise_card_clock = false\n");
  REQUIRE(off);
  CHECK_FALSE(off->card_clock);
  const auto again = parse_settings(format_settings(*off));
  REQUIRE(again);
  CHECK_FALSE(again->card_clock);
}

TEST_CASE("Without an open video, upscaling and interpolation pass without reloading or relaunching",
          "[app][settings]") {
  PlaySettings running;
  running.upscale = false;
  running.rife_factor = 1;
  running.temporal_fix = TemporalFix::Off;
  PlaySettings wanted = running;
  wanted.upscale = true;
  wanted.rife_factor = 2;
  wanted.temporal_fix = TemporalFix::Light;
  REQUIRE(change_between(running, wanted, false).cost == ChangeCost::Reopen);
  const PlaySettings idle = idle_part(running, wanted);
  CHECK(idle == wanted);
  CHECK(change_between(idle, wanted, false).cost == ChangeCost::None);
  // The graphics card only changes at the next launch, video or not.
  wanted.gpu = "other card";
  CHECK(change_between(idle_part(running, wanted), wanted, false).cost == ChangeCost::Restart);
}

}  // namespace kirari::app::play
