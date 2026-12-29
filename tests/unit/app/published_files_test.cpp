// The files a published version left, whole, written by that version's own code (published/<version>/): each
// value read back, so that a renamed key or value shows. A new version that changes a file adds its folder.
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/series_folders.h"
#include "app/play/settings/settings.h"
#include "app/play/system/updater.h"
#include "core/settings.h"
#include "core/text_file.h"

namespace kirari::app::play {
namespace {

std::filesystem::path published(std::string_view version, std::string_view file) {
  return std::filesystem::path(KIRARI_PUBLISHED_FILES) / version / file;
}

std::string text_of(std::string_view version, std::string_view file) {
  auto text = core::read_text_file(published(version, file));
  REQUIRE(text);
  return std::move(*text);
}

// What both versions were given to write in play.toml: every setting away from its default, as far as another
// value reads on every system.
PlaySettings written_settings() {
  PlaySettings s;
  s.preset = Preset::Custom;
  s.restore_lines = false;
  s.natural_lines = true;
  s.model = "2x_AnimeJaNai_HD_V3.1_Sharp1_Performance.onnx";
  s.temporal_fix = TemporalFix::Normal;
  s.temporal_fix_full = true;
  s.work_height = 810;
  s.downscale = Downscale::Area;
  s.rife_factor = 3;
  s.rife_auto = false;
  s.auto_cap = 120;
  s.auto_off = false;
  s.motion_engine = MotionEngine::DistilDrba;
  s.rife_model = "rife_v4.25.onnx";
  s.keep_poses = false;
  s.steady_pacing = true;
  s.smooth_drawings = true;
  s.strong_middle = true;
  s.cubic_warp = false;
  s.true_hdr_peak = 850;
  s.hdr_mode = HdrMode::Off;
  s.experimental.sharp1_winograd = false;
  s.final_scaler = FinalScaler::EwaLanczosSharp;
  s.deband = true;
  s.sharpness = 35;
  s.grain = 60;
  s.update_mode = UpdateMode::Never;
  s.update_frequency = UpdateFrequency::Weekly;
  s.language = "fr";
  s.ui_scale = 125;
  s.accent = AccentColor::Sakura;
  s.system_hdr = true;
  s.reduce_motion = true;
  s.gpu = "NVIDIA GeForce RTX 4070";
  s.fast_precision = false;
  s.kernel_check = false;
  s.autoplay_next = false;
  s.seek_previews = true;
  s.remaining_time = true;
  s.skip_button = false;
  s.auto_skip = true;
  s.auto_skip_delay_s = 5;
  s.online_themes = true;
  s.animethemes = true;
  s.discord = true;
  s.anilist_list = true;
  s.mal_list = true;
  s.audio_delay_ms = -40;
  s.audio_device = "Headset (USB)";
  s.audio_night = true;
  s.audio_device_delays_ms = {{"", 20}, {"Speaker \"desk\"", 180}};
  s.display_sync = false;
  s.video_latency_ms = 24;
  s.volume = 0.85F;
  s.subtitle_scale = 1.25F;
  s.subtitle_style.box = true;
  s.language_presets = {{"jpn", "fre"}, {"fre", ""}};
  s.own_language = "fr";
  s.language_version = LanguageVersion::Custom;
  s.grade = false;
  s.grade_values.shadows = 0.25;
  s.grade_values.anime_contrast = 110;
  s.grade_values.anime_saturation = 90;
  s.grade_values.emitters = true;
  s.look_contrast = 20;
  s.look_highlight = -30;
  s.white_level = 55;
  s.flash_guard = false;
  s.oled_black = OledBlack::On;
  s.oled_black_steps = 6.0;
  s.oled_care = false;
  s.steady_cadence = true;
  s.stats.fps = true;
  s.stats.memory = true;
  return s;
}

UpdateState written_update() {
  UpdateState u;
  u.last_check_unix = 1'750'000'000;
  u.last_attempt_unix = 1'750'000'100;
  u.latest_version = "0.14.0";
  u.notes_url = "https://example.org/notes/v0.14.0";
  u.last_error = "curl: (28) Connection timed out";
  u.revoked_keys = {"RWQrevokedKeyOfATest"};
  return u;
}

FolderSeries written_series() {
  return {.track = true, .anilist_id = 154587, .mal_id = 52991, .episodes = 28, .title = "Sousou no Frieren"};
}

}  // namespace

TEST_CASE("files of v0.13.0: play.toml keeps every setting", "[app][settings][published]") {
  const auto read = parse_settings(text_of("v0.13.0", "play.toml"));
  REQUIRE(read);
  PlaySettings expected = written_settings();
  // "performance", removed since, reads as the closest precision; motion_at_720p and lighter_fast_pairs,
  // removed too, are ignored.
  expected.span_precision = PrecisionTier::Balanced;
  CHECK(format_settings(*read) == format_settings(expected));
  CHECK(*read == expected);
}

TEST_CASE("files of v0.13.1: play.toml keeps every setting", "[app][settings][published]") {
  const auto read = parse_settings(text_of("v0.13.1", "play.toml"));
  REQUIRE(read);
  PlaySettings expected = written_settings();
  expected.auto_sharper = false;
  expected.auto_smoother = false;
  expected.span_precision = PrecisionTier::Quality;
  CHECK(format_settings(*read) == format_settings(expected));
  CHECK(*read == expected);
}

TEST_CASE("files of the published versions: settings.toml keeps the engines", "[app][settings][published]") {
  core::Settings expected;
  expected.first_run_done = true;
  expected.first_run_step = 6;
  expected.open_with_registered = true;
  expected.chosen_engines = {core::EngineId::Vulkan, core::EngineId::Cuda};
  expected.installed_engines = expected.chosen_engines;
  expected.preferred = {core::EngineId::Cuda, core::EngineId::Cuda};
  expected.resume_position = false;
  for (const std::string_view version : {"v0.13.0", "v0.13.1"}) {
    CAPTURE(version);
    std::vector<std::string> skipped;
    const auto read = core::parse_settings(text_of(version, "settings.toml"), &skipped);
    REQUIRE(read);
    CHECK(*read == expected);
    CHECK(skipped.empty());
  }
}

TEST_CASE("files of the published versions: update.toml keeps the update under way",
          "[app][update][published]") {
  const auto first = parse_update_state(text_of("v0.13.0", "update.toml"));
  REQUIRE(first);
  CHECK(*first == written_update());

  UpdateState u = written_update();
  u.fetched_version = "0.14.0";
  u.fetched_path = "/data/updates/versions/kirari-0.14.0.AppImage";
  u.fetched_section = "linux-appimage";
  u.fetched_sha256 = std::string(64, 'a');
  u.ready_version = "0.14.0";
  u.ready_path = "/data/updates/versions/kirari-0.14.0.AppImage";
  u.ready_sha256 = std::string(64, 'a');
  u.refused_version = "0.13.2";
  u.skipped_version = "0.13.3";
  u.remind_version = "0.14.0";
  u.remind_after_unix = 1'750'086'400;
  u.attempt_version = "0.14.0";
  u.attempt_failures = 2;
  u.retry_after_unix = 1'750'003'600;
  u.notice = "Kirari 0.13.1 installed";
  u.install_asked = true;
  const auto second = parse_update_state(text_of("v0.13.1", "update.toml"));
  REQUIRE(second);
  CHECK(*second == u);
}

// The paths kept are those of the system that wrote them.
#ifndef _WIN32
TEST_CASE("files of the published versions: series.tsv keeps the folders' answers",
          "[app][list][published]") {
  FolderSeries expected = written_series();
  const EpisodeName frieren{.title = "Frieren", .season = 1, .episode = 5};
  CHECK(folder_series(published("v0.13.0", "series.tsv"), "/videos/Frieren", frieren) == expected);
  expected.name_title = "Frieren";
  expected.name_season = 1;
  CHECK(folder_series(published("v0.13.1", "series.tsv"), "/videos/Frieren", frieren) == expected);
  for (const std::string_view version : {"v0.13.0", "v0.13.1"}) {
    CAPTURE(version);
    CHECK(folder_series(published(version, "series.tsv"), "/videos/Holidays", frieren) ==
          FolderSeries{.track = false});
  }
}
#endif

}  // namespace kirari::app::play
