// Settings menu settings: ranges, play.toml round trip, command line, and what a change asks for (live or
// reopening the chain).
#include "app/play/settings/settings.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/export/export_job.h"
#include "app/play/live/chain.h"
#include "app/play/settings/settings_options.h"
#include "app/play/ui/menu/settings_sound.h"
#include "chain/plan/auto_config.h"
#include "chain/plan/free_engines.h"
#include "chain/plan/hdr_output.h"
#include "chain/run/live_settings.h"

namespace kirari::app::play {
namespace {

TEST_CASE("play.toml reads back identically what it wrote", "[app][settings]") {
  PlaySettings s;
  s.model = "2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx";
  s.work_height = 540;
  s.downscale = Downscale::CatmullRom;
  s.rife_factor = 4;
  s.true_hdr_peak = 800;
  s.audio_delay_ms = -120;
  s.display_sync = false;
  s.video_latency_ms = 40;
  s.volume = 0.85F;
  s.subtitle_scale = 1.25F;
  s.ui_font = "Noto Sans";
  s.subtitle_position = -5;
  s.subtitle_style = {.font = "Noto \"Serif\"",
                      .bold = false,
                      .text_color = 0xFFE100,
                      .box = true,
                      .outline_color = 0x00010A,
                      .outline = 150,
                      .shadow = 0,
                      .on_styled = true};
  s.stats.frames = true;
  s.stats.memory = true;
  s.grade_values.shadows = 0.55;
  s.oled_black = OledBlack::On;
  s.accent = AccentColor::Sakura;
  s.theme = UiTheme::Breeze;
  s.final_scaler = FinalScaler::EwaLanczosSharp;
  s.deband = true;
  s.trim_bars = true;
  s.oled_black_steps = 3.5;
  s.oled_care = false;
  s.steady_cadence = true;
  s.flash_guard = false;
  s.white_level = 80;
  s.motion_engine = MotionEngine::DistilDrba;
  s.rife_model = "rife_v4.22_lite.onnx";
  s.keep_poses = true;
  s.span_precision = PrecisionTier::Quality;
  s.rife_auto = true;
  s.language_presets = {{"eng", ""}, {"", "fre"}};
  s.language_version = LanguageVersion::Custom;
  const auto back = parse_settings(format_settings(s));
  REQUIRE(back);
  CHECK(*back == s);
  // The old GMFSS and the High level: settings_gmfss_test.cpp. Apple's interpolation is removed: the old
  // choice reads as RIFE.
  s.motion_engine = MotionEngine::Apple;
  CHECK(parse_settings(format_settings(s))->motion_engine == MotionEngine::Rife);
  CHECK_FALSE(offered(MotionEngine::Apple));
  CHECK(offered(MotionEngine::Rife));
  // The menu: DistilDRBA v2 lite, RIFE 4.22 lite, RIFE 4.25, by their name.
  CHECK(interp_level(MotionEngine::DistilDrba, "") == InterpLevel::DistilDrba);
  CHECK(interp_level(MotionEngine::Rife, "rife_v4.22_lite.onnx") == InterpLevel::Rife422Lite);
  CHECK(interp_level(MotionEngine::Rife, "rife_v4.25.onnx") == InterpLevel::Rife425);
  CHECK_FALSE(interp_level(MotionEngine::Rife, "rife_v4.26.onnx"));
  CHECK_FALSE(interp_level(MotionEngine::Rife, "rife_v4.25_lite.onnx"));
  CHECK_FALSE(interp_level(MotionEngine::Apple, ""));
  CHECK_FALSE(interp_level(MotionEngine::Rife, "rife_v4.6.onnx"));
}

TEST_CASE("AV1 grain is kept in play.toml, bounded from 0 to 100%, live", "[app][settings]") {
  PlaySettings s;
  s.grain = 60;
  const auto back = parse_settings(format_settings(s));
  REQUIRE(back);
  CHECK(back->grain == 60);
  CHECK_FALSE(parse_settings("[upscaling]\nfilm_grain = 150\n"));
  CHECK(parse_settings("")->grain == 100);  // an old play.toml: the encoder's grain
  const PlaySettings running;
  CHECK(change_between(running, s, true).cost == ChangeCost::Live);
}

TEST_CASE("Sharpness is kept in play.toml, bounded from 0 to 100%, live", "[app][settings]") {
  PlaySettings s;
  s.sharpness = 40;
  const auto back = parse_settings(format_settings(s));
  REQUIRE(back);
  CHECK(back->sharpness == 40);
  CHECK_FALSE(parse_settings("[upscaling]\nsharpness = 150\n"));
  CHECK(parse_settings("")->sharpness == 0);
  const PlaySettings running;
  CHECK(change_between(running, s, true).cost == ChangeCost::Live);
}

TEST_CASE("HDR follows the system: an HDR display that is too dark stays in SDR", "[app][settings]") {
  CHECK_FALSE(system_hdr(std::nullopt));  // SDR screen, or HDR off in Windows
  CHECK_FALSE(system_hdr(300.0));         // calls itself HDR, does not have the light for it
  CHECK_FALSE(system_hdr(std::numeric_limits<double>::quiet_NaN()));
  CHECK(system_hdr(kMinHdrPeakNits));
  CHECK(system_hdr(1000.0));
}

TEST_CASE("HDR output: the screen opens in what playback will ask for", "[app][settings]") {
  const auto opens = [](HdrMode mode, bool sdr, std::optional<double> peak) {
    return opening_hdr(mode, sdr, [peak] { return peak; });
  };
  CHECK(opens(HdrMode::Auto, false, 1000.0));
  CHECK_FALSE(opens(HdrMode::Auto, false, std::nullopt));  // the system's HDR is off
  CHECK_FALSE(opens(HdrMode::Auto, false, 300.0));
  CHECK(opens(HdrMode::On, false, 300.0));
  CHECK_FALSE(opens(HdrMode::On, false, std::nullopt));
  // The peak is not read when it changes nothing.
  bool read = false;
  const auto peak = [&read] {
    read = true;
    return std::optional(1000.0);
  };
  CHECK_FALSE(opening_hdr(HdrMode::Off, false, peak));
  CHECK_FALSE(opening_hdr(HdrMode::On, true, peak));
  CHECK_FALSE(read);
}

TEST_CASE("HDR output: Auto, On, Off and --sdr", "[app][settings]") {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // On: HDR as soon as the system receives it, even under the Auto threshold; never on an SDR display.
  CHECK(hdr_wanted(HdrMode::On, false, 300.0));
  CHECK_FALSE(hdr_wanted(HdrMode::On, false, std::nullopt));
  CHECK_FALSE(hdr_wanted(HdrMode::On, false, nan));
  CHECK_FALSE(hdr_wanted(HdrMode::On, false, 0.0));
  // Auto: the system's rule (kMinHdrPeakNits).
  CHECK_FALSE(hdr_wanted(HdrMode::Auto, false, 300.0));
  CHECK(hdr_wanted(HdrMode::Auto, false, kMinHdrPeakNits));
  CHECK(hdr_wanted(HdrMode::Auto, false, 1000.0));
  CHECK_FALSE(hdr_wanted(HdrMode::Auto, false, std::nullopt));
  // Off and --sdr keep SDR whatever the display.
  CHECK_FALSE(hdr_wanted(HdrMode::Off, false, 1000.0));
  CHECK_FALSE(hdr_wanted(HdrMode::On, true, 1000.0));
  CHECK_FALSE(hdr_wanted(HdrMode::Auto, true, 1000.0));
  // The log does not accuse the system of what the launch or the setting asks.
  CHECK(sdr_cause(HdrMode::Auto, true) == "--sdr");
  CHECK(sdr_cause(HdrMode::Off, false) == "setting off");
  CHECK(sdr_cause(HdrMode::Auto, false) == "setting auto, system HDR missing, off or below 350 nits");
}

TEST_CASE("HDR mode is no longer a setting: only the peak is read, older files too", "[app][settings]") {
  // engine (HDR or SDR) and contrast (adaptive HDR removed) are ignored: HDR follows the system.
  for (const std::string_view engine : {"adaptive", "sdr", "rtx", "maxine"}) {
    const auto s =
        parse_settings(std::format("[hdr]\nengine = \"{}\"\ncontrast = 150\npeak = 800\n", engine));
    REQUIRE(s);
    CHECK_FALSE(s->hdr_native);
    CHECK(s->true_hdr_peak == 800);
    CHECK(*parse_settings(format_settings(*s)) == *s);
  }
  PlaySettings hdr_on;
  hdr_on.hdr_native = true;
  const std::string written = format_settings(hdr_on);
  CHECK(written.find("[rtx_hdr]") == std::string::npos);
  CHECK(written.find("engine = \"adaptive\"") == std::string::npos);
  CHECK_FALSE(parse_settings(written)->hdr_native);  // never written to play.toml
}

TEST_CASE("Warp and SPAN: Auto goes after SPAN above 1080p", "[app][settings]") {
  CHECK(PlaySettings{}.span_order == SpanOrder::Auto);
  CHECK(PlaySettings{}.span_precision == PrecisionTier::Balanced);
  CHECK(PlaySettings{}.autoplay_next);
  CHECK_FALSE(warp_after_span(SpanOrder::Auto, 1080));
  CHECK(warp_after_span(SpanOrder::Auto, 1440));
  CHECK(warp_after_span(SpanOrder::Auto, 2160));
  CHECK_FALSE(warp_after_span(SpanOrder::Before, 2160));
  CHECK(warp_after_span(SpanOrder::After, 720));
  // From ×3, the warp goes after SPAN whatever the output; never in Before.
  CHECK(warp_after_span(SpanOrder::Auto, 1080, 3));
  CHECK_FALSE(warp_after_span(SpanOrder::Auto, 1080, 2));
  CHECK_FALSE(warp_after_span(SpanOrder::Before, 1080, 6));
}

TEST_CASE("An old play.toml with the fused engines and the warp order reads back, the keys ignored",
          "[app][settings]") {
  // Neither screen nor option set them: the default applies everywhere (RIFE and DistilDRBA fused, Auto
  // order).
  const auto back = parse_settings(
      "version = 2\n[interpolation]\nkeep_poses = true\nrife_fused = false\ndrba_fused = false\n"
      "warp_order = \"before\"\n");
  REQUIRE(back);
  CHECK(back->keep_poses);  // known settings stay
  CHECK(back->rife_fused);
  CHECK(back->drba_fused);
  CHECK(back->span_order == SpanOrder::Auto);
  const std::string rewritten = format_settings(*back);
  for (const char* key : {"rife_fused", "drba_fused", "warp_order"})
    CHECK(rewritten.find(key) == std::string::npos);
}

TEST_CASE("Grade: no more presets, the removed keys are ignored", "[app][settings]") {
  const PlaySettings defaults;
  CHECK(defaults.grade);
  CHECK(defaults.grade_values.shadows == 0.50);
  // preset, gamut_p3, vibrance, adaptive: earlier keys, read without effect.
  const auto old = parse_settings(
      "[grade]\npreset = \"naturel\"\ngamut_p3 = true\nvibrance = 0.4\nadaptive = "
      "true\n[colors]\ndeep_blacks = 0.7\n");
  REQUIRE(old);
  CHECK(old->grade_values.shadows == 0.7);  // the preset no longer rewrites the values
  CHECK(*parse_settings(format_settings(*old)) == *old);
  CHECK(parse_settings("[grade]\npreset = \"criard\"\n"));
  CHECK_FALSE(parse_settings("[video]\ntrue_black = \"maybe\"\n"));
  CHECK_FALSE(parse_settings("[video]\ntrue_black_threshold = 20.0\n"));
  CHECK(defaults.oled_black == OledBlack::Auto);
  CHECK(defaults.accent == AccentColor::Theme);
  CHECK_FALSE(parse_settings("[general]\naccent_color = \"rouge\"\n"));
  CHECK(parse_settings("[grade]\npreset = \"perso\"\n[colors]\ndeep_blacks = 2.0\n")
            .error()
            .detail.find("shadows") != std::string::npos);
}

TEST_CASE("Theme: a file from the single interface keeps its hue, its default cyan becomes the theme's own",
          "[app][settings]") {
  CHECK(PlaySettings{}.theme == UiTheme::Classic);
  const auto accent = [](const char* text) {
    const auto read = parse_settings(text);
    REQUIRE(read);
    CHECK(read->theme == UiTheme::Classic);
    return read->accent;
  };
  CHECK(accent("version = 2\n") == AccentColor::Theme);
  CHECK(accent("version = 2\n[general]\naccent_color = \"cyan\"\n") == AccentColor::Theme);
  CHECK(accent("version = 2\n[general]\naccent_color = \"sakura\"\n") == AccentColor::Sakura);
  // Written since: cyan was chosen.
  CHECK(accent("version = 2\n[general]\ntheme = \"classic\"\naccent_color = \"cyan\"\n") ==
        AccentColor::Cyan);
  for (int i = 0; i < kUiThemeCount; ++i) {
    PlaySettings s;
    s.theme = static_cast<UiTheme>(i);
    CHECK(*parse_settings(format_settings(s)) == s);
  }
  CHECK_FALSE(parse_settings("version = 2\n[general]\ntheme = \"aero\"\n"));
}

TEST_CASE("A missing key keeps its default, an unknown key is ignored", "[app][settings]") {
  const auto s = parse_settings("[rtx_hdr]\nenabled = true\nfuture = 3\n[other]\nx = 1\n");
  REQUIRE(s);
  CHECK_FALSE(s->hdr_native);
  CHECK(s->true_hdr_peak == 0);
  CHECK(s->rife_factor == kDefaultRifeFactor);
  CHECK(s->downscale == Downscale::Hermite);
  const auto empty = parse_settings("");
  REQUIRE(empty);
  CHECK(*empty == PlaySettings{});
  // The keys removed in 0.10 read back without a refusal and are no longer rewritten.
  const auto old = parse_settings("[span_prepare]\nbackground = true\n[default_player]\ndismissed = true\n");
  REQUIRE(old);
  CHECK(*old == *parse_settings("[other]\nx = 1\n"));
  CHECK(format_settings(*old).find("dismissed") == std::string::npos);
  // The downloaded engines folder is removed with the downloads: the key reads back without a refusal.
  const auto engines = parse_settings("[video]\nengines_dir = \"/srv/engines\"\n");
  REQUIRE(engines);
  CHECK(*engines == PlaySettings{});
  CHECK(format_settings(*engines).find("engines_dir") == std::string::npos);
}

TEST_CASE("the natural line is written and read back", "[app][settings]") {
  PlaySettings natural;
  natural.natural_lines = true;
  const auto back = parse_settings(format_settings(natural));
  REQUIRE(back);
  CHECK(back->natural_lines);
  CHECK_FALSE(PlaySettings{}.natural_lines);  // Sharp1 by default, as before
}

TEST_CASE("Out of range, wrong type or invalid TOML: named refusal", "[app][settings]") {
  const auto out = parse_settings("[audio]\ndelay_ms = 99999\n");
  REQUIRE_FALSE(out);
  CHECK(out.error().code == RefusalCode::FieldOutOfRange);
  CHECK(out.error().detail.find("audio.delay_ms") != std::string::npos);
  const auto peak = parse_settings("[hdr]\npeak = 300\n");
  REQUIRE_FALSE(peak);
  CHECK(peak.error().detail.find("hdr.peak") != std::string::npos);
  const auto type = parse_settings("[interpolation]\nfactor = \"three\"\n");
  REQUIRE_FALSE(type);
  CHECK(type.error().code == RefusalCode::FieldType);
  CHECK(type.error().detail == "interpolation.factor");
  const auto quarter = parse_settings("[interpolation]\nfactor = 1.25\n");
  REQUIRE_FALSE(quarter);
  CHECK(quarter.error().code == RefusalCode::FieldOutOfRange);
  const auto half = parse_settings("[interpolation]\nfactor = 1.5\n");
  REQUIRE(half);
  CHECK(factor_of(*half) == Factor{.num = 3, .den = 2});
  CHECK(parse_settings(format_settings(*half)).value().rife_factor_den == 2);
  const auto filter = parse_settings("[upscaling]\ndownscaler = \"lanczos\"\n");
  REQUIRE_FALSE(filter);
  CHECK(filter.error().code == RefusalCode::FieldOutOfRange);
  const auto path = parse_settings("[upscaling]\nmodel = \"../x.onnx\"\n");
  REQUIRE_FALSE(path);
  CHECK(parse_settings("[languages]\nsubtitle_size = 3.0\n").error().detail.find("languages.subtitle_size") !=
        std::string::npos);
  // Outside Custom, the preferences are rebuilt from the language and the version; in Custom, the file's
  // list.
  const auto custom = parse_settings(
      "[languages]\nown = \"fre\"\nversion = \"custom\"\n"
      "presets = [{ audio = \"jpn\", subtitles = \"fre\" }, { audio = \"fre\", subtitles = \"\" }]\n");
  REQUIRE(custom);
  CHECK(custom->language_presets == std::vector<kirari::media::LanguagePreset>{{"jpn", "fre"}, {"fre", ""}});
  CHECK(parse_settings(format_settings(*custom)).value() == *custom);
  const auto dubbed = parse_settings(
      "[languages]\nown = \"ger\"\nversion = \"dubbed\"\npresets = [{ audio = \"jpn\", subtitles = \"\" "
      "}]\n");
  REQUIRE(dubbed);
  CHECK(dubbed->language_presets == language_presets_for("ger", LanguageVersion::Dubbed));
  CHECK(parse_settings(format_settings(*dubbed)).value() == *dubbed);
  CHECK(parse_settings("[languages]\nversion = \"vf\"\n").error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse_settings("[languages]\npresets = 3\n").error().code == RefusalCode::FieldType);
  CHECK(parse_settings("[languages]\nversion = \"custom\"\npresets = [{ audio = \"fr/../x\" }]\n")
            .error()
            .code == RefusalCode::FieldOutOfRange);
  const auto broken = parse_settings("[video\n");
  REQUIRE_FALSE(broken);
  CHECK(broken.error().code == RefusalCode::ProfileUnreadable);
}

TEST_CASE("The given options replace play.toml for this playback", "[app][settings]") {
  PlaySettings saved;
  saved.rife_factor = 2;
  saved.work_height = 540;
  const std::array<std::string_view, 3> args{"film.mkv", "--rife=4", "--truehdr-peak=900"};
  const auto options = parse_play_options(args);
  REQUIRE(options);
  const PlaySettings s = settings_for(saved, *options);
  CHECK(s.rife_factor == 4);
  CHECK(s.true_hdr_peak == 900);
  CHECK(s.work_height == 540);  // not given: play.toml's
  const PlayOptions applied = options_for(*options, s);
  CHECK(applied.work_height == 540);
  CHECK(applied.rife_factor == 4);
}

// The INT8 Performance notch is removed (a loss of 36.1 dB at worst for a gain never measured): a v2 file
// that chose it still reads, as Balanced, and is no longer written with it.
TEST_CASE("the retired Performance step (INT8) reads back as Balanced; the removed FP8 blocks key is ignored",
          "[app][settings]") {
  const auto reloaded = parse_settings(
      "version = 2\n[upscaling]\nprecision = \"performance\"\nspan_fp8_native_blocks = true\n");
  REQUIRE(reloaded);
  CHECK(reloaded->span_precision == PrecisionTier::Balanced);
  CHECK(format_settings(*reloaded).find("precision = 'balanced'") != std::string::npos);
  CHECK(format_settings(*reloaded).find("performance") == std::string::npos);
  // An unknown notch is refused, without changing the other settings.
  CHECK_FALSE(parse_settings("version = 2\n[upscaling]\nprecision = \"fp4\"\n"));
  PlaySettings saved;
  saved.span_precision = PrecisionTier::Quality;
  CHECK(settings_for(saved, PlayOptions{}).span_precision == PrecisionTier::Quality);
}

TEST_CASE("A trial option does not enter play.toml, a menu change does", "[app][settings]") {
  PlaySettings file;
  file.rife_factor = 3;
  file.true_hdr_peak = 0;
  const std::array<std::string_view, 3> args{"film.mkv", "--rife=4", "--truehdr-peak=900"};
  const auto options = parse_play_options(args);
  REQUIRE(options);
  const PlaySettings started = settings_for(file, *options);
  PlaySettings running = started;
  running.volume = 0.4F;         // changed in the menu
  running.true_hdr_peak = 1000;  // given as an option then changed in the menu
  const PlaySettings saved = settings_to_save(running, file, started, *options);
  CHECK(saved.rife_factor == 3);  // --rife=4 was only for this playback
  CHECK(saved.true_hdr_peak == 1000);
  CHECK(saved.volume == 0.4F);
}

TEST_CASE("An option that sets several fields: a menu change of one saves them all", "[app][settings]") {
  PlaySettings file;  // Auto, DistilDRBA
  file.rife_auto = true;
  file.motion_engine = MotionEngine::DistilDrba;
  file.rife_model = "rife_v4.22_lite.onnx";
  const std::array<std::string_view, 2> twice{"film.mkv", "--rife=2"};
  const auto rife = parse_play_options(twice);
  REQUIRE(rife);
  PlaySettings started = settings_for(file, *rife);
  PlaySettings running = started;
  running.rife_factor = 4;  // x4 in the menu, already off Auto
  PlaySettings saved = settings_to_save(running, file, started, *rife);
  CHECK(saved.rife_factor == 4);
  CHECK_FALSE(saved.rife_auto);

  const std::array<std::string_view, 2> model{"film.mkv", "--rife-model=/models/rife_v4.22_lite.onnx"};
  const auto lite = parse_play_options(model);
  REQUIRE(lite);
  started = settings_for(file, *lite);
  running = started;
  running.rife_model = "rife_v4.25.onnx";  // RIFE 4.25 in the menu
  saved = settings_to_save(running, file, started, *lite);
  CHECK(saved.rife_model == "rife_v4.25.onnx");
  CHECK(saved.motion_engine == MotionEngine::Rife);
  // --motion chose the engine: a RIFE model taken in the menu makes it a choice too.
  const std::array<std::string_view, 2> motion{"film.mkv", "--motion=rife"};
  const auto by_engine = parse_play_options(motion);
  REQUIRE(by_engine);
  started = settings_for(file, *by_engine);
  running = started;
  running.rife_model = "rife_v4.25.onnx";
  saved = settings_to_save(running, file, started, *by_engine);
  CHECK(saved.rife_model == "rife_v4.25.onnx");
  CHECK(saved.motion_engine == MotionEngine::Rife);
  // Nothing changed in the menu: the option stays the launch's.
  CHECK(settings_to_save(started, file, started, *by_engine).motion_engine == MotionEngine::DistilDrba);
  // Another engine: the option's RIFE model, which it does not play, does not enter the file.
  file.rife_model = "rife_v4.25.onnx";
  started = settings_for(file, *lite);
  running = started;
  running.motion_engine = MotionEngine::Gmfss;
  saved = settings_to_save(running, file, started, *lite);
  CHECK(saved.motion_engine == MotionEngine::Gmfss);
  CHECK(saved.rife_model == "rife_v4.25.onnx");
}

TEST_CASE(
    "Engine options: --rife-model and --motion, the menu shows the loaded engine, play.toml keeps "
    "none of them (A18-17, A18-09)",
    "[app][settings]") {
  PlaySettings file;
  file.motion_engine = MotionEngine::DistilDrba;
  file.rife_model = "rife_v4.25.onnx";
  const std::array<std::string_view, 2> rife{"film.mkv",
                                             "--rife-model=/opt/kirari/models/rife_v4.22_lite.onnx"};
  const auto options = parse_play_options(rife);
  REQUIRE(options);
  const PlaySettings started = settings_for(file, *options);
  CHECK(started.rife_model == "rife_v4.22_lite.onnx");
  CHECK(started.motion_engine == MotionEngine::Rife);
  const PlaySettings saved = settings_to_save(started, file, started, *options);
  CHECK(saved.rife_model == "rife_v4.25.onnx");
  CHECK(saved.motion_engine == MotionEngine::DistilDrba);

  const std::array<std::string_view, 2> drba{"film.mkv", "--motion=drba"};
  const auto chosen = parse_play_options(drba);
  REQUIRE(chosen);
  PlaySettings rife_file;
  CHECK(settings_for(rife_file, *chosen).motion_engine == MotionEngine::DistilDrba);
  CHECK(
      settings_to_save(settings_for(rife_file, *chosen), rife_file, settings_for(rife_file, *chosen), *chosen)
          .motion_engine == MotionEngine::Rife);
  // --motion=gmfss: GMFSS union alone for this playback, native or not; play.toml keeps nothing of it.
  const std::array<std::string_view, 2> gmfss{"film.mkv", "--motion=gmfss"};
  const auto union_only = parse_play_options(gmfss);
  REQUIRE(union_only);
  const PlaySettings only = settings_for(rife_file, *union_only);
  CHECK(only.motion_engine == MotionEngine::Gmfss);
  const PlaySettings restored = settings_to_save(only, rife_file, only, *union_only);
  CHECK(restored.motion_engine == MotionEngine::Rife);
  const std::array<std::string_view, 2> wrong{"film.mkv", "--motion=dain"};
  CHECK_FALSE(parse_play_options(wrong));
}

TEST_CASE("What a change requires: live or reopening, stated before applying", "[app][settings]") {
  const PlaySettings running;
  CHECK(change_between(running, running, true).cost == ChangeCost::None);
  PlaySettings live = running;
  live.true_hdr_peak = 900;
  live.downscale = Downscale::Mitchell;
  live.volume = 0.5F;
  live.stats.all = true;
  live.grade_values.shadows = 0.15;
  CHECK(change_between(running, live, true).cost == ChangeCost::Live);
  CHECK(live_part(running, live, true) == live);
  PlaySettings height = running;
  height.work_height = 1080;
  const Change reopen = change_between(running, height, true);
  CHECK(reopen.cost == ChangeCost::Reopen);
  CHECK(reopen.reason.find("SPAN") != std::string::npos);
  PlaySettings off;
  off.rife_factor = 0;
  PlaySettings on = off;
  on.rife_factor = 3;
  CHECK(change_between(off, on, true).cost == ChangeCost::Live);     // RIFE engine loaded
  CHECK(change_between(off, on, false).cost == ChangeCost::Reopen);  // to load
  CHECK(change_between(on, off, false).cost == ChangeCost::Live);
  // The motion engine reloads if it interpolates; without interpolation, it waits.
  PlaySettings flow = on;
  flow.motion_engine = MotionEngine::DistilDrba;
  CHECK(change_between(on, flow, true).reason.find("interpolation engine") != std::string::npos);
  PlaySettings flow_off = off;
  flow_off.motion_engine = MotionEngine::DistilDrba;
  CHECK(change_between(off, flow_off, true).cost == ChangeCost::Live);
  CHECK(live_part(off, flow_off, true).motion_engine == MotionEngine::DistilDrba);
  CHECK(live_part(on, flow, true).motion_engine == MotionEngine::Rife);
  PlaySettings heavy = on;
  heavy.rife_model = "rife_v4.26_heavy.onnx";
  CHECK(change_between(on, heavy, true).reason.find("RIFE model") != std::string::npos);
  // With Apple's interpolation, the RIFE model is unused: changing it reloads nothing.
  PlaySettings apple = on;
  apple.motion_engine = MotionEngine::Apple;
  PlaySettings apple_heavy = apple;
  apple_heavy.rife_model = "rife_v4.26_heavy.onnx";
  CHECK(change_between(apple, apple_heavy, true).cost == ChangeCost::Live);
  CHECK(live_part(apple, apple_heavy, true).rife_model == "rife_v4.26_heavy.onnx");
  // The warp and SPAN order reloads the interpolating chain, and waits without interpolation.
  PlaySettings before = on;
  before.span_order = SpanOrder::Before;
  CHECK(change_between(on, before, true).reason.find("before SPAN") != std::string::npos);
  PlaySettings before_off = off;
  before_off.span_order = SpanOrder::Before;
  CHECK(change_between(off, before_off, true).cost == ChangeCost::Live);
  CHECK(live_part(off, before_off, true).span_order == SpanOrder::Before);
}

TEST_CASE("Label of a RIFE model", "[app][settings]") {
  CHECK(rife_label("rife_v4.26_heavy.onnx") == "RIFE 4.26 heavy");
  CHECK(rife_label("rife_v4.26.onnx") == "RIFE 4.26");
  CHECK(rife_label("other.onnx") == "other.onnx");
}

TEST_CASE("The live part of a change leaves what requires a reopening", "[app][settings]") {
  const PlaySettings running;
  PlaySettings wanted = running;
  wanted.work_height = 1080;  // reopening
  wanted.true_hdr_peak = 900;
  wanted.downscale = Downscale::CatmullRom;
  wanted.stats.frames = true;
  wanted.rife_factor = 2;
  const PlaySettings live = live_part(running, wanted, true);
  CHECK(live.work_height == running.work_height);
  CHECK(live.true_hdr_peak == 900);
  CHECK(live.downscale == Downscale::CatmullRom);
  CHECK(live.stats.frames);
  CHECK(live.rife_factor == 2);
  CHECK(change_between(running, live, true).cost == ChangeCost::Live);
  PlaySettings off = running;
  off.rife_factor = 0;
  PlaySettings on = off;
  on.rife_factor = 3;
  CHECK(live_part(off, on, false).rife_factor == 0);  // RIFE to load: waits for "Apply"
}

TEST_CASE("Panel: Auto chosen without RIFE loaded stays chosen", "[app][settings]") {
  PlaySettings off;
  off.rife_factor = 0;
  off.rife_auto = false;
  PlaySettings draft = off;  // "Auto" chosen in the menu
  draft.rife_auto = true;
  draft.rife_factor = 8;
  const PlaySettings running = live_part(off, draft, false);  // rife_auto live, ×8 waits
  CHECK(running.rife_factor == 0);
  const PlaySettings followed = follow_running(draft, off, running);
  CHECK(followed.rife_auto);
  CHECK(followed.rife_factor == 8);
  PlaySettings tab = running;  // Tab elsewhere: ×2 live, the draft follows it
  tab.rife_factor = 2;
  CHECK(follow_running(followed, running, tab).rife_factor == 2);
}

TEST_CASE("F35-01: follow_running takes what changed elsewhere, live or not", "[app][settings]") {
  const PlaySettings seen;
  const PlaySettings draft = seen;
  PlaySettings running = seen;  // the assistant or the calibration wrote play.toml
  running.temporal_fix = TemporalFix::Normal;
  running.own_language = seen.own_language == "fre" ? "jpn" : "fre";
  running.work_height = 1080;
  running.volume = 0.5F;
  CHECK(follow_running(draft, seen, running) == running);
  CHECK(idle_part(running, follow_running(draft, seen, running)) == running);
  // A choice waiting for "Apply" stays when another setting moves elsewhere.
  PlaySettings waiting = seen;
  waiting.model = "other.onnx";
  const PlaySettings followed = follow_running(waiting, seen, running);
  CHECK(followed.model == "other.onnx");
  CHECK(followed.temporal_fix == TemporalFix::Normal);
}

TEST_CASE("F36-01: the preset waits with the chain change that set it", "[app][settings]") {
  const PlaySettings running;  // Auto
  REQUIRE(running.preset == Preset::Auto);
  PlaySettings wanted = running;
  wanted.model = "other.onnx";  // reloads SPAN: waits for "Apply"
  wanted.preset = preset_after_edit(running, wanted);
  REQUIRE(wanted.preset == Preset::Custom);
  CHECK(live_part(running, wanted, true).preset == Preset::Auto);
  // A preset that turns interpolation off and reloads SPAN: nothing of it goes through before "Apply".
  PlaySettings economy = running;
  economy.preset = Preset::Economy;
  economy.rife_factor = 0;
  economy.rife_auto = false;
  economy.work_height = 540;
  const PlaySettings live = live_part(running, economy, true);
  CHECK(live.preset == Preset::Auto);
  CHECK(live.rife_factor == running.rife_factor);
  CHECK(live.rife_auto == running.rife_auto);
  // A direct chain setting under Auto: Custom goes through with it.
  PlaySettings direct = running;
  direct.downscale = direct.downscale == Downscale::Hermite ? Downscale::Area : Downscale::Hermite;
  direct.preset = preset_after_edit(running, direct);
  CHECK(live_part(running, direct, true).preset == direct.preset);
}

TEST_CASE("Write then read back play.toml; missing: the defaults", "[app][settings]") {
  const auto dir = kirari::test::scratch_root() / "kirari-settings-test";
  std::filesystem::remove_all(dir);
  const auto path = dir / "play.toml";
  const auto missing = load_settings(path);
  REQUIRE(missing);
  CHECK(*missing == PlaySettings{});
  PlaySettings s;
  s.rife_factor = 2;
  REQUIRE(save_settings(path, s));
  const auto back = load_settings(path);
  REQUIRE(back);
  CHECK(back->rife_factor == 2);
  PlaySettings bad = s;
  bad.true_hdr_peak = 5;
  CHECK_FALSE(save_settings(path, bad));
  CHECK(*load_settings(path) == s);  // the refused value is not in the file
  std::filesystem::remove_all(dir);
}

TEST_CASE("SPAN, RIFE and DistilDRBA: the precision step reloads the chain", "[app][settings]") {
  PlaySettings running;
  running.rife_factor = 2;
  PlaySettings wanted = running;
  wanted.span_precision = PrecisionTier::Quality;
  const Change span = change_between(running, wanted, true);
  CHECK(span.cost == ChangeCost::Reopen);
  CHECK(span.reason.find("precision") != std::string::npos);
  CHECK(span.reason.find("f32 sums") != std::string::npos);
  // Without SPAN, nothing to reload.
  running.upscale = false;
  wanted.upscale = false;
  CHECK(change_between(running, wanted, true).cost != ChangeCost::Reopen);
}

TEST_CASE("precision steps: play.toml; the old GMFSS keys read, ignored", "[app][settings]") {
  PlaySettings s;
  s.span_precision = PrecisionTier::Quality;
  const auto back = parse_settings(format_settings(s));
  REQUIRE(back);
  CHECK(back->span_precision == PrecisionTier::Quality);
  CHECK(format_settings(s).find("gmfss_quality") == std::string::npos);
  CHECK(format_settings(s).find("gmfss_precision") == std::string::npos);
  const auto legacy = parse_settings(
      "version = 2\n[interpolation]\ngmfss_quality = true\ngmfss_fused = true\ngmfss_precision = "
      "\"quality\"\n");
  REQUIRE(legacy);
  // An unknown notch is refused, without changing the other settings.
  CHECK_FALSE(parse_settings("version = 2\n[upscaling]\nprecision = \"fp4\"\n"));
}

TEST_CASE("an old play.toml with the motion step reads back, the key ignored", "[app][settings]") {
  // The RIFE and DistilDRBA notches are removed: no "_fp8" or "_fp32" graph was ever shipped.
  for (const char* old : {"performance", "quality", "balanced"}) {
    const auto back = parse_settings(
        std::format("version = 2\n[interpolation]\nprecision = \"{}\"\nkeep_poses = true\n", old));
    REQUIRE(back);
    CHECK(back->keep_poses);  // known settings stay
  }
}

TEST_CASE("TierSupport: Balanced always, Quality depending on the engine", "[app][settings]") {
  const TierSupport none;
  CHECK(none.has(PrecisionTier::Balanced));
  CHECK_FALSE(none.has(PrecisionTier::Quality));
  CHECK(none.effective(PrecisionTier::Quality) == PrecisionTier::Balanced);
  const TierSupport native{.quality = true};
  CHECK(native.effective(PrecisionTier::Quality) == PrecisionTier::Quality);
  CHECK(kPrecisionTierCount == 2);  // no INT8 Performance notch any more
  CHECK(precision_text(PrecisionTier::Balanced) == "FP16");
  CHECK(precision_text(PrecisionTier::Quality) == "FP16 · f32 sums");
  CHECK(label(PrecisionTier::Balanced) == "Balance");
}

TEST_CASE("updates: mode and frequency read and written by their name (P5.29)", "[settings]") {
  const auto read = parse_settings("[general]\nupdate_mode = \"auto\"\nupdate_frequency = \"weekly\"\n");
  REQUIRE(read);
  CHECK(read->update_mode == UpdateMode::Auto);
  CHECK(parse_settings(format_settings(*read))->update_mode == UpdateMode::Auto);
  // Ask me, the default, keeps the name the versions that only announced wrote: their play.toml keeps asking,
  // and an older player reads it back.
  CHECK(PlaySettings{}.update_mode == UpdateMode::Ask);
  CHECK(PlaySettings{}.update_frequency == UpdateFrequency::Launch);
  CHECK(parse_settings("[general]\nupdate_mode = \"notify\"\n")->update_mode == UpdateMode::Ask);
  CHECK(format_settings(PlaySettings{}).find("notify") != std::string::npos);
  CHECK(read->update_frequency == UpdateFrequency::Weekly);
  const std::string written = format_settings(*read);
  CHECK(parse_settings(written)->update_frequency == UpdateFrequency::Weekly);
  CHECK(parse_settings("[general]\nupdate_mode = \"never\"\n")->update_mode == UpdateMode::Never);
  CHECK_FALSE(parse_settings("[general]\nupdate_frequency = \"hourly\"\n"));
  // Test versions only for who chose them; a file from before the choice stays on the stable ones.
  CHECK(read->update_channel == UpdateChannel::Stable);
  const auto test = parse_settings("[general]\nupdate_channel = \"test\"\n");
  REQUIRE(test);
  CHECK(test->update_channel == UpdateChannel::Test);
  CHECK(parse_settings(format_settings(*test))->update_channel == UpdateChannel::Test);
}

}  // namespace

}  // namespace kirari::app::play

TEST_CASE("list marks and resolution in plain French", "[settings]") {
  using namespace kirari::app::play;
  CHECK(resolution_text(720) == "720p");
  CHECK(badge_text(Badge::Finest) == "Finest");
  CHECK(badge_of(Downscale::Hermite) == Badge::Recommended);
  CHECK_FALSE(badge_of(Downscale::Mitchell));
  CHECK_FALSE(badge_of(Downscale::Area));
  CHECK(label(MotionEngine::DistilDrba) == "DistilDRBA");
}

TEST_CASE("audio: the device makes the round trip, the old sound keys are ignored", "[settings]") {
  using namespace kirari::app::play;
  PlaySettings s;
  s.audio_device = "USB headset";
  const auto read = parse_settings(format_settings(s));
  REQUIRE(read);
  CHECK(read->audio_device == "USB headset");
  // Audio processing was removed: an earlier play.toml reads back without losing the rest.
  const auto old = parse_settings(
      "version = 2\n[audio]\ndevice = \"A\"\nlistening = \"headphones\"\nprofile = \"night\"\n"
      "anime_sound = \"strong\"\nhrir = \"bundled:atmos\"\n");
  REQUIRE(old);
  CHECK(old->audio_device == "A");
  CHECK(change_between(
            PlaySettings{},
            [] {
              PlaySettings x;
              x.audio_device = "A";
              return x;
            }(),
            false)
            .cost == ChangeCost::Reopen);
}

TEST_CASE("Hermite: one more reduction filter, cubic B = C = 0", "[app][settings]") {
  using namespace kirari::app::play;
  CHECK(name(Downscale::Hermite) == "hermite");
  CHECK(label(Downscale::Hermite) == "Hermite");
  const kirari::gpu::Reduction reduction = reduction_of(Downscale::Hermite);
  CHECK(reduction.kind == kirari::gpu::ReduceKind::Cubic);
  CHECK(reduction.b == 0.0F);
  CHECK(reduction.c == 0.0F);
  PlaySettings s;
  s.downscale = Downscale::Hermite;
  CHECK(parse_settings(format_settings(s))->downscale == Downscale::Hermite);
}

TEST_CASE("play.toml keeps the auto mode's ceiling and refuses an absurd ceiling",
          "[settings][auto][ceiling]") {
  using namespace kirari::app::play;
  PlaySettings s;
  CHECK(s.auto_cap == 0);  // maximum: the screen
  CHECK(parse_settings("version = 2\n")->auto_cap == 0);
  s.auto_cap = 120;
  const auto read = parse_settings(format_settings(s));
  REQUIRE(read);
  CHECK(read->auto_cap == 120);
  CHECK(validate(s).has_value());
  s.auto_cap = 5;
  CHECK_FALSE(validate(s).has_value());
  s.auto_cap = 100000;
  CHECK_FALSE(validate(s).has_value());
  // A cap set in the menu applies live, without reopening playback.
  PlaySettings running;
  PlaySettings wanted;
  wanted.auto_cap = 60;
  CHECK(live_part(running, wanted, true).auto_cap == 60);
}

TEST_CASE("play.toml: the old Auto mode reads back without error and is no longer written (ADR 0017)",
          "[settings][auto][free]") {
  using namespace kirari::app::play;
  // An old play.toml that chose the stepped Stable Auto ("recommande"): read without an error, Auto stays
  // Auto (Instant) and the frame pacing keeps its default (Maximum, steady_pacing false).
  const auto old = parse_settings("version = 2\n[interpolation]\nauto = true\nauto_mode = \"recommande\"\n");
  REQUIRE(old);
  CHECK(old->rife_auto);
  CHECK_FALSE(old->steady_pacing);
  CHECK(parse_settings("version = 2\n[interpolation]\nauto_mode = \"libre\"\n").has_value());
  CHECK(parse_settings("version = 2\n[interpolation]\nauto_mode = \"fou\"\n").has_value());
  CHECK(format_settings(PlaySettings{}).find("auto_mode") == std::string::npos);
}

TEST_CASE("Fast mode: instants per pair accepted by each engine", "[settings][auto][free]") {
  using namespace kirari::app::play;
  for (const MotionEngine engine : {MotionEngine::Rife, MotionEngine::DistilDrba}) {
    CHECK(free_instants_limit(engine) >= 2);
    CHECK(free_instants_limit(engine) <= kirari::core::kMaxInstantsPerPair);  // the ring's bound
  }
  CHECK(free_instants_limit(MotionEngine::Apple) == 0);  // no arbitrary tau: Auto
}

TEST_CASE("play.toml: the flash limiter, on by default and in an older file, turns off", "[app][settings]") {
  CHECK(kirari::app::play::PlaySettings{}.flash_guard);
  const auto old = kirari::app::play::parse_settings("[colors]\nlut_contrast = 20\n");
  REQUIRE(old.has_value());
  CHECK(old->flash_guard);
  const auto off = kirari::app::play::parse_settings("[hdr]\nlimit_rapid_flashes = false\n");
  REQUIRE(off.has_value());
  CHECK_FALSE(off->flash_guard);
}

TEST_CASE("play.toml: the light highlights, experimental, off by default, turn on in [hdr]",
          "[app][settings]") {
  CHECK_FALSE(kirari::app::play::PlaySettings{}.grade_values.emitters);
  // The old key, written as enabled in every file, turns nothing back on.
  const auto old = kirari::app::play::parse_settings("[hdr]\nemitters = true\n");
  REQUIRE(old.has_value());
  CHECK_FALSE(old->grade_values.emitters);
  const auto on = kirari::app::play::parse_settings("[hdr]\nbright_lights = true\n");
  REQUIRE(on.has_value());
  CHECK(on->grade_values.emitters);
  const auto back = kirari::app::play::parse_settings(kirari::app::play::format_settings(*on));
  REQUIRE(back.has_value());
  CHECK(back->grade_values.emitters);
}

TEST_CASE("play.toml: the old slow-pan box reads back without changing anything", "[app][settings]") {
  const auto old = kirari::app::play::parse_settings("[interpolation]\nsteady_slow_pans = false\n");
  REQUIRE(old.has_value());
  CHECK(kirari::app::play::format_settings(*old).find("steady_slow_pans") == std::string::npos);
}

// The motion at 720p is removed (a gain never measured, and GMFSS there judged by nothing): a v2 file that
// turned it on still reads, with its other settings, and is no longer written with it.
TEST_CASE("play.toml: the retired per-pair scale and motion at 720p read back and are no longer written",
          "[app][settings]") {
  const auto old = kirari::app::play::parse_settings(
      "version = 2\n[interpolation]\nmotion_at_720p = true\nlighter_fast_pairs = true\nsharper_warp = "
      "false\n");
  REQUIRE(old.has_value());
  CHECK_FALSE(old->cubic_warp);  // the settings beside it stay
  const std::string written = kirari::app::play::format_settings(*old);
  CHECK(written.find("lighter_fast_pairs") == std::string::npos);
  CHECK(written.find("motion_at_720p") == std::string::npos);
}

TEST_CASE("play.toml: the table look and the grade before the warp, without a key, an old file read back",
          "[app][settings]") {
  // Always taken now: the earlier keys (look_table, look_one_table, grade_before_warp), even off, read
  // without a refusal and are no longer written.
  const auto old = kirari::app::play::parse_settings(
      "[grade]\nlook_table = false\nlook_one_table = false\ngrade_before_warp = "
      "false\n[hdr]\nlimit_rapid_flashes = "
      "false\n");
  REQUIRE(old.has_value());
  CHECK_FALSE(old->flash_guard);
  const std::string written = kirari::app::play::format_settings(*old);
  CHECK(written.find("look_one_table") == std::string::npos);
  CHECK(written.find("grade_before_warp") == std::string::npos);
}

TEST_CASE("play.toml: surface white in % of the peak, old keys ignored, bounded", "[app][settings]") {
  CHECK(kirari::app::play::PlaySettings{}.white_level == 40);
  // The old keys (surface_level as a % of the stack, Auto included; surface_white): ignored, the default.
  for (const char* before :
       {"[grade]\nsurface_white = 70\n", "version = 2\n[hdr]\nsurface_white = 60\n",
        "version = 2\n[hdr]\nsurface_level = 0\n", "version = 2\n[hdr]\nsurface_level = 40\n"}) {
    const auto read = kirari::app::play::parse_settings(before);
    REQUIRE(read.has_value());
    CHECK(read->white_level == 40);
    CHECK(kirari::app::play::validate(*read).has_value());
  }
  const auto higher = kirari::app::play::parse_settings("version = 2\n[hdr]\nwhite_level = 90\n");
  REQUIRE(higher.has_value());
  CHECK(higher->white_level == 90);
  kirari::app::play::PlaySettings s;
  s.white_level = 100;
  const auto again = kirari::app::play::parse_settings(kirari::app::play::format_settings(s));
  REQUIRE(again.has_value());
  CHECK(again->white_level == 100);
  CHECK(kirari::app::play::validate(s).has_value());
  s.white_level = 10;
  CHECK_FALSE(kirari::app::play::validate(s).has_value());
}

TEST_CASE("play.toml: a more recent version keeps its keys on rewrite (P2.22)", "[app][settings]") {
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-future.toml";
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "version = 2\nfuture_option = 7\n[upscaling]\nenabled = false\n[image]\nfuture_filter = "
           "\"x\"\n[new]\na = "
           "1\n";
  }
  auto loaded = kirari::app::play::load_settings(path);
  REQUIRE(loaded);
  CHECK_FALSE(loaded->upscale);
  loaded->upscale = true;
  REQUIRE(kirari::app::play::save_settings(path, *loaded));
  std::string text;
  {
    std::ifstream in(path, std::ios::binary);  // closed before remove: Windows refuses an open file
    text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  CHECK(text.find("future_option = 7") != std::string::npos);
  CHECK(text.find("future_filter = 'x'") != std::string::npos);
  CHECK(text.find("[new]") != std::string::npos);
  auto reread = kirari::app::play::load_settings(path);
  REQUIRE(reread);
  CHECK(*reread == *loaded);
  std::filesystem::remove(path);
}

TEST_CASE("Audio delay remembered per device, read back from play.toml (P2.7)", "[app][settings]") {
  kirari::app::play::PlaySettings s;
  s.audio_delay_ms = 20;  // the system's output
  s.audio_device = "Bluetooth headset";
  kirari::app::play::switch_device_delay(s, "");
  CHECK(s.audio_delay_ms == 0);
  s.audio_delay_ms = 240;  // set for the headphones
  s.audio_device.clear();
  kirari::app::play::switch_device_delay(s, "Bluetooth headset");
  CHECK(s.audio_delay_ms == 20);
  // Following the system and naming the same card is the same device: the delay stays.
  kirari::app::play::PlaySettings tv;
  tv.audio_delay_ms = 120;
  tv.audio_device = "HDMI";
  kirari::app::play::switch_device_delay(tv, "", "HDMI");
  CHECK(tv.audio_delay_ms == 120);
  tv.audio_device.clear();
  kirari::app::play::switch_device_delay(tv, "HDMI", "HDMI");
  CHECK(tv.audio_delay_ms == 120);
  tv.audio_device = "Headset";  // another card: the TV's delay is kept for it
  kirari::app::play::switch_device_delay(tv, "", "HDMI");
  CHECK(tv.audio_delay_ms == 0);
  const std::filesystem::path path = kirari::test::scratch_root() / "kirari-play-delays.toml";
  REQUIRE(kirari::app::play::save_settings(path, s));
  auto reread = kirari::app::play::load_settings(path);
  REQUIRE(reread);
  CHECK(reread->audio_device_delays_ms.at("Bluetooth headset") == 240);
  CHECK(*reread == s);
  std::filesystem::remove(path);
}

TEST_CASE("Smooth Motion retired: an old play.toml that turned it on reads back", "[app][settings]") {
  using namespace kirari::app::play;
  const auto old = parse_settings("version = 2\n[interpolation]\nfactor = 3\nsmooth_motion = true\n");
  REQUIRE(old);
  CHECK(old->rife_factor == 3);
  CHECK(format_settings(*old).find("smooth_motion") == std::string::npos);
}

TEST_CASE("Compact warp and direct splats removed from the trials: an old play.toml reads back",
          "[app][settings]") {
  using namespace kirari::app::play;
  const auto old = parse_settings(
      "version = 2\n[interpolation]\nfactor = 3\n[experimental]\npacked_warp = true\n"
      "gmfss_direct_splats = true\n");
  REQUIRE(old);
  CHECK(old->rife_factor == 3);
  CHECK(format_settings(*old).find("packed_warp") == std::string::npos);
  CHECK(format_settings(*old).find("gmfss_direct_splats") == std::string::npos);
}

TEST_CASE("play.toml: the startup calibration offer, removed, leaves a file that had it readable",
          "[app][settings]") {
  // A development build wrote offer_calibration before the question at startup was dropped for the
  // assistant's choice.
  const auto older = kirari::app::play::parse_settings(
      "version = 2\n[video]\nauto_sharper = false\noffer_calibration = false\n");
  REQUIRE(older);
  CHECK_FALSE(older->auto_sharper);
  CHECK(kirari::app::play::format_settings(*older).find("offer_calibration") == std::string::npos);
}

TEST_CASE("Precision asked for: Speed over precision unchecked or SPAN's Quality notch", "[app][settings]") {
  using kirari::app::play::PlaySettings;
  using kirari::app::play::PrecisionTier;
  using kirari::app::play::strict_precision;
  PlaySettings s;
  CHECK_FALSE(strict_precision(s));  // the defaults: Balanced, Speed over precision checked
  s.fast_precision = false;
  CHECK(strict_precision(s));  // the Vulkan Precision list, Quality row
  s.fast_precision = true;
  s.span_precision = PrecisionTier::Quality;
  CHECK(strict_precision(s));  // the CUDA Precision list, Quality notch
}
