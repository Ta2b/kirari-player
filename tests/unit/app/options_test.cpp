#include "app/play/player/options.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/export/export_job.h"
#include "app/play/player/player_engines.h"
#include "app/play/player/trial_options.h"
#include "app/play/session/frame_stats.h"
#include "app/play/ui/chain_labels.h"
#include "chain/plan/factor.h"
#include "core/log_redact.h"
#include "doubles.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

// With --debug: trial options are accepted there.
std::expected<PlayOptions, Refusal> parse(std::vector<std::string_view> args) {
  args.insert(args.begin(), "--debug");
  return parse_play_options(args);
}

TEST_CASE("kirari --register and --unregister: without a file, one or the other", "[app][options]") {
  const auto registering = parse({"--register"});
  REQUIRE(registering);
  CHECK(registering->registration == Registration::Register);
  CHECK(registering->file.empty());
  const auto unregistering = parse({"--unregister", "--unregister"});
  REQUIRE(unregistering);
  CHECK(unregistering->registration == Registration::Unregister);
  CHECK(parse({"épisode.mkv"})->registration == Registration::None);
  for (const auto& args : {std::vector<std::string_view>{"--register", "--unregister"},
                           std::vector<std::string_view>{"--register", "épisode.mkv"}}) {
    const auto refused = parse(args);
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::OptionUnknown);
  }
}

TEST_CASE("GMFSS: blend budget retired", "[app][options]") {
  CHECK_FALSE(parse({"épisode.mkv", "--gmfss-budget=22,32"}));
}

// The fallbacks the measurement written in docs/ decided (FeatureNet reuse, the shot cuts, the display losses
// out of the back-pressure, the pose instant from the flow) left the registry: an old command is read without
// --debug and without effect.
TEST_CASE("Trials decided by their measurement: removed, still read", "[app][options][trials]") {
  constexpr std::array<std::string_view, 4> kDecided{"--no-gmfss-feature-reuse", "--no-shot-cuts",
                                                     "--display-loss-pressure", "--exact-pose-time"};
  for (const std::string_view name : kDecided) {
    INFO(name);
    CHECK_FALSE(is_trial(name));
    const auto old = parse_play_options(std::vector<std::string_view>{"épisode.mkv", name});
    REQUIRE(old);
    CHECK(old->retired_flags == std::vector<std::string>{std::string(name)});
  }
}

// The former path of a decided default: a fallback with a date, not a tool (F62-03).
TEST_CASE("The fallback --rife-image has a date", "[app][options][trials]") {
  const auto line = std::ranges::find(kTrialOptions, std::string_view("--rife-image"), &TrialOption::name);
  REQUIRE(line != std::ranges::end(kTrialOptions));
  CHECK(line->kind == Trial::Fallback);
  CHECK_FALSE(line->until.empty());
}

TEST_CASE("The options of a launch are written without a file or a folder", "[app][options]") {
  const auto text = [](std::vector<std::string_view> args) { return launch_options_text(args); };
  CHECK(text({"/home/marie/ep.mkv"}).empty());
  CHECK(text({"--debug", "/home/marie/ep.mkv", "--sdr", "--rife", "0", "--work-height=480", "b.mkv"}) ==
        "--debug --sdr --rife=0 --work-height=480");
  // Paths keep their name only, absolute or not, whichever way the value is given.
  set_log_home("/home/marie");
  CHECK(text({"--stats=/home/marie/Mes vidéos, 2026/s.csv", "--model", "marie/span.onnx",
              "--snapshot=C:\\Users\\marie\\p.ppm"}) == "--stats=s.csv --model=span.onnx --snapshot=p.ppm");
  CHECK(text({"--data-dir=/home/marie/"}) == "--data-dir=~");
  CHECK(text({"--data-dir", "/home/paul"}) == "--data-dir=~");
  CHECK(text({"--keys=2:Right,4:export=/home/marie/out.mkv"}) == "--keys=2:Right,4:export=out.mkv");
  set_log_home("");
  // Said elsewhere in the log, or files after "--".
  CHECK(text({"--relaunched=settings", "--precise-wait", "--", "--sdr"}).empty());
}

TEST_CASE("kirari play: file and options", "[app][options]") {
  const auto options = parse({"--model", "/m/span.onnx", "épisode.mkv", "--window=960x540", "--seconds=4.5",
                              "--fullscreen-after=2", "--start=90", "--stats=/tmp/s.tsv"});
  REQUIRE(options);
  CHECK(options->file == "épisode.mkv");
  CHECK(options->model == std::filesystem::path("/m/span.onnx"));
  CHECK(options->window_width == 960);
  CHECK(options->window_asked);
  CHECK(options->window_height == 540);
  CHECK(options->stop_after_us == 4'500'000);
  CHECK(options->fullscreen_after_us == 2'000'000);
  CHECK(options->start_us == 90'000'000);
  CHECK(options->stats == std::filesystem::path("/tmp/s.tsv"));
  CHECK(options->upscale);
  CHECK_FALSE(options->fullscreen);
  CHECK_FALSE(options->sdr);
  // The screen a hidden run simulates: never a visible window's.
  const auto simulated = parse({"épisode.mkv", "--hidden", "--display-hz=144", "--display-peak=800"});
  REQUIRE(simulated);
  CHECK(simulated->display_hz == 144.0);
  CHECK(simulated->display_peak == 800.0);
  CHECK_FALSE(parse({"épisode.mkv", "--display-peak=800"}));
  CHECK_FALSE(parse({"épisode.mkv", "--hidden", "--display-peak=0"}));
  CHECK_FALSE(parse({"épisode.mkv", "--hidden", "--display-peak=nan"}));
  const auto sdr = parse({"épisode.mkv", "--sdr"});
  REQUIRE(sdr);
  CHECK(sdr->sdr);
  CHECK_FALSE(options->ring_rgb10a2);  // RGBA16 as long as the banding gate is not measured
  const auto ten = parse({"épisode.mkv", "--ring-rgb10a2"});
  REQUIRE(ten);
  CHECK(ten->ring_rgb10a2);
  CHECK_FALSE(parse({"épisode.mkv", "--no-ring-rgb10a2"})->ring_rgb10a2);
  // Constant-step Fast, removed (replaced by the Stable frame pacing): the option is still read, without
  // effect.
  CHECK(parse({"épisode.mkv", "--fast-steady"})->retired_flags == std::vector<std::string>{"--fast-steady"});
  // --skip-held, now the default: read without effect; --no-skip-held turns it off.
  CHECK(parse({"épisode.mkv", "--skip-held"})->retired_flags == std::vector<std::string>{"--skip-held"});
  // --grain-split, replaced by the Grain setting (AV1 grain always removed at decoding): read without effect.
  CHECK(parse({"épisode.mkv", "--grain-split"})->retired_flags == std::vector<std::string>{"--grain-split"});
  CHECK(parse({"épisode.mkv"})->skip_held);
  CHECK_FALSE(parse({"épisode.mkv", "--debug", "--no-skip-held"})->skip_held);
  // The CUDA kernel verdict, on by default; --no-kernel-check cuts it, without --debug.
  CHECK(parse({"épisode.mkv"})->kernel_check);
  CHECK_FALSE(parse({"épisode.mkv", "--no-kernel-check"})->kernel_check);
  CHECK_FALSE(options->smooth_drawings);
  const auto smooth = parse({"épisode.mkv", "--smooth-drawings"});
  REQUIRE(smooth);
  CHECK(smooth->smooth_drawings);
  CHECK_FALSE(options->gmfss_dir);
  const auto gmfss = parse({"épisode.mkv", "--gmfss-dir=gmfss-out"});
  REQUIRE(gmfss);
  CHECK(gmfss->gmfss_dir == std::filesystem::path("gmfss-out"));
  CHECK(options->probe_nvdec);
  const auto nvdec = parse({"épisode.mkv", "--probe-nvdec"});
  REQUIRE(nvdec);
  CHECK(nvdec->probe_nvdec);
  CHECK_FALSE(parse({"épisode.mkv", "--no-probe-nvdec"})->probe_nvdec);
  CHECK(parse({"épisode.mkv", "--no-probe-flow"}));  // old command accepted
  // Removed options: read without --debug, without effect, kept for the log.
  const auto retired = parse_play_options(std::vector<std::string_view>{
      "épisode.mkv", "--probe-nvdec", "--span-tiles", "--rife-native", "--pair-triage"});
  REQUIRE(retired);
  CHECK(retired->retired_flags ==
        std::vector<std::string>{"--probe-nvdec", "--span-tiles", "--rife-native", "--pair-triage"});
  CHECK(retired->probe_nvdec);
  CHECK(parse({"épisode.mkv"})->retired_flags.empty());
  CHECK(parse({"épisode.mkv", "--shot-cuts"}));  // removed: the shots always give the cuts
  CHECK(options->anime_shots);                   // default; --no-anime-shots cuts it alone
  CHECK_FALSE(parse({"épisode.mkv", "--no-anime-shots"})->anime_shots);
  CHECK(parse({"épisode.mkv", "--scene-map"}));
  CHECK(parse({"épisode.mkv", "--no-scene-map"}));
  CHECK(parse({"épisode.mkv", "--nvof-roundtrip"}));
  CHECK(parse({"épisode.mkv", "--nvof-layer-guard"}));
  CHECK(parse({"épisode.mkv", "--guided-glows"}));
  // Emitter detection is removed: its options are still read, without effect.
  for (const char* gone : {"--effect-highlights", "--no-effect-highlights", "--effect-mask-view",
                           "--effect-mask-raw", "--effect-halo", "--effect-spark-context", "--effect-cap"}) {
    const auto old = parse({"épisode.mkv", gone});
    REQUIRE(old);
    CHECK(old->retired_flags == std::vector<std::string>{gone});
  }
  CHECK_FALSE(options->pause_at_us);  // default: no pause
  CHECK(parse({"épisode.mkv", "--pause-at=980.5"})->pause_at_us == 980'500'000);
  CHECK(options->present == PresentWanted::Wait);
  CHECK(parse({"épisode.mkv", "--no-present"})->present == PresentWanted::Open);
  const auto present = parse({"épisode.mkv", "--present=timing"});
  REQUIRE(present);
  CHECK(present->present == PresentWanted::Timing);
  CHECK_FALSE(parse({"épisode.mkv", "--present=vite"}).has_value());
  CHECK_FALSE(options->kde_sdr_nits);
  const auto metadata = parse({"épisode.mkv", "--hdr-metadata"});
  REQUIRE(metadata);
  CHECK(metadata->kde_sdr_nits == kDefaultKdeSdrNits);
  CHECK(metadata->kde_sdr_auto);  // without a value: the SDR brightness read from KDE
#if defined(__linux__) || defined(_WIN32)
  CHECK(options->kde_sdr_auto);  // default on Linux (KDE) and Windows: metadata and the grade's compression
#else
  CHECK_FALSE(options->kde_sdr_auto);
#endif
  const auto kwin = parse({"épisode.mkv", "--no-hdr-metadata"});
  REQUIRE(kwin);
  CHECK_FALSE(kwin->kde_sdr_auto);
  CHECK_FALSE(kwin->kde_sdr_nits);
  const auto brighter = parse({"épisode.mkv", "--hdr-metadata=250"});
  REQUIRE(brighter);
  CHECK(brighter->kde_sdr_nits == 250.0);
  CHECK_FALSE(brighter->kde_sdr_auto);
  CHECK_FALSE(parse({"épisode.mkv", "--hdr-metadata=20"}));
  CHECK_FALSE(parse({"épisode.mkv", "--hdr-metadata=beaucoup"}));
  CHECK_FALSE(options->gmfss_lanes);
  const auto lanes = parse({"épisode.mkv", "--gmfss-lanes"});
  REQUIRE(lanes);
  CHECK(lanes->gmfss_lanes);
  CHECK_FALSE(options->profile_dispatches);
  const auto profiled = parse({"épisode.mkv", "--profile-dispatches"});
  REQUIRE(profiled);
  CHECK(profiled->profile_dispatches);
  // The texture warp and persistent L2 trials, removed: read without effect.
  CHECK(parse({"épisode.mkv", "--filtered-warp", "--l2-keep", "--warp-l2"})->retired_flags.size() == 3);
  // The compact warp is deleted and every card has the direct splats: no longer options.
  CHECK(parse({"épisode.mkv", "--packed-warp", "--gmfss-direct-splats"})->retired_flags.size() == 2);
  CHECK_FALSE(parse({"épisode.mkv", "--debug", "--tiled-warp"}));
  // The trials against TensorRT, gone with it: read without --debug, without effect.
  const auto trt = parse_play_options(
      std::vector<std::string_view>{"épisode.mkv", "--no-rife-hwc8", "--no-span-native", "--no-rife-native",
                                    "--no-gmfss-native", "--no-tfix-native", "--trt-cache-only"});
  REQUIRE(trt);
  CHECK(trt->retired_flags.size() == 6);
  // Trials that became the default or were removed: read without --debug, without effect; the value of
  // --rife-calm-model, in both its forms, is not taken for the video.
  const auto q8 = parse_play_options(std::vector<std::string_view>{
      "épisode.mkv", "--span-early", "--tfix-conf-fused", "--span-b-ahead", "--rife-warm", "--measure-lane",
      "--tfix-tile48", "--span-l2-discard", "--marginal-service", "--rife-calm-model=rife_v4.22_lite.onnx"});
  REQUIRE(q8);
  CHECK(q8->retired_flags.size() == 9);
  CHECK(q8->file == std::filesystem::path("épisode.mkv"));
  const auto calm = parse_play_options(
      std::vector<std::string_view>{"--rife-calm-model", "rife_v4.22_lite.onnx", "épisode.mkv"});
  REQUIRE(calm);
  CHECK(calm->retired_flags == std::vector<std::string>{"--rife-calm-model"});
  CHECK(calm->file == std::filesystem::path("épisode.mkv"));
  // Multiple paths and fallbacks: read without --debug, without effect.
  const auto fallbacks = parse_play_options(std::vector<std::string_view>{
      "épisode.mkv", "--lanes", "--interpolate-first", "--no-span-reuse", "--no-span-tiles",
      "--rife-encode-all", "--rife-at-slot", "--no-pose-field", "--no-ring-watcher", "--no-precise-wait",
      "--no-audio-pll", "--no-vsync-index"});
  REQUIRE(fallbacks);
  CHECK(fallbacks->retired_flags.size() == 11);
  CHECK(fallbacks->file == std::filesystem::path("épisode.mkv"));
}

TEST_CASE("kirari play: named refusals", "[app][options]") {
  CHECK(parse({})->file.empty());  // the home screen
  CHECK(parse({"a.mkv", "--vitesse=2"}).error().code == RefusalCode::OptionUnknown);
  CHECK(parse({"a.mkv", "b.mkv"}).error().code == RefusalCode::OptionUnknown);
  CHECK(parse({"a.mkv", "--window=10x10"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--window=1280"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--seconds=-1"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--vrr-margin=nan"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--model"}).error().code == RefusalCode::FieldMissing);
  CHECK(parse({"--", "--fichier.mkv"})->file == "--fichier.mkv");
  CHECK(parse({"--help"})->help);
  CHECK(parse({"--version"})->version);
}

TEST_CASE("kirari play: working size, 720 lines by default like the current profile", "[app][options]") {
  CHECK(parse({"a.mkv"})->work_height == 720);
  CHECK(parse({"a.mkv", "--work-height=0"})->work_height == 0);
  CHECK(parse({"a.mkv", "--work-height=540"})->work_height == 540);
  CHECK(parse({"a.mkv", "--work-height=-1"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--work-height=haut"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(work_size(1920, 1080, 720) == WorkSize{1280, 720});
  CHECK(work_size(1280, 720, 720) == WorkSize{1280, 720});  // already at size: nothing
  CHECK(work_size(854, 480, 720) == WorkSize{854, 480});    // smaller: never enlarged
  // "Restore line art" off: a 1080p above 720 is neither reduced nor enlarged.
  CHECK(span_runs(true, true, 1080, 720));
  CHECK_FALSE(span_runs(true, false, 1080, 720));
  CHECK(span_runs(true, false, 480, 720));
  CHECK_FALSE(span_runs(false, true, 480, 720));
  CHECK(work_size(1920, 1080, 0) == WorkSize{1920, 1080});  // 0: never reduced
  CHECK(work_size(1920, 800, 720) == WorkSize{1728, 720});  // 2,40:1
  CHECK(work_size(1440, 1080, 720) == WorkSize{960, 720});  // 4:3
  CHECK(work_size(1918, 1080, 720).width % 2 == 0);         // even width
}

TEST_CASE("the chain's working size is computed only once (A08-15)", "[app][options]") {
  // "Restore line art" off, 1080p source, working height 720: SPAN does not run and the source is kept. The
  // ring and the stage took work_size again without this exception and reduced to 720p.
  CHECK(chain_work_size(true, false, 1920, 1080, 720) == WorkSize{1920, 1080});
  CHECK(chain_work_size(true, true, 1920, 1080, 720) == WorkSize{1280, 720});  // with it: reduced, then SPAN
  CHECK(chain_work_size(true, false, 854, 480, 720) == WorkSize{854, 480});    // SPAN runs, nothing to reduce
  // Without upscaling: the size asked for that case.
  CHECK(chain_work_size(false, false, 1920, 1080, 0) == WorkSize{1920, 1080});
  CHECK(chain_work_size(false, false, 1920, 1080, 720) == WorkSize{1280, 720});
  CHECK(chain_work_size(true, false, 1920, 1080, 0) == WorkSize{1920, 1080});
  PlaySettings s;
  s.work_height = 720;
  s.restore_lines = false;
  CHECK_FALSE(span_runs(s, 1080));
  CHECK(chain_work_size(s, 1920, 1080) == WorkSize{1920, 1080});
  s.restore_lines = true;
  CHECK(span_runs(s, 1080));
  CHECK(chain_work_size(s, 1920, 1080) == WorkSize{1280, 720});
}

TEST_CASE("SPAN never doubles beyond 4K: the source is reduced before", "[app][options]") {
  // A 1440p without a requested reduction: reduced to 1080p, doubled to 2160p (and not 2880p).
  CHECK(chain_work_size(true, true, 2560, 1440, 0) == WorkSize{1920, 1080});
  // Without "Restore line art", a taller source is shown as is, without SPAN (F09-05).
  CHECK(chain_work_size(true, false, 2560, 1440, 0) == WorkSize{2560, 1440});
  // A 4K: reduced to 1080p, which SPAN renders in 4K.
  CHECK(chain_work_size(true, true, 3840, 2160, 0) == WorkSize{1920, 1080});
  // A lower chosen working height stays its own; higher than 1080, it is brought down.
  CHECK(chain_work_size(true, true, 2560, 1440, 720) == WorkSize{1280, 720});
  CHECK(chain_work_size(true, true, 2560, 1440, 1440) == WorkSize{1920, 1080});
  // Nothing changes at 1080p and below, nor without SPAN (no doubling, no cap).
  CHECK(chain_work_size(true, true, 1920, 1080, 0) == WorkSize{1920, 1080});
  CHECK(chain_work_size(true, true, 1440, 1080, 0) == WorkSize{1440, 1080});  // 4:3: 2880x2160
  CHECK(chain_work_size(false, true, 2560, 1440, 0) == WorkSize{2560, 1440});
  // "Restore line art" off and the source above the working height: SPAN does not run.
  CHECK(chain_work_size(true, false, 2560, 1440, 720) == WorkSize{2560, 1440});
  // Ultra-wide: the width also fits in 4K (3840 at most after SPAN).
  CHECK(chain_work_size(true, true, 2560, 1080, 0) == WorkSize{1920, 810});
  CHECK(chain_work_size(true, true, 3840, 1600, 0) == WorkSize{1920, 800});
  for (const auto& [w, h] : {std::pair{2560, 1440},
                             {3840, 2160},
                             {3440, 1440},
                             {4096, 2160},
                             {2048, 1080},
                             {1998, 1080},
                             {7680, 4320},
                             {2880, 2160}}) {
    const WorkSize work = chain_work_size(true, true, w, h, 0);
    CHECK(work.width * 2 <= kMaxOutputWidth);
    CHECK(work.height * 2 <= kMaxOutputHeight);
    CHECK(work.width % 2 == 0);
  }
}

// The Vulkan column-weights trial: off by default.
TEST_CASE("kirari play: --vk-weights-columns", "[app][options]") {
  CHECK_FALSE(parse({"a.mkv"})->vk_weights_columns);
  CHECK(parse({"a.mkv", "--vk-weights-columns"})->vk_weights_columns);
}

// The Vulkan lowering recipes, now the default: the old flags read without effect.
TEST_CASE("kirari play: old trials of the Vulkan recipes", "[app][options]") {
  CHECK(parse({"a.mkv", "--vk-tile-weights", "--vk-wino-cn", "--vk-store16"}).has_value());
}

TEST_CASE("kirari play: RIFE ×3 by default, --rife and --rife-model", "[app][options]") {
  CHECK(parse({"a.mkv"})->rife_factor == kDefaultRifeFactor);
  CHECK(parse({"a.mkv", "--rife=4"})->rife_factor == 4);
  CHECK(parse({"a.mkv", "--rife=0"})->rife_factor == 0);
  CHECK(parse({"a.mkv", "--rife-model=/m/rife.onnx"})->rife_model == std::filesystem::path("/m/rife.onnx"));
  CHECK(parse({"a.mkv", "--rife=11"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--rife=deux"}).error().code == RefusalCode::FieldOutOfRange);
  for (const char* half : {"--rife=1.5", "--rife=1,5"}) {
    const auto opts = parse({"a.mkv", half});
    REQUIRE(opts);
    CHECK(opts->rife_factor == 3);
    CHECK(opts->rife_factor_den == 2);
  }
  CHECK(parse({"a.mkv", "--rife=1.25"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(factor_text({.num = 3, .den = 2}) == "×1.5");  // in English, the default language
  CHECK(factor_text({.num = 3, .den = 1}) == "×3");
  CHECK(factor_text({.num = 48, .den = 24}) == "×2");          // Auto's fine step
  CHECK(factor_text({.num = 4, .den = 2}) == "×2");            // not reduced: not "×2.5" (E37-15)
  CHECK(factor_text({.num = 11011, .den = 3200}) == "×3.44");  // step aligned at 165 Hz
  // The log stays in French, whatever the interface language.
  CHECK(factor_log({.num = 3, .den = 2}) == "×1.5");
  CHECK(factor_log({.num = 48, .den = 24}) == "×2");
  CHECK(factor_log({.num = 11011, .den = 3200}) == "×3.44");
  CHECK(default_rife_candidates("/home/x").front() ==
        std::filesystem::path("/home/x/kirari/models/rife/rife_v4.22_lite.onnx"));
}

TEST_CASE("kirari play: the HDR grade's peak, named out-of-range refusals", "[app][options]") {
  const auto off = parse({"a.mkv"});
  CHECK(off->true_hdr_peak == 0);  // the screen's peak
  const auto on = parse({"a.mkv", "--truehdr-peak=766"});
  REQUIRE(on);
  CHECK(on->true_hdr_peak == 766);
  // RTX HDR and TrueHDR emulation are removed: their options are no longer known.
  CHECK_FALSE(parse({"a.mkv", "--truehdr-contrast=150"}));
  CHECK_FALSE(parse({"a.mkv", "--truehdr-gray=40"}));
  CHECK_FALSE(parse({"a.mkv", "--truehdr"}));
  CHECK_FALSE(parse({"a.mkv", "--truehdr-sdk=/opt/vfx"}));
  CHECK(parse({"a.mkv", "--truehdr-peak=0"})->true_hdr_peak == 0);
  CHECK(parse({"a.mkv", "--truehdr-peak=300"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--truehdr-peak=4001"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--truehdr-peak=3000"})->true_hdr_peak == 3000);  // 3000-nit TV
}

TEST_CASE("kirari play: the pep of --hdr-anime in %, 100 by default, refused outside 0 to 200",
          "[app][options]") {
  const auto plain = parse({"a.mkv"});
  REQUIRE(plain);
  CHECK(plain->anime_contrast == 100);
  CHECK(plain->anime_saturation == 100);
  const auto peps = parse({"a.mkv", "--anime-contrast=140", "--anime-saturation=125"});
  REQUIRE(peps);
  CHECK(peps->anime_contrast == 140);
  CHECK(peps->anime_saturation == 125);
  // --anime-highlights is removed with the highlights: its value is read and forgotten.
  for (const auto& args : {std::vector<std::string_view>{"a.mkv", "--anime-highlights=0"},
                           std::vector<std::string_view>{"a.mkv", "--anime-highlights", "150"}}) {
    const auto old = parse(args);
    REQUIRE(old);
    CHECK(old->retired_flags == std::vector<std::string>{"--anime-highlights"});
    CHECK(old->file == "a.mkv");
  }
  CHECK(parse({"a.mkv", "--anime-contrast=201"}).error().code == RefusalCode::FieldOutOfRange);
  CHECK(parse({"a.mkv", "--anime-saturation=fort"}).error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("Model: --model must exist, otherwise the first present candidate", "[app][options]") {
  const auto dir = kirari::test::scratch_root() / "kirari-app-model-test";
  std::filesystem::create_directories(dir);
  const auto present = dir / "present.onnx";
  std::ofstream(present) << "x";
  const std::array candidates{dir / "absent.onnx", present};

  PlayOptions options;
  CHECK(find_model(options, candidates) == present);
  options.model = dir / "autre.onnx";
  CHECK(find_model(options, candidates).error().code == RefusalCode::ModelUnreadable);
  CHECK(find_model(PlayOptions{}, std::span(candidates).first(1)).error().code ==
        RefusalCode::ModelUnreadable);
  // A bare name ("--rife-model=rife_v4.25.onnx", what the bench passes) is found in the candidates folder,
  // wherever the player is launched from; a missing bare name stays a refusal.
  options.rife_model = std::filesystem::path("present.onnx");
  CHECK(find_rife_model(options, candidates) == present);
  options.rife_model = std::filesystem::path("nulle-part.onnx");
  CHECK(find_rife_model(options, candidates).error().code == RefusalCode::ModelUnreadable);
  // Without a package, the only default candidate is the development folder that fetch-models.sh fills.
  const auto defaults = default_model_candidates("/home/x");
  REQUIRE(defaults.size() == 1);
  CHECK(defaults[0] == std::filesystem::path("/home/x/kirari/models/onnx") / kDefaultModelFile);
  // The models shipped with the player come first, SPAN as well as RIFE: a file of the same name from a
  // hand-made installation no longer goes before the package's checked model.
  const auto bundled = default_model_candidates("/home/x", "/opt/kirari/models");
  REQUIRE(bundled.size() == 2);
  CHECK(bundled.front() == std::filesystem::path("/opt/kirari/models/onnx") / kDefaultModelFile);
  CHECK(default_rife_candidates("/home/x", "/opt/kirari/models").front() ==
        std::filesystem::path("/opt/kirari/models/rife/rife_v4.22_lite.onnx"));
  // The selector's check is independent of the parser: a SPAN package is never a model, even as a raw
  // candidate or given by --model.
  const auto package = dir / "paquet.span8";
  std::ofstream(package) << "x";
  const std::array raw_candidates{package};
  CHECK_FALSE(find_model(PlayOptions{}, raw_candidates));
  PlayOptions given;
  given.model = package;
  given.given.emplace_back("--model");
  CHECK_FALSE(find_model(given, raw_candidates));
  std::filesystem::remove_all(dir);
}

TEST_CASE("a SPAN package is never a --model; the FP8 blocks option is retired", "[app][options]") {
  kirari::app::play::FrenchUi french;
  CHECK_FALSE(parse({"--model=paquet.span8", "film.mkv"}));
  CHECK_FALSE(parse({"--debug", "--bench-out=essai.json", "--model=paquet.span8", "film.mkv"}));
  CHECK_FALSE(parse({"--span-fp8-native-blocks", "film.mkv"}));
  CHECK_FALSE(parse({"--span-native-edges", "film.mkv"}));
  REQUIRE(parse_play_options(std::array<std::string_view, 2>{"--model=span.onnx", "film.mkv"}));
}

TEST_CASE("Measurements: median, standard deviation, format", "[app][stats]") {
  FrameStats stats;
  for (int i = 0; i < 10; ++i) stats.presented(1000, (i + 1) * 41'700, true);
  CHECK(stats.frame_interval.median() == 41'700);
  CHECK(stats.frame_interval.stddev() == 0.0);
  CHECK(stats.new_frames == 10);
  CHECK(format_ms(41'708) == "41.7 ms");  // English by default
  {
    const FrenchUi french;
    CHECK(format_ms(41'708) == "41,7 ms");
    CHECK(format_fps(23.976) == "24,0");
  }
  CHECK(format_position(3'723'456'000) == "01:02:03.456");
  CHECK(format_position(kNoPts) == "--:--:--.---");
}

}  // namespace
}  // namespace kirari::app::play

namespace kirari::app::play {

// Every option the help cites, the parser knows (alone or with a value).
TEST_CASE("kirari play: the help quotes no option unknown to the parser", "[app][options]") {
  const std::string usage = play_usage(true);
  std::vector<std::string> unknown;
  for (std::size_t at = usage.find("--"); at != std::string::npos; at = usage.find("--", at + 2)) {
    std::size_t end = at + 2;
    while (end < usage.size() && ((usage[end] >= 'a' && usage[end] <= 'z') ||
                                  (usage[end] >= '0' && usage[end] <= '9') || usage[end] == '-'))
      ++end;
    const std::string name = usage.substr(at, end - at);
    if (name.size() <= 2) continue;
    const auto known = [](const std::expected<PlayOptions, Refusal>& parsed) {
      return parsed || !parsed.error().detail.starts_with("unknown option");
    };
    const std::string valued = name + "=1";
    if (!known(parse_play_options(std::vector<std::string_view>{name, "video.mkv"})) &&
        !known(parse_play_options(std::vector<std::string_view>{valued, "video.mkv"})))
      unknown.push_back(name);
  }
  INFO(std::accumulate(unknown.begin(), unknown.end(), std::string(),
                       [](std::string a, const std::string& b) { return std::move(a) + " " + b; }));
  CHECK(unknown.empty());
  // Without --debug, a trial option is refused, and the simple help does not cite it.
  const auto refused = parse_play_options(std::vector<std::string_view>{"video.mkv", "--gmfss-lanes"});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::OptionUnknown);
  CHECK(play_usage().find("--gmfss-lanes") == std::string::npos);
  // A removed option is read even without --debug, and is no longer in the help.
  CHECK(parse_play_options(std::vector<std::string_view>{"video.mkv", "--pair-triage"}));
  CHECK(parse({"video.mkv", "--scene-map", "--pair-triage"}));
  CHECK(usage.find("--pair-triage") == std::string::npos);
  CHECK(parse_play_options(std::vector<std::string_view>{"video.mkv", "--gmfss-native"}));
  CHECK(parse({"video.mkv", "--gmflow-fast"}));  // removed: fast GMFlow is the default
  CHECK(parse_play_options(std::vector<std::string_view>{"video.mkv", "--tfix-native"}));
}

// The trial registry (trial_options.h): each option requires --debug, and the parser knows it.
TEST_CASE("kirari play: each option of the trial registry requires --debug", "[app][options]") {
  const auto known = [](const std::expected<PlayOptions, Refusal>& parsed) {
    return parsed || !parsed.error().detail.starts_with("unknown option");
  };
  for (const TrialOption& trial : kTrialOptions) {
    const std::string name(trial.name);
    const std::string valued = name + "=1";
    INFO(name);
    const auto refused = parse_play_options(std::vector<std::string_view>{"video.mkv", name});
    REQUIRE_FALSE(refused);
    CHECK(refused.error().detail.contains("give --debug too"));
    CHECK((known(parse({"video.mkv", name})) || known(parse({"video.mkv", valued}))));
  }
}

// --- Commands published to users ---

namespace {

// The "kirari …" commands of a document, as a user would copy them: from "kirari", "./kirari" or "kirari.exe"
// followed by an option, "play" or a quoted file, to the closing backtick, a closing quote of the line, two
// spaces (the comment column of README.txt) or the end of the line. "play" is dropped, as main() does.
std::vector<std::vector<std::string>> published_commands(const std::filesystem::path& file) {
  std::vector<std::vector<std::string>> commands;
  std::ifstream in(file, std::ios::binary);
  for (std::string line; std::getline(in, line);) {
    // A Windows checkout (core.autocrlf) ends the lines in CRLF: the "\r" is the line's end, not part of the
    // last argument a user copies.
    if (line.ends_with('\r')) line.pop_back();
    for (std::size_t at = line.find("kirari"); at != std::string::npos; at = line.find("kirari", at + 1)) {
      const bool starts = at == 0 || std::string_view(" `/").contains(line[at - 1]);
      std::size_t next = at + std::string_view("kirari").size();
      if (line.compare(next, 4, ".exe") == 0) next += 4;
      if (!starts || line.compare(next, 1, " ") != 0) continue;
      std::string rest = line.substr(next + 1);
      if (const std::size_t end = rest.find_first_of('`'); end != std::string::npos) rest.resize(end);
      if (const std::size_t end = rest.find("  "); end != std::string::npos) rest.resize(end);
      if (!(rest.starts_with("-") || rest.starts_with("play ") || rest.starts_with('"'))) continue;
      std::vector<std::string> args;
      std::string arg;
      bool quoted = false;
      for (const char c : rest + ' ') {
        if (c == '"') {
          quoted = !quoted;
        } else if (c == ' ' && !quoted) {
          if (!arg.empty()) args.push_back(std::exchange(arg, {}));
        } else {
          arg += c;
        }
      }
      if (!args.empty() && args.front() == "play") args.erase(args.begin());
      if (!args.empty()) commands.push_back(std::move(args));
    }
  }
  return commands;
}

}  // namespace

// README, the issue template, the READMEs shipped in the archives and the documents: every command they give
// is one the player accepts as written (a trial option written there without --debug is refused).
TEST_CASE("kirari play: the commands published in the documents are accepted", "[app][options]") {
  const std::filesystem::path root = std::filesystem::path(KIRARI_APP_SOURCE_DIR) / ".." / "..";
  std::vector<std::filesystem::path> files{
      root / "README.md", root / "CONTRIBUTING.md", root / ".github/ISSUE_TEMPLATE/benchmark.yml",
      root / "tools/release/linux/README.txt", root / "tools/release/windows/README.txt"};
  for (const auto& entry : std::filesystem::directory_iterator(root / "docs"))
    if (entry.path().extension() == ".md") files.push_back(entry.path());
  std::size_t seen = 0;
  for (const auto& file : files) {
    for (const auto& command : published_commands(file)) {
      ++seen;
      const std::vector<std::string_view> args(command.begin(), command.end());
      const auto parsed = parse_play_options(args);
      INFO(file.filename().generic_string()
           << ": kirari "
           << std::accumulate(command.begin(), command.end(), std::string(),
                              [](std::string a, const auto& b) { return std::move(a) + b + ' '; }));
      CHECK(parsed);
    }
  }
  CHECK(seen >= 4);  // the README's call for testers, the template's, the Linux README's launch lines
}

}  // namespace kirari::app::play

namespace kirari::app::play {

TEST_CASE("Options: -h and -v are the help and the version, another -x is refused (D19-06)", "[app]") {
  const auto help = parse_play_options(std::vector<std::string_view>{"-h"});
  REQUIRE(help);
  CHECK(help->help);
  const auto version = parse_play_options(std::vector<std::string_view>{"-v"});
  REQUIRE(version);
  CHECK(version->version);
  const auto unknown = parse_play_options(std::vector<std::string_view>{"-x"});
  REQUIRE_FALSE(unknown);
  CHECK(unknown.error().code == RefusalCode::OptionUnknown);
  // After "--", a file named so.
  const auto file = parse_play_options(std::vector<std::string_view>{"--", "-h"});
  REQUIRE(file);
  CHECK(file->file == std::filesystem::path("-h"));
}

TEST_CASE("Options: a video given relative to the terminal's folder is played by its full path", "[app]") {
  for (const std::string_view given : {"ep.mkv", "season/ep.mkv"}) {
    CAPTURE(given);
    const auto options = parse_play_options(std::vector<std::string_view>{given});
    REQUIRE(options);
    const std::filesystem::path file = with_full_path(*options).file;
    CHECK(file == std::filesystem::current_path() / given);
    // The Export tab reads a relative name from the video's folder: the proposed one is not relative.
    CHECK(default_export_path(file, {.width = 1920, .height = 1080}, {}).is_absolute());
  }
  CHECK(with_full_path(PlayOptions{}).file.empty());  // without a file, the home screen
}

TEST_CASE("Options: an empty path is refused by name (D19-07)", "[app]") {
  const auto empty = parse_play_options(std::vector<std::string_view>{"--data-dir=", "a.mkv"});
  REQUIRE_FALSE(empty);
  CHECK(empty.error().code == RefusalCode::FieldMissing);
  CHECK(empty.error().detail.contains("--data-dir"));
}

TEST_CASE("Options: a run driven by a script, whichever option drives it", "[app]") {
  const auto scripted = [](std::string_view option) {
    const auto options = parse_play_options(std::vector<std::string_view>{option, "a.mkv"});
    REQUIRE(options);
    return scripted_run(*options);
  };
  for (const std::string_view option :
       {"--hidden", "--seconds=5", "--keys=1:Space", "--snapshot=a.ppm", "--bench-out=a.json"}) {
    INFO(option);
    CHECK(scripted(option));
  }
  CHECK_FALSE(scripted("--fullscreen"));
  CHECK_FALSE(scripted("--data-dir=trial"));  // a person may be in front of it
}

}  // namespace kirari::app::play
