#include "app/play/options.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <format>
#include <system_error>
#include <utility>

#include "app/play/i18n.h"
#include "app/play/scene_map_wait.h"
#include "app/play/settings.h"
#include "core/charconv.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

template <class T>
std::optional<T> number(std::string_view text) {
  T value{};
  const auto [end, error] = core::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
  return value;
}

// Secondes, décimales permises (« 12.5 »), en microsecondes dans limits::kSeconds.
std::expected<std::int64_t, Refusal> seconds(std::string_view option, std::string_view text) {
  const auto value = number<double>(text);
  // Comparé en double avant toute conversion : un double hors de l'int64 serait indéfini.
  if (!value || !std::isfinite(*value) || *value < 0.0 || *value > static_cast<double>(limits::kSeconds.hi) ||
      !limits::kSeconds.contains(static_cast<std::int64_t>(*value))) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("{}: \"{}\" is not a duration in seconds "
                              "between {} and {}",
                              option, text, limits::kSeconds.lo, limits::kSeconds.hi));
  }
  return std::llround(*value * 1e6);
}

std::expected<void, Refusal> window(std::string_view text, PlayOptions& options) {
  const auto x = text.find('x');
  const auto width = x == std::string_view::npos ? std::nullopt : number<int>(text.substr(0, x));
  const auto height = x == std::string_view::npos ? std::nullopt : number<int>(text.substr(x + 1));
  if (!width || !height || !limits::kWindowSide.contains(*width) || !limits::kWindowSide.contains(*height)) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("--window: \"{}\" is not a WxH size, sides from {} to {}", text,
                              limits::kWindowSide.lo, limits::kWindowSide.hi));
  }
  options.window_width = *width;
  options.window_height = *height;
  return {};
}

// Les options à valeur, dans l'ordre où elles se cherchent (--snapshot-at avant --snapshot).
constexpr std::array<std::string_view, 30> kValuedOptions{"--model",
                                                          "--window",
                                                          "--start",
                                                          "--seconds",
                                                          "--fullscreen-after",
                                                          "--stats",
                                                          "--snapshot-at",
                                                          "--snapshot-frames",
                                                          "--snapshot-media-at",
                                                          "--snapshot",
                                                          "--keys",
                                                          "--work-height",
                                                          "--rife-model",
                                                          "--anime-contrast",
                                                          "--anime-saturation",
                                                          "--anime-highlights",
                                                          "--rife",
                                                          "--truehdr-peak",
                                                          "--data-dir",
                                                          "--bake-looks",
                                                          "--bench-level",
                                                          "--bench-out",
                                                          "--rife-calm-model",
                                                          "--motion",
                                                          "--swap-mode",
                                                          "--vrr-margin",
                                                          "--pause-at",
                                                          "--gmfss-dir",
                                                          "--gmfss-budget",
                                                          "--scene-map-wait-us"};

// Les options qui ne donnent qu'un chemin.
using PathMember = std::optional<std::filesystem::path> PlayOptions::*;
std::optional<PathMember> path_option(std::string_view name) {
  constexpr std::array<std::pair<std::string_view, PathMember>, 9> kPaths{{
      {"--model", &PlayOptions::model},
      {"--data-dir", &PlayOptions::data_dir},
      {"--bake-looks", &PlayOptions::bake_looks},
      {"--bench-out", &PlayOptions::bench_out},
      {"--stats", &PlayOptions::stats},
      {"--snapshot", &PlayOptions::snapshot},
      {"--rife-model", &PlayOptions::rife_model},
      {"--rife-calm-model", &PlayOptions::rife_calm_model},
      {"--gmfss-dir", &PlayOptions::gmfss_dir},
  }};
  for (const auto& [option, member] : kPaths)
    if (option == name) return member;
  return std::nullopt;
}

// Dans l'ordre de MotionChoice.
std::expected<void, Refusal> motion(std::string_view text, PlayOptions& options) {
  constexpr std::array<std::string_view, 3> kNames{"rife", "drba", "gmfss"};
  const auto found = std::ranges::find(kNames, text);
  if (found == kNames.end())
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("--motion: \"{}\" is not rife, drba or gmfss", text));
  options.motion = static_cast<MotionChoice>(found - kNames.begin());
  return {};
}

std::expected<void, Refusal> gmfss_budget(std::string_view text, PlayOptions& options) {
  const auto comma = text.find(',');
  const auto pair = comma == std::string_view::npos ? std::nullopt : number<double>(text.substr(0, comma));
  const auto key = comma == std::string_view::npos ? std::nullopt : number<double>(text.substr(comma + 1));
  const auto valid = [](double ms) { return ms >= 0.001 && ms <= 1000.0; };
  if (!pair || !key || !valid(*pair) || !valid(*key))
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("--gmfss-budget: \"{}\" is not PAIR_MS,KEY_MS (0.001 to 1000 each)", text));
  options.gmfss_budget = PlayOptions::GmfssBudget{.pair_us = std::llround(*pair * 1000.0),
                                                  .key_us = std::llround(*key * 1000.0)};
  return {};
}

// « 3:Right,5.5:Space » : instants en secondes et noms de touches, dans l'ordre.
std::expected<void, Refusal> keys(std::string_view text, PlayOptions& options) {
  while (!text.empty()) {
    const auto comma = text.find(',');
    const std::string_view item = text.substr(0, comma);
    text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
    const auto colon = item.find(':');
    if (colon == std::string_view::npos || colon + 1 == item.size()) {
      return refuse(RefusalCode::FieldOutOfRange, std::format("--keys: \"{}\" is not S:key", item));
    }
    auto at = seconds("--keys", item.substr(0, colon));
    if (!at) return std::unexpected(std::move(at.error()));
    const std::string name(item.substr(colon + 1));
    // « click=XxY » : la souris arrive 0,1 s avant, comme une vraie main (ImGui n'active un
    // élément que s'il était déjà sous la souris).
    if (name.starts_with("click="))
      options.keys.emplace_back(std::max<std::int64_t>(*at - 100'000, 0), "mouse=" + name.substr(6));
    options.keys.emplace_back(*at, name);
  }
  std::ranges::stable_sort(options.keys, {}, &std::pair<std::int64_t, std::string>::first);
  return {};
}

// Option à valeur (« --nom=valeur » ou « --nom valeur ») : sa valeur, ou rien ; i passe la valeur séparée.
std::expected<std::optional<std::string_view>, Refusal> valued(std::span<const std::string_view> args,
                                                               std::size_t& i, std::string_view name) {
  const std::string_view arg = args[i];
  if (!arg.starts_with(name)) return std::nullopt;
  const std::string_view rest = arg.substr(name.size());
  if (rest.starts_with('=')) return rest.substr(1);
  if (!rest.empty()) return std::nullopt;  // « --modelX » n'est pas « --model »
  if (i + 1 >= args.size()) return refuse(RefusalCode::FieldMissing, std::format("{}: missing value", name));
  return args[++i];
}

// Les options d'essai (P2.35) : bascules des chantiers et mesures, acceptées avec --debug seulement.
// clang-format off
constexpr std::string_view kTrialOptions[]{
    "--rife-image", "--ring-rgb10a2", "--no-ring-rgb10a2", "--hdr-metadata", "--no-hdr-metadata",
    "--probe-nvdec", "--no-probe-nvdec", "--shot-cuts", "--no-shot-cuts", "--one-lane", "--lanes",
    "--skip-held", "--anime-shots", "--no-anime-shots", "--fast-steady", "--smooth-drawings", "--ring-watcher",
    "--no-ring-watcher", "--precise-wait", "--no-precise-wait", "--audio-pll", "--no-audio-pll",
    "--vsync-index", "--no-vsync-index", "--present", "--no-present", "--no-vrr", "--rife-calm-model",
    "--rife-warm", "--profile-dispatches", "--rife-encode-all", "--rife-at-slot", "--span-b-ahead", "--filtered-warp",
    "--warp-l2", "--rife-hwc8", "--no-rife-hwc8", "--rife-partitioned-graphs", "--no-tfix-cache", "--scene-map", "--no-tfix-fused",
    "--no-effect-highlights", "--shot-plan", "--no-span-reuse", "--no-span-tiles", "--rife-native",
    "--pair-triage", "--span-tiles-check", "--no-gmfss-native", "--no-span-native", "--span-native-edges",
    "--effect-mask-view", "--pause-at", "--span-tiles", "--tfix-native", "--no-scene-map",
    "--effect-highlights", "--no-rife-native", "--nvof-roundtrip", "--fused-layers",
    "--span-fp8-native-blocks", "--gmfss-feature-reuse", "--no-gmfss-feature-reuse",
    "--gmfss-budget", "--nvof-layer-guard", "--trt-cache-only", "--scene-parallax", "--trace-scene-layers", "--scene-map-wait-us",
    "--snapshot-interpolated", "--snapshot-media-at", "--snapshot-video-only", "--snapshot-presented", "--no-fused-graphs", "--grade-at-screen"};
// clang-format on

bool is_trial(std::string_view arg) {
  const std::string_view name = arg.substr(0, arg.find('='));
  return std::ranges::find(kTrialOptions, name) != std::ranges::end(kTrialOptions);
}

bool asks_debug(std::span<const std::string_view> args) {
  for (const std::string_view arg : args) {
    if (arg == "--") return false;
    if (arg == "--debug") return true;
  }
  return false;
}

struct Flag {
  std::string_view name;
  bool PlayOptions::* field;
  bool value;
};

// Les drapeaux sans valeur : leur champ de PlayOptions et ce qu'ils y posent.
constexpr Flag kFlags[]{
    {"--fullscreen", &PlayOptions::fullscreen, true},
    {"--hidden", &PlayOptions::hidden, true},
    {"--first-run", &PlayOptions::first_run, true},
    {"--rife-image", &PlayOptions::rife_image, true},
    {"--software-gpu", &PlayOptions::software_gpu, true},
    {"--sdr", &PlayOptions::sdr, true},
    {"--ring-rgb10a2", &PlayOptions::ring_rgb10a2, true},
    {"--no-ring-rgb10a2", &PlayOptions::ring_rgb10a2, false},
    {"--probe-nvdec", &PlayOptions::probe_nvdec, true},
    {"--no-probe-nvdec", &PlayOptions::probe_nvdec, false},
    {"--no-probe-flow", &PlayOptions::probe_flow, false},
    {"--shot-cuts", &PlayOptions::shot_cuts, true},
    {"--no-shot-cuts", &PlayOptions::shot_cuts, false},  // les coupes de l'interpolation par RIFE seul
    {"--shot-plan", &PlayOptions::shot_plan, true},
    {"--anime-shots", &PlayOptions::anime_shots, true},
    // Le relèvement fixe, la lumière de la scène mesurée en direct.
    {"--no-anime-shots", &PlayOptions::anime_shots, false},
    {"--effect-highlights", &PlayOptions::map_effects, true},
    {"--no-effect-highlights", &PlayOptions::effect_highlights, false},
    {"--effect-mask-view", &PlayOptions::effect_mask_view, true},
    {"--no-vrr", &PlayOptions::no_vrr, true},
    {"--display-loss-pressure", &PlayOptions::display_loss_pressure, true},
    {"--one-lane", &PlayOptions::one_lane, true},
    {"--lanes", &PlayOptions::lanes, true},
    {"--profile-dispatches", &PlayOptions::profile_dispatches, true},
    {"--filtered-warp", &PlayOptions::filtered_warp, true},
    {"--l2-keep", &PlayOptions::l2_keep, true},
    {"--warp-l2", &PlayOptions::warp_l2, true},
    {"--rife-hwc8", &PlayOptions::rife_hwc8, true},
    {"--no-rife-hwc8", &PlayOptions::rife_hwc8, false},
    {"--rife-partitioned-graphs", &PlayOptions::rife_partitioned_graphs, true},
    {"--span-native", &PlayOptions::span_native, true},  // le défaut, gardé pour les anciennes commandes
    {"--no-span-native", &PlayOptions::span_native, false},
    {"--span-native-edges", &PlayOptions::span_native_edges, true},
    {"--span-fp8-native-blocks", &PlayOptions::span_fp8_native_blocks, true},
    {"--rife-native", &PlayOptions::rife_native, true},  // le défaut, gardé pour les anciennes commandes
    {"--no-rife-native", &PlayOptions::rife_native, false},
    {"--gmfss-native", &PlayOptions::gmfss_native, true},  // le défaut, gardé pour les anciennes commandes
    {"--no-gmfss-native", &PlayOptions::gmfss_native, false},
    {"--gmflow-fast", &PlayOptions::gmflow_fast, true},
    {"--gmfss-feature-reuse", &PlayOptions::gmfss_feature_reuse, true},
    {"--no-gmfss-feature-reuse", &PlayOptions::gmfss_feature_reuse, false},
    {"--tfix-native", &PlayOptions::tfix_native, true},
    {"--trt-cache-only", &PlayOptions::trt_cache_only, true},
    {"--no-fused-graphs", &PlayOptions::no_fused_graphs, true},
    {"--no-tfix-fused", &PlayOptions::temporal_fix_fused, false},
    {"--rife-warm", &PlayOptions::rife_warm, true},
    {"--rife-encode-all", &PlayOptions::rife_encode_all, true},
    {"--rife-at-slot", &PlayOptions::rife_at_slot, true},
    {"--span-b-ahead", &PlayOptions::span_b_ahead, true},
    {"--fused-layers", &PlayOptions::fused_layers, true},
    {"--scene-map", &PlayOptions::scene_map, true},  // le défaut, gardé pour les anciennes commandes
    {"--no-scene-map", &PlayOptions::scene_map, false},
    {"--nvof-roundtrip", &PlayOptions::nvof_roundtrip, true},
    {"--scene-parallax", &PlayOptions::scene_parallax, true},
    {"--trace-scene-layers", &PlayOptions::trace_scene_layers, true},
    {"--grade-at-screen", &PlayOptions::grade_at_screen, true},
    {"--snapshot-interpolated", &PlayOptions::snapshot_interpolated, true},
    {"--snapshot-video-only", &PlayOptions::snapshot_video_only, true},
    {"--snapshot-presented", &PlayOptions::snapshot_presented, true},
    {"--nvof-layer-guard", &PlayOptions::nvof_layer_guard, true},
    {"--skip-held", &PlayOptions::skip_held, true},
    {"--no-span-reuse", &PlayOptions::span_reuse, false},
    {"--span-tiles", &PlayOptions::span_tiles, true},  // le défaut, gardé pour les anciennes commandes
    {"--no-span-tiles", &PlayOptions::span_tiles, false},
    {"--span-tiles-check", &PlayOptions::span_tiles_check, true},
    {"--fast-steady", &PlayOptions::fast_steady, true},
    {"--smooth-drawings", &PlayOptions::smooth_drawings, true},
    {"--no-tfix-cache", &PlayOptions::temporal_fix_whole, true},
    {"--pair-triage", &PlayOptions::pair_triage, true},
    {"--ring-watcher", &PlayOptions::ring_watcher, true},
    {"--no-ring-watcher", &PlayOptions::ring_watcher, false},
    {"--precise-wait", &PlayOptions::precise_wait, true},
    {"--no-precise-wait", &PlayOptions::precise_wait, false},
    {"--audio-pll", &PlayOptions::audio_pll, true},
    {"--no-audio-pll", &PlayOptions::audio_pll, false},
    {"--vsync-index", &PlayOptions::vsync_index, true},
    {"--no-vsync-index", &PlayOptions::vsync_index, false},
};

// --relaunched=gpu-lost|engine-updated : posé par main.cpp sur le processus relancé (B39-01).
std::expected<RelaunchedFor, Refusal> relaunched_reason(std::string_view arg) {
  const std::string_view reason = arg.substr(std::string_view("--relaunched=").size());
  for (const RelaunchedFor known :
       {RelaunchedFor::GpuLost, RelaunchedFor::EngineUpdated, RelaunchedFor::Settings})
    if (reason == relaunched_name(known)) return known;
  return refuse(RefusalCode::FieldOutOfRange, std::format("{}: gpu-lost or engine-updated", arg));
}

// Les réglages fins : le peps du grade (--anime-*, en %) et la cadence haute (cadence_watch.h).
std::expected<void, Refusal> tuning(std::string_view name, std::string_view text, PlayOptions& options) {
  if (name == "--swap-mode") {
    const auto mode = parse_swap_mode(text);
    if (!mode)
      return refuse(RefusalCode::FieldOutOfRange,
                    std::format("--swap-mode: \"{}\" is not fifo, mailbox, immediate or relaxed", text));
    options.swap_mode = *mode;
    return {};
  }
  if (name == "--vrr-margin") {
    const auto margin = number<double>(text);
    if (!margin || !(*margin >= 0.0 && *margin <= 10.0))  // NaN aussi
      return refuse(RefusalCode::FieldOutOfRange,
                    std::format("--vrr-margin: \"{}\" is not a margin from 0 to 10 %", text));
    options.vrr_margin_pct = *margin;
    return {};
  }
  const auto percent = number<int>(text);
  if (!percent || *percent < 0 || *percent > 200)
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("{}: \"{}\" is not a percentage between 0 and 200", name, text));
  if (name == "--anime-contrast") options.anime_contrast = *percent;
  if (name == "--anime-saturation") options.anime_saturation = *percent;
  if (name == "--anime-highlights") options.anime_highlights = *percent;
  return {};
}

bool set_flag(std::string_view arg, PlayOptions& options) {
  const auto flag = std::ranges::find(kFlags, arg, &Flag::name);
  if (flag == std::ranges::end(kFlags)) return false;
  options.*(flag->field) = flag->value;
  if (arg == "--scene-map") options.given.emplace_back(arg);
  return true;
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity,readability-function-size)
std::expected<PlayOptions, Refusal> parse_play_options(std::span<const std::string_view> args) {
  PlayOptions options;
  options.debug = asks_debug(args);
  bool only_files = false;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (!only_files && !options.debug && is_trial(arg))
      return refuse(RefusalCode::OptionUnknown, std::format("{}: trial option, give --debug too", arg));
    if (only_files || !arg.starts_with("--")) {
      if (!options.file.empty()) {
        return refuse(RefusalCode::OptionUnknown,
                      std::format("one file at a time: \"{}\" is one too many", arg));
      }
      options.file = std::filesystem::path(arg);
      continue;
    }
    if (arg == "--") {
      only_files = true;
    } else if (arg == "--help" || arg == "--version") {
      (arg == "--help" ? options.help : options.version) = true;
    } else if (arg == "--debug" || set_flag(arg, options)) {
      // --debug est lu avant la boucle (asks_debug) ; set_flag pose un drapeau d'essai de kFlags
    } else if (arg == "--no-upscale") {
      options.upscale = false;
      options.given.emplace_back(arg);
    } else if (arg == "--no-restore-lines") {  // l'essai B de « Restaurer les traits » (kirari compare)
      options.given.emplace_back(arg);
    } else if (arg == "--mute") {
      options.mute = true;
      options.given.emplace_back(arg);
    } else if (arg == "--no-hdr-metadata" || arg == "--hdr-metadata=off") {
      options.kde_sdr_nits.reset();
      options.kde_sdr_auto = false;
    } else if (arg == "--hdr-metadata" || arg.starts_with("--hdr-metadata=")) {
      options.kde_sdr_nits = kDefaultKdeSdrNits;
      options.kde_sdr_auto = arg == "--hdr-metadata";
      if (arg.size() > std::string_view("--hdr-metadata").size()) {
        const std::string_view text = arg.substr(std::string_view("--hdr-metadata=").size());
        const auto nits = number<int>(text);
        if (!nits || *nits < 50 || *nits > 1000)
          return refuse(
              RefusalCode::FieldOutOfRange,
              std::format("--hdr-metadata: \"{}\" is not an SDR brightness from 50 to 1000 nits", text));
        options.kde_sdr_nits = static_cast<double>(*nits);
      }
    } else if (arg.starts_with("--present=")) {
      const auto wanted = parse_present(arg.substr(std::string_view("--present=").size()));
      if (!wanted)
        return refuse(RefusalCode::FieldOutOfRange,
                      std::format("{}: auto, timing, timing-absolute, wait, wayland or open", arg));
      options.present = *wanted;
    } else if (arg == "--no-present") {
      options.present = PresentWanted::Open;
    } else if (arg == "--no-resume") {
      options.resume = false;
    } else if (arg.starts_with("--relaunched=")) {
      auto reason = relaunched_reason(arg);
      if (!reason) return std::unexpected(std::move(reason.error()));
      options.relaunched = *reason;
    } else if (arg == "--register" || arg == "--unregister") {
      const Registration wanted = arg == "--register" ? Registration::Register : Registration::Unregister;
      if (options.registration != Registration::None && options.registration != wanted)
        return refuse(RefusalCode::OptionUnknown, "--register and --unregister together");
      options.registration = wanted;
    } else {
      std::expected<void, Refusal> applied;
      bool known = false;
      for (const std::string_view name : kValuedOptions) {
        auto value = valued(args, i, name);
        if (!value) return std::unexpected(std::move(value.error()));
        if (!*value) continue;
        known = true;
        options.given.emplace_back(name);
        const std::string_view text = **value;
        if (const auto member = path_option(name)) {
          options.*(*member) = std::filesystem::path(text);
        } else if (name == "--motion") {
          applied = motion(text, options);
        } else if (name == "--gmfss-budget") {
          applied = gmfss_budget(text, options);
        } else if (name == "--scene-map-wait-us") {
          const auto us = number<int>(text);
          if (!us || *us < 0 || *us > kSceneWaitMaxUs)
            return refuse(RefusalCode::FieldOutOfRange,
                          std::format("{}: '{}' outside 0 to {} microseconds", name, text, kSceneWaitMaxUs));
          options.scene_map_wait_us = *us;
        } else if (name == "--window") {
          applied = window(text, options);
        } else if (name == "--bench-level") {
          const auto level = text == "auto" ? std::optional<int>(-1) : number<int>(text);
          if (!level || *level < -1 || *level >= 5)
            return refuse(RefusalCode::FieldOutOfRange,
                          std::format("--bench-level: \"{}\" is neither auto nor 0 to 4", text));
          options.bench_level = level;
        } else if (name == "--keys") {
          applied = keys(text, options);
        } else if (name == "--snapshot-frames") {
          const auto frames = number<int>(text);
          if (!frames || *frames < 1 || *frames > kMaxSnapshotFrames)
            return refuse(RefusalCode::FieldOutOfRange,
                          std::format("--snapshot-frames: \"{}\" outside 1 to {}", text, kMaxSnapshotFrames));
          options.snapshot_frames = *frames;
        } else if (name == "--truehdr-peak") {
          // Les bornes de play.toml (limits::), 0 pour « celui de l'écran ».
          const auto setting = number<int>(text);
          const core::Range<int> range = limits::kTrueHdrPeak;
          if (!setting || !(range.contains(*setting) || *setting == 0)) {
            return refuse(RefusalCode::FieldOutOfRange,
                          std::format("{}: \"{}\" outside {} to {}", name, text, range.lo, range.hi));
          }
          options.true_hdr_peak = *setting;
        } else if (name.starts_with("--anime-") || name == "--swap-mode" || name == "--vrr-margin") {
          applied = tuning(name, text, options);
        } else if (name == "--rife") {
          const auto factor = parse_factor(text);
          if (!factor) {
            return refuse(RefusalCode::FieldOutOfRange,
                          std::format("--rife: \"{}\" is not a factor between {} and {} (whole or half)",
                                      text, limits::kRifeFactor.lo, limits::kRifeFactor.hi));
          }
          options.rife_factor = factor->num;
          options.rife_factor_den = factor->den;
        } else if (name == "--work-height") {
          const auto lines = number<int>(text);
          if (!lines || !limits::kWorkHeight.contains(*lines)) {
            return refuse(RefusalCode::FieldOutOfRange,
                          std::format("--work-height: \"{}\" is not a line count between {} and {}", text,
                                      limits::kWorkHeight.lo, limits::kWorkHeight.hi));
          }
          options.work_height = *lines;
        } else {
          auto us = seconds(name, text);
          if (!us) return std::unexpected(std::move(us.error()));
          if (name == "--start") options.start_us = *us;
          if (name == "--seconds") options.stop_after_us = *us;
          if (name == "--fullscreen-after") options.fullscreen_after_us = *us;
          if (name == "--snapshot-at") options.snapshot_at_us = *us;
          if (name == "--snapshot-media-at") options.snapshot_media_at_us = *us;
          if (name == "--pause-at") options.pause_at_us = *us;
        }
        break;
      }
      if (!applied) return std::unexpected(std::move(applied.error()));
      if (!known) return refuse(RefusalCode::OptionUnknown, std::format("unknown option: {}", arg));
    }
  }
  if (options.registration != Registration::None && !options.file.empty()) {
    return refuse(RefusalCode::OptionUnknown, "--register and --unregister take no video file");
  }
  if (options.snapshot_presented) {
    if (!options.snapshot)
      return refuse(RefusalCode::OptionUnknown, "--snapshot-presented requires --snapshot=FILE");
    options.snapshot_video_only = true;
  }
  if (options.rife_partitioned_graphs && (options.rife_native || options.no_fused_graphs))
    return refuse(RefusalCode::OptionUnknown,
                  "--rife-partitioned-graphs requires --no-rife-native, without --no-fused-graphs");
  return options;  // sans fichier : l'écran d'accueil (home_screen.h)
}

std::string_view relaunched_name(RelaunchedFor reason) {
  switch (reason) {
    case RelaunchedFor::GpuLost:
      return "gpu-lost";
    case RelaunchedFor::EngineUpdated:
      return "engine-updated";
    case RelaunchedFor::Settings:
      return "settings";
    case RelaunchedFor::None:
      break;
  }
  return {};
}

bool PlayOptions::was_given(std::string_view name) const {
  return std::ranges::find(given, name) != given.end();
}

bool span_runs(bool upscale, bool restore_lines, int source_height, int work_height) {
  if (!upscale) return false;
  return restore_lines || work_height <= 0 || source_height <= work_height;
}

WorkSize work_size(int width, int height, int work_height) {
  if (work_height <= 0 || height <= work_height || width <= 0 || height <= 0) return {width, height};
  const auto scaled = static_cast<int>(std::lround(static_cast<double>(width) * work_height / height));
  return {std::max(2, scaled + (scaled % 2)), work_height};
}

int span_height_cap(int width, int height) {
  constexpr int kHalfWidth = kMaxOutputWidth / 2;
  constexpr int kHalfHeight = kMaxOutputHeight / 2;
  if (width <= 0 || height <= 0) return kHalfHeight;
  int lines = std::min(kHalfHeight, static_cast<int>(static_cast<long long>(kHalfWidth) * height / width));
  lines -= lines % 2;
  // work_size arrondit la largeur puis la rend paire : une ligne de moins tant qu'elle dépasse.
  while (lines > 2 && work_size(width, height, lines).width > kHalfWidth) lines -= 2;
  return std::max(2, lines);
}

WorkSize chain_work_size(bool upscale, bool restore_lines, int width, int height, int work_height) {
  const bool runs = span_runs(upscale, restore_lines, height, work_height);
  if (upscale && !runs) return work_size(width, height, 0);
  if (!runs) return work_size(width, height, work_height);
  const int cap = span_height_cap(width, height);
  const int lines = work_height > 0 ? std::min(work_height, cap) : cap;
  return work_size(width, height, lines);
}

std::expected<BenchOptions, Refusal> parse_bench_options(std::span<const std::string_view> args) {
  BenchOptions options;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (!arg.starts_with("--")) {
      if (!options.file.empty())
        return refuse(RefusalCode::OptionUnknown,
                      std::format("one file at a time: \"{}\" is one too many", arg));
      options.file = std::filesystem::path(arg);
    } else if (arg == "--help") {
      options.help = true;
    } else if (arg == "--windowed") {
      options.fullscreen = false;
    } else if (arg == "--visible") {
      options.silent = false;
    } else if (auto report = valued(args, i, "--report"); !report) {
      return std::unexpected(std::move(report.error()));
    } else if (*report) {
      options.report = std::filesystem::path(**report);
    } else if (auto length = valued(args, i, "--seconds"); !length) {
      return std::unexpected(std::move(length.error()));
    } else if (*length) {
      const auto value = number<int>(**length);
      if (!value || *value < 5 || *value > 120)
        return refuse(RefusalCode::FieldOutOfRange,
                      std::format("--seconds: \"{}\" is not a duration from 5 to 120 s", **length));
      options.seconds = *value;
    } else {
      return refuse(RefusalCode::OptionUnknown, std::format("unknown option: {}", arg));
    }
  }
  return options;  // sans fichier : la séquence de test du lecteur (media/bench_clip.h)
}

std::expected<CompareOptions, Refusal> parse_compare_options(std::span<const std::string_view> args) {
  CompareOptions options;
  const auto words = [](std::string_view text) {
    std::vector<std::string> out;
    while (!text.empty()) {
      const auto space = text.find(' ');
      if (space != 0) out.emplace_back(text.substr(0, space));
      text = space == std::string_view::npos ? std::string_view{} : text.substr(space + 1);
    }
    return out;
  };
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (!arg.starts_with("--")) {
      if (!options.file.empty())
        return refuse(RefusalCode::OptionUnknown,
                      std::format("one file at a time: \"{}\" is one too many", arg));
      options.file = std::filesystem::path(arg);
      continue;
    }
    if (arg == "--help") {
      options.help = true;
      continue;
    }
    if (arg == "--windowed") {
      options.fullscreen = false;
      continue;
    }
    bool known = false;
    for (const std::string_view name :
         {"--a-settings", "--b-settings", "--a", "--b", "--report", "--seconds"}) {
      auto value = valued(args, i, name);
      if (!value) return std::unexpected(std::move(value.error()));
      if (!*value) continue;
      known = true;
      const std::string_view text = **value;
      if (name == "--a") options.a = words(text);
      if (name == "--b") options.b = words(text);
      if (name == "--a-settings") options.a_settings = std::filesystem::path(text);
      if (name == "--b-settings") options.b_settings = std::filesystem::path(text);
      if (name == "--report") options.report = std::filesystem::path(text);
      if (name == "--seconds") {
        const auto value_s = number<int>(text);
        if (!value_s || *value_s < 5 || *value_s > 120)
          return refuse(RefusalCode::FieldOutOfRange,
                        std::format("--seconds: \"{}\" is not a duration from 5 to 120 s", text));
        options.seconds = *value_s;
      }
      break;
    }
    if (!known) return refuse(RefusalCode::OptionUnknown, std::format("unknown option: {}", arg));
  }
  if (!options.help && options.file.empty())
    return refuse(RefusalCode::FieldMissing, "kirari compare: the video to play is missing");
  return options;
}

std::vector<std::filesystem::path> default_model_candidates(const std::filesystem::path& home,
                                                            const std::filesystem::path& bundled) {
  // B18-06 : le modèle livré, vérifié avec le paquet, passe avant une installation d'AnimeJaNai faite à la
  // main, dont le fichier de même nom peut être d'une autre version.
  std::vector<std::filesystem::path> candidates;
  if (!bundled.empty()) candidates.push_back(bundled / "onnx" / kDefaultModelFile);
  candidates.push_back(home / ".local/share/AnimeJaNai-HDR-linux/animejanai/onnx" / kDefaultModelFile);
  candidates.push_back(
      home /
      "Documents/mpv-AnimeJaNai-HDR/BuildMpvUpscale2xAnimeJaNai/mpv-upscale-2x_animejanai/animejanai/onnx" /
      kDefaultModelFile);
  return candidates;
}

bool valid_factor(Factor factor) {
  if (factor.den == 1) return limits::kRifeFactor.contains(factor.num);
  return factor.den == 2 && factor.num % 2 == 1 && factor.num >= 3 && factor.num < 2 * limits::kRifeFactor.hi;
}

std::optional<Factor> parse_factor(std::string_view text) {
  Factor factor;
  const std::size_t point = text.find_first_of(".,");
  if (point == std::string_view::npos) {
    const auto whole = number<int>(text);
    if (!whole) return std::nullopt;
    factor.num = *whole;
  } else {
    const auto whole = number<int>(text.substr(0, point));
    const std::string_view fraction = text.substr(point + 1);
    if (!whole || (fraction != "5" && fraction != "0")) return std::nullopt;
    factor = fraction == "5" ? Factor{.num = 2 * *whole + 1, .den = 2} : Factor{.num = *whole, .den = 1};
  }
  if (!valid_factor(factor)) return std::nullopt;
  return factor;
}

std::string factor_text(Factor factor) {
  if (factor.den == 2) return std::format("×{}{}5", factor.num / 2, i18n::decimal_point());
  if (factor.den <= 1 || factor.num % factor.den == 0)
    return std::format("×{}", factor.num / std::max(factor.den, 1));
  // Un facteur de l'Auto (palier fin ou fraction exacte d'un écran fixe) : deux décimales, « ×3,44 ».
  const long centi = std::lround(100.0 * factor.num / factor.den);
  return std::format("×{}{}{:02}", centi / 100, i18n::decimal_point(), centi % 100);
}

std::vector<std::filesystem::path> default_rife_candidates(const std::filesystem::path& home,
                                                           const std::filesystem::path& bundled) {
  const std::array files{kDefaultRifeFile};
  return default_rife_candidates(home, files, bundled);
}

std::vector<std::filesystem::path> default_rife_candidates(const std::filesystem::path& home,
                                                           std::span<const std::string_view> files,
                                                           const std::filesystem::path& bundled) {
  std::vector<std::filesystem::path> dirs;
  if (!bundled.empty()) dirs.push_back(bundled / "rife");  // le paquet d'abord (B18-06)
  dirs.push_back(home / ".local/share/AnimeJaNai-HDR-linux/animejanai/rife");
  dirs.push_back(home / ".local/share/AnimeJaNai/animejanai/rife");
  std::vector<std::filesystem::path> candidates;
  for (const std::filesystem::path& dir : dirs) {
    for (const std::string_view file : files) candidates.push_back(dir / file);
  }
  return candidates;
}

namespace {

// Le fichier donné par l'option (il doit exister), sinon le premier candidat présent. Un nom seul, sans
// dossier (« rife_v4.25.onnx »), absent du dossier courant, se cherche dans les dossiers des candidats
// (A18-18) : le banc et la ligne de commande nomment un modèle du catalogue sans savoir où il est installé.
std::expected<std::filesystem::path, Refusal> find_file(const std::optional<std::filesystem::path>& given,
                                                        std::string_view option, std::string_view what,
                                                        std::span<const std::filesystem::path> candidates) {
  std::error_code error;
  if (given) {
    if (std::filesystem::is_regular_file(*given, error)) return *given;
    if (!given->has_parent_path()) {
      for (const auto& path : candidates) {
        std::filesystem::path beside = path.parent_path() / *given;
        if (std::filesystem::is_regular_file(beside, error)) return beside;
      }
    }
    return refuse(RefusalCode::ModelUnreadable,
                  std::format("{}: {} not found", option, core::to_utf8(*given)));
  }
  std::string tried;
  for (const auto& path : candidates) {
    if (std::filesystem::is_regular_file(path, error)) return path;
    tried += std::format("\n  {}", core::to_utf8(path));
  }
  return refuse(RefusalCode::ModelUnreadable, std::format("default {} not found:{}", what, tried));
}

}  // namespace

std::expected<std::filesystem::path, Refusal> find_model(const PlayOptions& options,
                                                         std::span<const std::filesystem::path> candidates) {
  return find_file(options.model, "--model", "AnimeJaNai model", candidates);
}

std::expected<std::filesystem::path, Refusal> find_rife_model(
    const PlayOptions& options, std::span<const std::filesystem::path> candidates) {
  return find_file(options.rife_model, "--rife-model", "RIFE model", candidates);
}

}  // namespace kirari::app::play
