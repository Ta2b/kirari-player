// Reading the options of "kirari play", "kirari bench" and "kirari compare": the contract is in options.h,
// the help in options_usage.cpp, the registry of trial options in trial_options.h.
#include "app/play/player/options.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <format>
#include <system_error>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/player/trial_options.h"
#include "app/play/settings/settings.h"
#include "core/charconv.h"
#include "core/log_redact.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

// --- Values and flags of "play" ---

namespace {

template <class T>
std::optional<T> number(std::string_view text) {
  T value{};
  const auto [end, error] = core::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
  return value;
}

// Seconds, decimals allowed ("12.5"), in microseconds within limits::kSeconds.
std::expected<std::int64_t, Refusal> seconds(std::string_view option, std::string_view text) {
  const auto value = number<double>(text);
  // Compared as a double before any conversion: a double outside int64 would be undefined.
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
  options.window_asked = true;
  return {};
}

// The options with a value, in the order they are looked up (--snapshot-at before --snapshot).
constexpr std::array<std::string_view, 27> kValuedOptions{
    "--model",        "--window",      "--start",           "--seconds",          "--fullscreen-after",
    "--stats",        "--snapshot-at", "--snapshot-frames", "--snapshot",         "--keys",
    "--work-height",  "--rife-model",  "--anime-contrast",  "--anime-saturation", "--rife",
    "--truehdr-peak", "--data-dir",    "--bake-looks",      "--bench-level",      "--bench-out",
    "--motion",       "--swap-mode",   "--vrr-margin",      "--pause-at",         "--gmfss-dir",
    "--display-hz",   "--display-peak"};

// The options that only give a path.
using PathMember = std::optional<std::filesystem::path> PlayOptions::*;
std::optional<PathMember> path_option(std::string_view name) {
  constexpr std::array<std::pair<std::string_view, PathMember>, 8> kPaths{{
      {"--model", &PlayOptions::model},
      {"--data-dir", &PlayOptions::data_dir},
      {"--bake-looks", &PlayOptions::bake_looks},
      {"--bench-out", &PlayOptions::bench_out},
      {"--stats", &PlayOptions::stats},
      {"--snapshot", &PlayOptions::snapshot},
      {"--rife-model", &PlayOptions::rife_model},
      {"--gmfss-dir", &PlayOptions::gmfss_dir},
  }};
  for (const auto& [option, member] : kPaths)
    if (option == name) return member;
  return std::nullopt;
}

// In MotionChoice's order.
std::expected<void, Refusal> motion(std::string_view text, PlayOptions& options) {
  constexpr std::array<std::string_view, 3> kNames{"rife", "drba", "gmfss"};
  const auto found = std::ranges::find(kNames, text);
  if (found == kNames.end())
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("--motion: \"{}\" is not rife, drba or gmfss", text));
  options.motion = static_cast<MotionChoice>(found - kNames.begin());
  return {};
}

// "3:Right,5.5:Space": instants in seconds and key names, in order.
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
    // "click=XxY": the mouse arrives 0.1 s before, like a real hand (ImGui only activates an item if it was
    // already under the mouse).
    if (name.starts_with("click="))
      options.keys.emplace_back(std::max<std::int64_t>(*at - 100'000, 0), "mouse=" + name.substr(6));
    options.keys.emplace_back(*at, name);
  }
  std::ranges::stable_sort(options.keys, {}, &std::pair<std::int64_t, std::string>::first);
  return {};
}

// Option with a value ("--name=value" or "--name value"): its value, or nothing; i skips the separate value.
std::expected<std::optional<std::string_view>, Refusal> valued(std::span<const std::string_view> args,
                                                               std::size_t& i, std::string_view name) {
  const std::string_view arg = args[i];
  if (!arg.starts_with(name)) return std::nullopt;
  const std::string_view rest = arg.substr(name.size());
  if (rest.starts_with('=')) return rest.substr(1);
  if (!rest.empty()) return std::nullopt;  // "--modelX" is not "--model"
  if (i + 1 >= args.size()) return refuse(RefusalCode::FieldMissing, std::format("{}: missing value", name));
  return args[++i];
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

// The flags without a value: their PlayOptions field and what they set there.
constexpr Flag kFlags[]{
    {"--fullscreen", &PlayOptions::fullscreen, true},
    {"--hidden", &PlayOptions::hidden, true},
    {"--log-debug", &PlayOptions::log_debug, true},
    {"--first-run", &PlayOptions::first_run, true},
    {"--rife-image", &PlayOptions::rife_image, true},
    {"--software-gpu", &PlayOptions::software_gpu, true},
    {"--sdr", &PlayOptions::sdr, true},
    {"--ring-rgb10a2", &PlayOptions::ring_rgb10a2, true},
    {"--no-ring-rgb10a2", &PlayOptions::ring_rgb10a2, false},
    {"--no-probe-nvdec", &PlayOptions::probe_nvdec, false},
    {"--shot-plan", &PlayOptions::shot_plan, true},
    // The fixed lift, the scene light measured live.
    {"--no-anime-shots", &PlayOptions::anime_shots, false},
    {"--no-vrr", &PlayOptions::no_vrr, true},
    {"--gmfss-lanes", &PlayOptions::gmfss_lanes, true},
    {"--profile-dispatches", &PlayOptions::profile_dispatches, true},
    {"--vk-no-matrix", &PlayOptions::vk_no_matrix, true},
    {"--vk-autotune", &PlayOptions::vk_autotune, true},
    {"--vk-coopmat-m8", &PlayOptions::vk_coopmat_m8, true},
    {"--vk-weights-columns", &PlayOptions::vk_weights_columns, true},
    {"--no-skip-held", &PlayOptions::skip_held, false},
    {"--no-kernel-check", &PlayOptions::kernel_check, false},
    {"--span-tiles-check", &PlayOptions::span_tiles_check, true},
    {"--no-emitters", &PlayOptions::no_emitters, true},
    {"--emitters-mask", &PlayOptions::emitters_mask, true},
    {"--smooth-drawings", &PlayOptions::smooth_drawings, true},
    {"--export-vulkan-frames", &PlayOptions::export_vulkan_frames, true},
};

// --relaunched=gpu-lost|engine-updated|settings|cuda-crash|surface-lost: set by main.cpp on the relaunched
// process.
std::expected<RelaunchedFor, Refusal> relaunched_reason(std::string_view arg) {
  const std::string_view reason = arg.substr(std::string_view("--relaunched=").size());
  for (const RelaunchedFor known :
       {RelaunchedFor::GpuLost, RelaunchedFor::EngineUpdated, RelaunchedFor::Settings,
        RelaunchedFor::CudaCrash, RelaunchedFor::SurfaceLost})
    if (reason == relaunched_name(known)) return known;
  return refuse(RefusalCode::FieldOutOfRange,
                std::format("{}: gpu-lost, engine-updated, settings, cuda-crash or surface-lost", arg));
}

// The fine settings: the grade's punch (--anime-*, in %) and the high frame rate (cadence_watch.h).
// The options tuning() reads.
bool is_tuning(std::string_view name) {
  return name.starts_with("--anime-") || name == "--swap-mode" || name == "--vrr-margin" ||
         name == "--display-hz" || name == "--display-peak";
}

std::expected<void, Refusal> tuning(std::string_view name, std::string_view text, PlayOptions& options) {
  if (name == "--swap-mode") {
    const auto mode = parse_swap_mode(text);
    if (!mode)
      return refuse(RefusalCode::FieldOutOfRange,
                    std::format("--swap-mode: \"{}\" is not fifo, mailbox, immediate or relaxed", text));
    options.swap_mode = *mode;
    return {};
  }
  if (name == "--display-hz") {
    const auto hz = number<double>(text);
    if (!hz || !(*hz >= 20.0 && *hz <= 1000.0))  // NaN too
      return refuse(RefusalCode::FieldOutOfRange,
                    std::format("--display-hz: \"{}\" is not a refresh rate from 20 to 1000 Hz", text));
    options.display_hz = *hz;
    return {};
  }
  if (name == "--display-peak") {
    const auto nits = number<double>(text);
    if (!nits || !std::isfinite(*nits) || *nits <= 0.0)
      return refuse(RefusalCode::FieldOutOfRange, std::format("--display-peak: \"{}\" is not a peak", text));
    options.display_peak = *nits;
    return {};
  }
  if (name == "--vrr-margin") {
    const auto margin = number<double>(text);
    if (!margin || !(*margin >= 0.0 && *margin <= 10.0))  // NaN too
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
  return {};
}

// The removed options: an old command is still read, without effect, and the log says so (main.cpp). Some no
// longer did anything, others set the default; the trials against TensorRT left with it; the trial and
// fallback options either became the default or left.
// clang-format off
constexpr std::string_view kRetiredFlags[]{
    "--no-probe-flow", "--effect-highlights", "--guided-glows", "--no-guided-glows", "--fused-layers",
    "--scene-map", "--no-scene-map", "--nvof-roundtrip", "--nvof-layer-guard", "--pair-triage",
    "--probe-nvdec", "--shot-cuts", "--anime-shots", "--rife-hwc8", "--span-native", "--rife-native",
    "--gmfss-native", "--gmfss-feature-reuse", "--span-tiles", "--ring-watcher", "--precise-wait",
    "--audio-pll", "--vsync-index", "--fast-steady", "--filtered-warp", "--l2-keep", "--warp-l2",
    "--skip-held", "--grain-split", "--tfix-native", "--packed-warp", "--gmfss-direct-splats",
    "--gmflow-fast", "--no-rife-hwc8", "--no-span-native", "--no-rife-native", "--no-gmfss-native",
    "--no-tfix-native", "--trt-cache-only", "--span-early", "--tfix-conf-fused", "--span-b-ahead",
    "--rife-warm", "--measure-lane", "--tfix-tile48", "--span-l2-discard", "--marginal-service", "--lanes",
    "--interpolate-first", "--no-span-reuse", "--no-span-tiles", "--rife-encode-all", "--rife-at-slot",
    "--no-pose-field", "--no-ring-watcher", "--no-precise-wait", "--no-audio-pll", "--no-vsync-index", "--vk-tile-weights", "--vk-wino-cn", "--vk-store16",
    "--no-effect-highlights", "--effect-mask-view", "--effect-mask-raw", "--effect-halo",
    "--effect-spark-context", "--effect-cap", "--no-shot-cuts", "--display-loss-pressure",
    "--no-gmfss-feature-reuse", "--vk-int8-dot4", "--exact-pose-time", "--one-lane"};
// The removed options that took a value ("--name=value" or "--name value"): the value is read and forgotten.
constexpr std::string_view kRetiredValued[]{"--rife-calm-model", "--anime-highlights"};
// clang-format on

}  // namespace

std::string_view retired_option(std::string_view arg) {
  const std::string_view name = arg.substr(0, arg.find('='));
  if (std::ranges::contains(kRetiredValued, name)) return name;
  return std::ranges::contains(kRetiredFlags, arg) ? arg : std::string_view();
}

namespace {

// A flag of kFlags or a removed option; i skips the separate value of a removed option with a value.
bool set_flag(std::span<const std::string_view> args, std::size_t& i, PlayOptions& options) {
  const std::string_view arg = args[i];
  if (const std::string_view retired = retired_option(arg); !retired.empty()) {
    if (std::ranges::contains(kRetiredValued, arg) && i + 1 < args.size()) ++i;
    options.retired_flags.emplace_back(retired);
    return true;
  }
  const auto flag = std::ranges::find(kFlags, arg, &Flag::name);
  if (flag == std::ranges::end(kFlags)) return false;
  options.*(flag->field) = flag->value;
  return true;
}

// The constraints on the options as a whole, once the arguments are read.
std::expected<PlayOptions, Refusal> validate_play_options(PlayOptions options) {
  if (options.registration != Registration::None && !options.file.empty()) {
    return refuse(RefusalCode::OptionUnknown, "--register and --unregister take no video file");
  }
  if (options.model && options.model->extension() == ".span8")
    return refuse(RefusalCode::OptionUnknown, kSpanPackageRefusal);
  // A visible window presents at its screen's real refresh rate and in its real HDR: only a hidden run
  // simulates others.
  if (options.display_hz > 0.0 && !options.hidden)
    return refuse(RefusalCode::OptionUnknown, "--display-hz needs --hidden");
  if (options.display_peak > 0.0 && !options.hidden)
    return refuse(RefusalCode::OptionUnknown, "--display-peak needs --hidden");
  return options;  // without a file: the home screen (home_screen.h)
}

// An argument without "--": the video, one at a time, or a short form a user types by habit (-h, -?, -v). Any
// other "-x" is an option, not a file: a file named so is given after "--" (only_files).
std::expected<void, Refusal> file_or_short(std::string_view arg, bool only_files, PlayOptions& options) {
  if (!only_files && (arg == "-h" || arg == "-?" || arg == "-v")) {
    (arg == "-v" ? options.version : options.help) = true;
    return {};
  }
  if (!only_files && arg.size() == 2 && arg.front() == '-')
    return refuse(RefusalCode::OptionUnknown, std::format("unknown option: {}", arg));
  if (!options.file.empty())
    return refuse(RefusalCode::OptionUnknown, std::format("one file at a time: \"{}\" is one too many", arg));
  options.file = std::filesystem::path(arg);
  return {};
}

// A path option's value; an empty one (--data-dir=$UNSET in a script) would mean the current folder, or the
// user's.
std::expected<void, Refusal> path_value(std::string_view name, std::string_view text,
                                        std::optional<std::filesystem::path>& path) {
  if (text.empty()) return refuse(RefusalCode::FieldMissing, std::format("{}: empty path", name));
  path = std::filesystem::path(text);
  return {};
}

}  // namespace

// --- Reading "play" ---

bool scripted_run(const PlayOptions& options) {
  return !options.keys.empty() || options.snapshot || options.bench_out || options.hidden ||
         options.stop_after_us > 0;
}

PlayOptions with_full_path(PlayOptions options) {
  if (options.file.empty()) return options;
  std::error_code error;
  std::filesystem::path full = std::filesystem::absolute(options.file, error);
  if (!error) options.file = std::move(full);
  return options;
}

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
      if (auto taken = file_or_short(arg, only_files, options); !taken) return std::unexpected(taken.error());
      continue;
    }
    if (arg == "--") {
      only_files = true;
    } else if (arg == "--help" || arg == "--version") {
      (arg == "--help" ? options.help : options.version) = true;
    } else if (arg == "--debug" || set_flag(args, i, options)) {
      // --debug is read before the loop (asks_debug); set_flag sets a flag of kFlags or remembers a removed
      // option
    } else if (arg == "--no-upscale") {
      options.upscale = false;
      options.given.emplace_back(arg);
    } else if (arg == "--no-restore-lines") {  // trial B of "Restore lines" (kirari compare)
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
          applied = path_value(name, text, options.*(*member));
        } else if (name == "--motion") {
          applied = motion(text, options);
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
          // The bounds of play.toml (limits::), 0 for "the screen's".
          const auto setting = number<int>(text);
          const core::Range<int> range = limits::kTrueHdrPeak;
          if (!setting || !(range.contains(*setting) || *setting == 0)) {
            return refuse(RefusalCode::FieldOutOfRange,
                          std::format("{}: \"{}\" outside {} to {}", name, text, range.lo, range.hi));
          }
          options.true_hdr_peak = *setting;
        } else if (is_tuning(name)) {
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
          if (name == "--pause-at") options.pause_at_us = *us;
        }
        break;
      }
      if (!applied) return std::unexpected(std::move(applied.error()));
      if (!known) return refuse(RefusalCode::OptionUnknown, std::format("unknown option: {}", arg));
    }
  }
  return validate_play_options(std::move(options));
}

namespace {

// A path without its folders, which can carry the user's name: the home folder itself is "~".
std::string bare_name(std::string_view path) {
  while (path.size() > 1 && (path.back() == '/' || path.back() == '\\')) path.remove_suffix(1);
  const std::string clean = reduce_log_paths(redact_log_text(path));
  const std::size_t cut = clean.find_last_of("/\\");
  return cut == std::string::npos ? clean : clean.substr(cut + 1);
}

// The value of --keys: its "export=FILE.mkv" without the folders.
std::string bare_keys(std::string_view text) {
  std::string out;
  while (!text.empty()) {
    const std::size_t comma = text.find(',');
    const std::string_view item = text.substr(0, comma);
    text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
    if (!out.empty()) out += ',';
    const std::size_t value = item.find('=');
    if (value == std::string_view::npos)
      out += item;
    else
      out.append(item.substr(0, value + 1)).append(bare_name(item.substr(value + 1)));
  }
  return out;
}

}  // namespace

std::string launch_options_text(std::span<const std::string_view> args) {
  std::string out;
  for (std::size_t i = 0; i < args.size() && args[i] != "--"; ++i) {
    std::string_view name = args[i];
    if (!name.starts_with("--") || name.starts_with("--relaunched=") || !retired_option(name).empty())
      continue;
    std::optional<std::string_view> value;
    if (const std::size_t equal = name.find('='); equal != std::string_view::npos) {
      value = name.substr(equal + 1);
      name = name.substr(0, equal);
    } else if (std::ranges::contains(kValuedOptions, name) && i + 1 < args.size()) {
      value = args[++i];
    }
    if (!out.empty()) out += ' ';
    out += name;
    if (!value) continue;
    out += '=';
    if (path_option(name))
      out += bare_name(*value);
    else
      out += name == "--keys" ? bare_keys(*value) : std::string(*value);
  }
  return out;
}

std::string_view relaunched_name(RelaunchedFor reason) {
  switch (reason) {
    case RelaunchedFor::GpuLost:
      return "gpu-lost";
    case RelaunchedFor::EngineUpdated:
      return "engine-updated";
    case RelaunchedFor::Settings:
      return "settings";
    case RelaunchedFor::CudaCrash:
      return "cuda-crash";
    case RelaunchedFor::SurfaceLost:
      return "surface-lost";
    case RelaunchedFor::None:
      break;
  }
  return {};
}

// --- PlayOptions ---

bool PlayOptions::was_given(std::string_view name) const {
  return std::ranges::find(given, name) != given.end();
}

// --- Reading "bench" and "compare" ---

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
  return options;  // without a file: the player's test sequence (media/bench_clip.h)
}

namespace {

// The options of a variant, separated by spaces. Quotes, single or double, keep the spaces of a value
// (--model='/my models/x.onnx') when they open it: an apostrophe inside a path is a letter.
std::expected<std::vector<std::string>, Refusal> variant_words(std::string_view name, std::string_view text) {
  std::vector<std::string> out;
  std::string word;
  char quote = 0;
  for (const char c : text) {
    if (quote != 0 ? c == quote : (c == '"' || c == '\'') && (word.empty() || word.back() == '=')) {
      quote = quote != 0 ? '\0' : c;
    } else if (c == ' ' && quote == 0) {
      if (!word.empty()) out.push_back(std::exchange(word, {}));
    } else {
      word += c;
    }
  }
  if (quote != 0)
    return refuse(RefusalCode::OptionUnknown, std::format("{}: a {} is not closed: {}", name, quote, text));
  if (!word.empty()) out.push_back(std::move(word));
  return out;
}

}  // namespace

std::expected<CompareOptions, Refusal> parse_compare_options(std::span<const std::string_view> args) {
  CompareOptions options;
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
      if (name == "--a" || name == "--b") {
        auto words = variant_words(name, text);
        if (!words) return std::unexpected(std::move(words.error()));
        (name == "--a" ? options.a : options.b) = std::move(*words);
      }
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

// --- Default models and interpolation factor ---

std::vector<std::filesystem::path> default_model_candidates(const std::filesystem::path& home,
                                                            const std::filesystem::path& bundled) {
  // The bundled model, checked with the package, comes before any copy outside it, whose file of the
  // same name may be another version.
  std::vector<std::filesystem::path> candidates;
  if (!bundled.empty()) candidates.push_back(bundled / "onnx" / kDefaultModelFile);
  candidates.push_back(home / kDevModelsDir / "onnx" / kDefaultModelFile);
  return candidates;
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
  if (!bundled.empty()) dirs.push_back(bundled / "rife");  // the package first
  dirs.push_back(home / kDevModelsDir / "rife");
  std::vector<std::filesystem::path> candidates;
  for (const std::filesystem::path& dir : dirs) {
    for (const std::string_view file : files) candidates.push_back(dir / file);
  }
  return candidates;
}

namespace {

// The file given by the option (it must exist), otherwise the first candidate present. A bare name, without a
// folder ("rife_v4.25.onnx"), missing from the current folder, is looked up in the candidates' folders: the
// benchmark and the command line name a catalogue model without knowing where it is installed.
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
  auto found = find_file(options.model, "--model", "AnimeJaNai model", candidates);
  // The selection guard also holds without going through the parser (internal options, catalogue candidate).
  if (found && found->extension() == ".span8") return refuse(RefusalCode::OptionUnknown, kSpanPackageRefusal);
  return found;
}

std::expected<std::filesystem::path, Refusal> find_rife_model(
    const PlayOptions& options, std::span<const std::filesystem::path> candidates) {
  return find_file(options.rife_model, "--rife-model", "RIFE model", candidates);
}

}  // namespace kirari::app::play
