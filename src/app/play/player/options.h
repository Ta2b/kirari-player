// Options of "kirari play <file>": what the player reads on the command line, and nothing else (no
// environment variable).
//
//   kirari play <file> [options]: the full list is play_usage() (options_usage.cpp), kirari --help
//   kirari bench <file> [--seconds=S] [--report=FILE] [--windowed]
//   kirari --register | --unregister
//
// The default model is AnimeJaNai's SPAN V3.1 Sharp1 Performance, ×2. It is read in place, read-only, never
// copied into the repository.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "app/play/session/cadence_watch.h"
#include "app/play/session/present_level.h"
#include "chain/plan/factor.h"
#include "chain/plan/model_choice.h"
#include "chain/plan/work_size.h"
#include "core/profile.h"
#include "core/types.h"

namespace kirari::app::play {

// --- Models, factors and bounds ---

inline constexpr std::string_view kDefaultModelFile = kDefaultSpanModel;
// Default RIFE: RIFE 4.22 lite, read in place like SPAN.
inline constexpr std::string_view kDefaultRifeFile = kRife422LiteFile;
inline constexpr int kMaxSnapshotFrames = 240;

namespace limits {
inline constexpr core::Range<int> kWindowSide{64, 16384};
inline constexpr core::Range<std::int64_t> kSeconds{0, std::int64_t{24} * 3600};
}  // namespace limits

// --- Options of "kirari play" ---

// --register, --unregister: the player registers with the system ("Open with", default player:
// default_player.h) or removes its registration, then quits, without a file.
enum class Registration : std::uint8_t { None, Register, Unregister };

inline constexpr double kDefaultKdeSdrNits = 200.0;  // KDE's default SDR brightness

// --motion: RIFE, DistilDRBA or GMFSS union alone (settings.h: MotionEngine, which this file does not see).
enum class MotionChoice : std::uint8_t { Rife, DistilDrba, Gmfss };

enum class RelaunchedFor : std::uint8_t { None, GpuLost, EngineUpdated, Settings, CudaCrash, SurfaceLost };
// The text of --relaunched=; empty for None.
std::string_view relaunched_name(RelaunchedFor reason);

struct PlayOptions {
  std::filesystem::path file;                  // empty: the home screen chooses the video
  std::optional<std::filesystem::path> model;  // --model: absent, the default one
  bool upscale = true;                         // --no-upscale: source image as is
  int window_width = 1280;                     // --window=LxH
  int window_height = 720;
  bool window_asked = false;  // --window given: this size, the default one follows the interface's scale
  bool fullscreen = false;    // --fullscreen: full screen from the opening
  bool hidden = false;        // --hidden: hidden window (silent benchmark runs)
  // --display-hz: the refresh rate a hidden run simulates (the calibrated screen's, which need not be the one
  // the hidden window lands on); 0: the window's screen.
  double display_hz = 0.0;
  double display_peak = 0.0;  // --display-peak: the same for its HDR peak, in nits; 0: the window's screen
  bool log_debug = false;     // --log-debug: kirari.log keeps the debug lines too
  std::int64_t start_us = 0;  // --start=S: starting position
  std::int64_t stop_after_us = 0;                 // --seconds=S: quits after S s of playback; 0 never
  std::int64_t fullscreen_after_us = 0;           // --fullscreen-after=S: switches after S s; 0 never
  std::optional<std::filesystem::path> stats;     // --stats: one line per presented frame
  std::optional<std::filesystem::path> snapshot;  // --snapshot: the window as PPM, once
  // --snapshot-at=S: after S s of playback (or of building).
  std::int64_t snapshot_at_us = 3'000'000;
  // --pause-at=S (trial): playback pauses on the first source frame (not an interpolated instant) at pts S or
  // after: the same frame from one playback to the next, to compare two snapshots.
  std::optional<std::int64_t> pause_at_us;
  int snapshot_frames = 1;  // --snapshot-frames=N: N presentations in a row, numbered
  // --keys=S:key,…: keys pressed automatically at these instants (runs without a keyboard), for instance
  // "3:Right,5:Space,6:Space,8:F". SDL key names; "export" or "export=FILE.mkv" starts the export of the
  // current chain (scripted_input.h).
  std::vector<std::pair<std::int64_t, std::string>> keys;
  // --work-height=N: a source taller than N is reduced to N rows before the chain (1080p to 720p, then ×2 to
  // 1440p by SPAN, or shown so without upscaling); 0: never.
  int work_height = 720;
  // --rife=N: interpolation ×N (2 to 10, or a half: 1.5, 2.5…) before SPAN; 0 or 1: none.
  int rife_factor = kDefaultRifeFactor;
  int rife_factor_den = 1;                          // 2 for a half factor: ×rife_factor / 2
  std::optional<std::filesystem::path> rife_model;  // --rife-model: absent, the default one
  // --gmfss-dir: the folder of GMFSS union's two graphs, looked up before RIFE's (gmfss_model.h).
  std::optional<std::filesystem::path> gmfss_dir;
  // --motion=rife|drba|gmfss: the interpolation engine for this playback, like the menu; absent, that of
  // play.toml or of the preset.
  std::optional<MotionChoice> motion;
  int true_hdr_peak = 0;  // --truehdr-peak=350..4000 nits (limits::kTrueHdrPeak); 0: the peak the
                          // content reaches on the screen
  bool help = false;      // --help
  bool version = false;   // --version: the player's version, then nothing else
  bool debug = false;     // --debug: the trial options are accepted
  std::vector<std::string> retired_flags;  // removed options read without effect, reported to the log
  // --rife-image (fallback, trial_options.h): RIFE outputs the image at each instant (the former path,
  // without the motion variant), to compare.
  bool rife_image = false;
  // --software-gpu: accepts a software Vulkan device (lavapipe), for runs without a GPU.
  bool software_gpu = false;
  // --sdr: SDR output even on an HDR screen (the swapchain does not request HDR10), for trials.
  bool sdr = false;
  // --ring-rgb10a2: ring in RGB10A2 UNORM under CUDA (half the memory), silent fallback to RGBA16 if the
  // device does not take it. Off by default (RGBA16): banding has not been measured, and the HDR grade
  // stretches 10-bit steps.
  bool ring_rgb10a2 = false;
  // --hdr-metadata[=NITS]: the HDR10 output carries its metadata (its true maximum), and the grade does the
  // compression KWin would do without it; NITS, KDE's SDR brightness (kDefaultKdeSdrNits without a value).
  std::optional<double> kde_sdr_nits;
  // --hdr-metadata without a value: the SDR brightness read from KDE (the screen contract), kde_sdr_nits as a
  // fallback. The default under Linux: the output announces its metadata and the grade compresses towards the
  // screen's peak, at KDE's SDR white when KDE gives it, otherwise (GNOME, Hyprland…) at the neutral white of
  // 203 nits. The default under Windows too: Windows displays PQ as is, without compression, and the LUT
  // stack would clip there at the panel's peak; the grade does the same compression as KWin at its neutral
  // white (203 nits). --no-hdr-metadata: output without metadata, the compression left to KWin (Windows:
  // none).
#if defined(__linux__) || defined(_WIN32)
  bool kde_sdr_auto = true;
#else
  bool kde_sdr_auto = false;
#endif
  // --shot-plan, trial: the shot-by-shot Auto (shot_plan.h). DistilDRBA loaded with RIFE, one or the other
  // depending on the rhythm of each shot read by the pre-analysis; TemporalFix skipped on shots without
  // grain.
  bool shot_plan = false;
  // --anime-shots (on by default): in SDR output, the "anime HDR" method decides per shot: surface exposure
  // and highlight headroom fixed by the pre-analysis, gliding outside cuts (anime_shots.h); --no-anime-shots
  // keeps the fixed lift. No effect in HDR output (render::steady_hdr).
  bool anime_shots = true;  // default (judged on the frame)
  // Shot pre-analysis decoded by NVDEC at 256 × 144, software fallback, by default; --no-probe-nvdec:
  // software decoding.
  bool probe_nvdec = true;
  // --profile-dispatches: GPU time and number of dispatches per shader of the Vulkan networks, in the log
  // when a network unloads (BackendInit::profile_dispatches).
  bool profile_dispatches = false;
  bool vk_no_matrix = false;        // --vk-no-matrix: Vulkan without cooperative matrices (kTrialVkNoMatrix).
  bool vk_coopmat_m8 = false;       // --vk-coopmat-m8: Intel Xe2's 8 × 16 × 16 tiles (kTrialVkCoopmatM8).
  bool vk_weights_columns = false;  // --vk-weights-columns: matrix weights in columns, RDNA 3 and 4.
  bool vk_autotune = false;         // --vk-autotune: Vulkan measures each layer (kTrialVkAutotune).
  // --gmfss-lanes: GMFSS alone on four compute queues (gpu/lanes.h) instead of one, the former default.
  bool gmfss_lanes = false;
  // In playback, an instant identical to the displayed frame is neither computed nor written: the default
  // (docs/interpolation.md); --no-skip-held, as a fallback, writes it.
  bool skip_held = true;
  // --no-kernel-check: the native CUDA kernels serve without a verdict against the Vulkan reference, like the
  // box in Video > General > Advanced.
  bool kernel_check = true;
  // --span-tiles-check (measurement, with --debug): one tiled frame in 24 is also computed whole, and the gap
  // between the two goes to the end log (gate for moving tiles, docs/engines.md). Costs a host wait.
  bool span_tiles_check = false;
  bool no_emitters = false;    // --no-emitters: turns off the emitters' highlights (A/B comparison)
  bool emitters_mask = false;  // --emitters-mask: heat map of the emitters' mask
  // --smooth-drawings: a drawing held for two to six sources melts into a single motion towards the next one
  // (UpscaleSetup::smooth_drawings); for this playback, the menu's option (PlaySettings::smooth_drawings,
  // settings_for). Motion RIFE only, off by default.
  bool smooth_drawings = false;
  // --export-vulkan-frames (trial, kTrialOptions): libplacebo renders the export straight into the Vulkan
  // Video encoder's images on the screen's device, instead of host buffers the encoder uploads again.
  bool export_vulkan_frames = false;
  // --present=auto|timing|timing-absolute|wait|wayland|open: the presentation feedback (present_level.h).
  // wait (the default): wp_presentation when the compositor offers it (it timestamps the display, hence the
  // vblank grid), otherwise present_wait2, otherwise open; auto and timing return no feedback on NVIDIA 615 /
  // KDE Wayland (measured: 0 returned) and then fall back by themselves (present_level.h: feedback_silent);
  // --no-present or --present=open: presentation without feedback.
  PresentWanted present = PresentWanted::Wait;
  // --anime-contrast=N, --anime-saturation=N (0 to 200 %, 100: the method as is): the punch of the anime HDR
  // grade, to tune by eye (render::GradeSettings::anime_contrast…). --bake-looks=FILE.cube: play.toml's LUT
  // stack, intensities included, composed into a single LUT (render::compose_luts, 65 points: an
  // approximation of the stack, which the player walks LUT by LUT) and written there; the player stops.
  std::optional<std::filesystem::path> bake_looks;
  int anime_contrast = 100;
  int anime_saturation = 100;
  // --no-vrr: treats the screen as fixed-rate even if VRR is armed (trial of Fast mode on vsyncs).
  bool no_vrr = false;
  // The high frame rate (cadence_watch.h): --swap-mode=fifo|mailbox|immediate|relaxed, the swapchain's
  // present mode (fifo by default); --vrr-margin=N, the margin below a VRR screen's maximum, in % (1 by
  // default, from 0 to 10).
  SwapMode swap_mode = SwapMode::Fifo;
  double vrr_margin_pct = 1.0;
  // --no-resume: neither resuming at the remembered position, nor remembering the position (resume.h).
  bool resume = true;
  // --first-run: the welcome screen (engines, startup profile) even if it has already been seen.
  bool first_run = false;
  // --mute: volume at 0 for this playback (the benchmark runs), without touching play.toml.
  bool mute = false;
  // --data-dir=FOLDER: play.toml, user.toml, bench.toml, resume.tsv, relaunch.txt and kirari.log live there
  // instead of the data folder; the built engines and the models stay shared. The benchmark runs use it so as
  // to change nothing for the user.
  std::optional<std::filesystem::path> data_dir;
  // --bench-level: plays the chain of level 0 (Economy) to 4 (Ultra), or "auto" (-1): the machine's estimated
  // level. With --bench-out, the playback's measurements are written there at the end (auto_bench.h:
  // BenchReading).
  std::optional<int> bench_level;
  std::optional<std::filesystem::path> bench_out;
  Registration registration = Registration::None;
  // --relaunched=, a reason of relaunched_name: set by the player that relaunches itself (main.cpp), never by
  // the user. Only a relaunched process reads relaunch.txt (a double-click on another video does not open
  // the old one), and the guard against a loop of GPU losses does not depend on the disk.
  RelaunchedFor relaunched = RelaunchedFor::None;
  // Options given on the command line ("--rife", "--truehdr-peak"…): they replace play.toml's settings for
  // this playback.
  std::vector<std::string> given;
  // Those the player has changed the setting of since (without_options): no longer in given. A restart
  // replays the command line, and leaves them out again (RelaunchTarget::left).
  std::vector<std::string> left;
  bool was_given(std::string_view name) const;
};

// A SPAN package (".span8") is internal to the player, drawn from the ONNX (span_variants.h): never a
// --model.
inline constexpr const char* kSpanPackageRefusal = "--model takes an ONNX file, not a SPAN package (.span8)";

// --- Reading the arguments and help ---

// Arguments that follow "play". An unknown option (OptionUnknown), or an unreadable or out-of-range value
// (FieldOutOfRange), are refused; without a file, the home screen.
std::expected<PlayOptions, Refusal> parse_play_options(std::span<const std::string_view> args);

// The removed option an argument names, alone or with its value ("--name=value"): it is still read, without
// effect. Empty: none.
std::string_view retired_option(std::string_view arg);

// The options of a launch as the log and the report give them: "--debug --sdr --stats=stats.csv". Neither the
// files to play nor any folder; the removed options and --relaunched, which the log says by themselves, are
// left out. Empty: an ordinary launch.
std::string launch_options_text(std::span<const std::string_view> args);

// debug: with the trial options (--debug --help).
std::string play_usage(bool debug = false);
// What --help or --version write before the player stops; nothing without either.
std::optional<std::string> help_or_version(const PlayOptions& options);

// A run driven by a script (--keys, --snapshot, a benchmark, a hidden window, --seconds): nobody is there to
// answer a box, the wizard or the home screen, and it ends by itself. A settings folder of its own (data_dir)
// is another question: a person may be in front of it.
bool scripted_run(const PlayOptions& options);
// The options with their video, which a terminal gives relative to its folder ("ep.mkv"), as a full path: the
// names built next to it (the export's) are full paths too. Left as given when the current folder cannot be
// read.
PlayOptions with_full_path(PlayOptions options);

// --- kirari bench and kirari compare ---

// "kirari bench <file>": evaluates the machine (auto_bench_run.h) by playing this file at each level.
struct BenchOptions {
  std::filesystem::path file;
  int seconds = 12;
  std::optional<std::filesystem::path>
      report;              // --report: the readable report, in addition to standard output
  bool fullscreen = true;  // --windowed removes it
  bool silent = true;      // --visible shows the runs' window
  bool help = false;
};
// Arguments that follow "bench". An unknown option or a duration outside 5 to 120 s: refusal.
std::expected<BenchOptions, Refusal> parse_bench_options(std::span<const std::string_view> args);
std::string bench_usage();

// "kirari compare <file> --a="OPTIONS" --b="OPTIONS"": two variants of the chain side by side
// (auto_bench_run.h: Variant). The options are those of "kirari play", separated by spaces.
struct CompareOptions {
  std::filesystem::path file;
  int seconds = 12;
  std::vector<std::string> a;
  std::vector<std::string> b;
  std::filesystem::path a_settings;  // --a-settings=A's starting play.toml (DRBA poses, engine…)
  std::filesystem::path b_settings;
  std::optional<std::filesystem::path> report;
  bool fullscreen = true;
  bool help = false;
};
std::expected<CompareOptions, Refusal> parse_compare_options(std::span<const std::string_view> args);
std::string compare_usage();

// --- Default models ---

// The folder that tools/release/fetch-models.sh fills on a development machine (onnx/, rife/), under home: a
// player run from the build tree has no models/ next to it.
inline constexpr std::string_view kDevModelsDir = "kirari/models";
// Where to look for the default model, in order: the models bundled with the player (bundled/onnx, when
// bundled is not empty), then kDevModelsDir/onnx (development machines). home comes from SDL
// (SDL_GetUserFolder).
std::vector<std::filesystem::path> default_model_candidates(const std::filesystem::path& home,
                                                            const std::filesystem::path& bundled = {});
// RIFE: kDefaultRifeFile in each folder, bundled/rife first; with files, each of them, folder by folder.
std::vector<std::filesystem::path> default_rife_candidates(const std::filesystem::path& home,
                                                           const std::filesystem::path& bundled = {});
std::vector<std::filesystem::path> default_rife_candidates(const std::filesystem::path& home,
                                                           std::span<const std::string_view> files,
                                                           const std::filesystem::path& bundled = {});

// The model to load: --model if it is given (it must exist), otherwise the first candidate present.
// ModelUnreadable refusal with the paths tried.
std::expected<std::filesystem::path, Refusal> find_model(const PlayOptions& options,
                                                         std::span<const std::filesystem::path> candidates);
// The RIFE model: --rife-model if it is given (it must exist), otherwise the first candidate.
std::expected<std::filesystem::path, Refusal> find_rife_model(
    const PlayOptions& options, std::span<const std::filesystem::path> candidates);

}  // namespace kirari::app::play
