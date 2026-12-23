// "kirari bench" and the calibration (machine_calibration.h: calibrate_machine): launching the runs of
// auto_bench.h. Each run is a
// short child process, "kirari play" with the sound off, a throwaway settings folder (--data-dir: neither the
// user's play.toml, user.toml nor log are touched) and the forced level (--bench-level); it writes its
// measurements into a file (--bench-out) that the parent reads back. A child that crashes or exceeds its
// delay is a level that does not hold: the parent never falls with it, and says why in one sentence
// (bench_steps.h: explain_trial) while logging the child's exit code and last lines.
#pragma once

#include <chrono>
#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/bench/auto_bench.h"
#include "app/play/bench/bench_steps.h"
#include "core/settings.h"

namespace kirari::app::play {

inline constexpr int kBenchSeconds = 10;  // duration of a run (10 to 15 s)
// The benchmark sequence is in 1080p: the exploration does not raise the work height above it.
inline constexpr int kExplorationSourceHeight = 1080;

// The key of play_variant's refusal when the run exceeded its delay (an engine build, often).
inline constexpr std::string_view kTrialTimedOutKey = "bench.timed-out";
// The key of play_variant's refusal when the run's player stopped without a reading (a crash, no device):
// its reason is in the log, not in the user's words.
inline constexpr std::string_view kTrialSilentKey = "bench.no-reading";
// The key of the calibration's refusal when only interpolation was to be measured, on a display that shows no
// frame in between.
inline constexpr std::string_view kMotionUnseenKey = "bench.motion-unseen";

struct BenchPlan {
  std::filesystem::path executable;  // kirari itself
  std::filesystem::path video;       // the short sequence played at each level
  std::filesystem::path work_dir;    // where to put the runs' throwaway folders
  std::filesystem::path data;  // the user's data: their settings.toml (chosen engines) goes to the runs,
                               // without which each run would reopen the wizard; empty: "already seen" only
  // The folder of the player's log: the minidumps of a run that crashed go to its crashes/. Empty: they go
  // with the run's folder.
  std::filesystem::path diagnostics;
  // The calibration profile written into data at the end of the measure (calibrate_machine); false: the
  // caller writes it, as the assistant does once its result is kept ("Cancel" changes nothing).
  bool write_profile = true;
  int seconds = kBenchSeconds;
  bool fullscreen = true;  // the real screen, like playback
  // A run without a window (--hidden, off-screen rendering): on every desktop, neither presentation nor the
  // compositor count in the measurement.
  bool silent = true;
  // A run's delay is added to its duration. The first run loads the machine's engines and, the first time,
  // prepares them: the Vulkan autotuner and pipeline caches, the CUDA module's native kernels (no engine
  // build since TensorRT left). These delays were sized for TensorRT builds (a SPAN alone took 2.5 minutes
  // on an RTX 4070 Ti); the first run's real duration on a fresh install is not measured: the log's "trial:"
  // lines of a first calibration, under Vulkan and under CUDA, on a laptop, give it, and first_allowance
  // follows. Until then the first run keeps its long delay; the following runs, once a level has held, a
  // short one: a level whose engines are long to prepare is reported as "untested", it does not freeze the
  // evaluation.
  std::chrono::seconds first_allowance{20 * 60};
  std::chrono::seconds build_allowance{4 * 60};
  // An explored height needs one more engine (one per shape): the exploration gets the delay of a build,
  // otherwise it is killed before the end and never keeps anything.
  std::chrono::seconds explore_allowance{4 * 60};
  BenchProgress* shown = nullptr;  // the progress shown to the user (steps, bar)
  // The user's screen, which the silent runs render off screen (--hidden): its size in pixels (0: 1920 ×
  // 1080), whether it receives HDR (otherwise --sdr) and its peak in nits (0: unknown, the main screen's).
  int display_width = 0;
  int display_height = 0;
  bool display_hdr = true;
  double display_peak = 0.0;
  double display_hz = 0.0;  // its refresh rate, kept with the calibration; 0: unknown
  // Matrix units on the card (gpu_facts.h: matrix_units): without them, the calibration upscales with ArtCNN
  // C4F16, like Auto (calibration_models).
  bool matrices = true;
  // The engine the runs are asked to play, from settings.toml ("cuda", "vulkan": MachineCalibration::
  // requested_engine); empty: unknown, the engine that played stands for it.
  std::string requested_engine;
  // The engines the runs play, written as their settings.toml in place of the user's: the assistant's
  // choice before it is saved. Nothing: the user's settings.toml (data).
  std::optional<core::Settings> engines;
};

// The child's command line for a level (level absent: "auto", the machine's estimated level). extra: more
// options (the exploration: --work-height, --rife-model).
std::vector<std::string> bench_child_args(const BenchPlan& plan, const std::optional<Tier>& level,
                                          const std::filesystem::path& data_dir,
                                          const std::filesystem::path& out_file,
                                          const std::vector<std::string>& extra = {});

// The A/B comparator ("kirari compare"): two variants of the chain, played on the same video in the same
// conditions, and their measurements side by side. A variant is a set of "kirari play" options (--rife=3,
// --work-height=540…) and, for what no option sets (the DRBA poses, the interpolation engine), a starting
// play.toml copied into its throwaway folder.
struct Variant {
  std::string name;
  std::vector<std::string> args;
  std::filesystem::path settings;  // empty: the player's default settings
};

std::vector<std::string> variant_child_args(const BenchPlan& plan, const Variant& variant,
                                            const std::filesystem::path& data_dir,
                                            const std::filesystem::path& out_file);

// What a run that failed (no reading) leaves before its throwaway folder goes: its minidumps (child_data /
// "crashes") move to crashes, the player's own folder of them, as "trial-<index>-<name>" (empty: they go with
// the run's folder), and the last kKeptTrialLogLines lines of its kirari.log are returned, for the parent's
// log. Empty: no log.
inline constexpr std::size_t kKeptTrialLogLines = 60;
std::string keep_trial_traces(const std::filesystem::path& child_data, const std::filesystem::path& crashes,
                              int index);

// A run of a variant (index: its throwaway folder), its reading; allowance is added to the duration.
// Refusals: Cancelled on a stop request, DecodeFailed if the run returned nothing (the detail says why).
std::expected<BenchReading, Refusal> play_variant(const BenchPlan& plan, const Variant& variant, int index,
                                                  const std::stop_token& stop,
                                                  std::chrono::seconds allowance);

struct CompareOutcome {
  Variant a;
  Variant b;
  BenchReading reading_a;
  BenchReading reading_b;
};

// The worse of a variant's two passes: the one the verdict refuses, otherwise the one that loses more frames,
// whole; the delays and times the report shows are the longer of the two.
BenchReading worse_pass(const BenchReading& x, const BenchReading& y);

// Plays A then B (then A and B a second time in reverse order: a PC that heats up favours nobody); the
// measurement kept for each is the worse of its two passes (worse_pass). Refusals like run_bench.
std::expected<CompareOutcome, Refusal> run_compare(
    const BenchPlan& plan, const Variant& a, const Variant& b, const std::stop_token& stop,
    const std::function<void(const std::string&)>& progress = {});

// The side-by-side report: frames lost, p95 delay, time per frame, composition, which holds, and the lighter
// one.
std::string format_compare_report(const CompareOutcome& outcome);

struct BenchOutcome {
  std::vector<std::string> notes;  // a run that returned nothing or was not done: why, in one sentence
  std::vector<BenchRun> runs;      // in the order played
  Tier estimated = Tier::Normal;
  BenchResult result;  // the card, the driver, the kept level; the date is set by the caller
};

// The measurement of a level, judged as the calibration judges its runs (trial_holds, machine_calibration.h):
// the losses per target frame, and RIFE's share when the level plays it (Auto may cut it without losing a
// frame). short_of_target set when this verdict says no.
BenchRun judged_run(const BenchReading& reading);

// Plays the runs: the estimate first, then next_level until the end, then the exploration. progress receives
// each step's sentence ("Step 2 of 4: …"); plan.shown receives the structured progress. Refusals: Cancelled
// on a stop request, DecodeFailed if the first run returns nothing (the detail says why, with the child's
// last error line).
std::expected<BenchOutcome, Refusal> run_bench(const BenchPlan& plan, const std::stop_token& stop,
                                               const std::function<void(const std::string&)>& progress = {});

// The end-to-end evaluation's result: the runs, the kept level (dated, already written to bench.toml) and the
// technical report, for the log and "kirari bench": the interface does not show it.
struct Evaluation {
  BenchOutcome outcome;
  BenchResult result;
  std::string report;
};

// The end-to-end evaluation: run_bench, then the level kept in data_dir/bench.toml (dated today). The report
// has one more line if bench.toml could not be written.
std::expected<Evaluation, Refusal> evaluate_machine(
    const BenchPlan& plan, const std::filesystem::path& data_dir, const std::stop_token& stop,
    const std::function<void(const std::string&)>& progress = {});

// The technical report: one line per run (level, frames lost, delay, holds or not), the kept level.
std::string format_bench_report(const BenchOutcome& outcome);

}  // namespace kirari::app::play
