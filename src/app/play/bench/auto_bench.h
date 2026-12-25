// "kirari bench" (docs/ARCHITECTURE.md), the command-line level bench, and the readings every bench child
// returns. The player plays a few seconds of video with a level's chain (auto_config.h) and records what
// presentation made of it; the search goes up one level as long as the machine holds, comes back down
// otherwise, and keeps the highest level that holds. The result replaces the card's estimated tier
// (gpu_tier.h) and is kept in bench.toml. It is not the machine's calibration (machine_calibration.h,
// calibration.toml, "Calibrate now"), which measures chains rather than levels. Nothing plays here: these are
// the measurements, the decision rule and the file. Launching the runs is in auto_bench_run.h.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chain/plan/gpu_tier.h"
#include "core/types.h"
#include "gpu/gpu_profile.h"

namespace kirari::app::play {

// What a run measured (the FrameStats figures, frame_stats.h, over the whole run).
struct BenchRun {
  Tier level = Tier::Normal;
  std::int64_t presents = 0;    // screen presentations during the run
  std::int64_t dropped = 0;     // frames that arrived too late, never shown; each is also a missed one
  std::int64_t missing = 0;     // missed frames (GPU late), apart from intended ones
  std::int64_t lag_p95_us = 0;  // presentation delay, 95th percentile
  std::int64_t period_us = 0;   // screen period; 0: unknown (60 Hz)
  // The calibration's verdict (trial_holds, machine_calibration.h) said no: losses per target frame above the
  // threshold, or RIFE cut by Auto. Set by whoever launches the run, not read from the file.
  bool short_of_target = false;
};

inline constexpr double kMaxLossRate = 0.02;       // frames lost or missed, per presentation
inline constexpr int kMaxLagPeriods = 2;           // tolerated p95 delay, in screen periods
inline constexpr std::int64_t kMinPresents = 120;  // under this number, the run says nothing
// A run's statistics start this long after its first presentation (SessionConfig::measure_after_us): a
// child's cold start (engines loaded, kernel verdict, first inferences) is not the chain's steady state. One
// second of the 10 measured; its length is not measured: `kirari play bench-clip-v4.mkv --hidden
// --seconds=10 --stats=s.tsv` on the RTX 4070 Ti, missing/dropped over time, tells where the start ends.
inline constexpr std::int64_t kBenchWarmupUs = 1'000'000;

// The frames a run lost, skipped or never made (lost_frames, frame_stats.h).
std::int64_t lost_frames(const BenchRun& run);
// Their share of the presentations; 1 for a run that presented nothing.
double loss_rate(const BenchRun& run);
// Does the machine hold this level? A run that is too short, or below its target frame rate, does not hold.
bool holds(const BenchRun& run);

// The next level to try: the estimate first; after a run that holds, the level above; after one that does
// not, the one below; finished (nullopt) when the highest level that holds is known.
std::optional<Tier> next_level(const std::vector<BenchRun>& runs, Tier estimated);

// The highest level that holds; Economy if none holds.
Tier best_level(const std::vector<BenchRun>& runs);

// The stages a run really played, which can be lighter than the chain asked for: a bench run refuses a whole
// stage rather than dropping it (player_run.cpp: retreat), but TemporalFix refused at preparation plays
// without it, and a missing model plays the default one.
struct PlayedStages {
  bool span = false;  // SPAN (or Anime4K) upscaled
  bool rife = false;  // an interpolation engine ran
  // TemporalFix was asked and refused (stage_notes); unavailable at this size or not installed is not a
  // refusal: playback goes without it the same way.
  bool temporal_fix_refused = false;
  std::string span_model;  // file names; empty: unknown
  std::string rife_model;
  friend bool operator==(const PlayedStages&, const PlayedStages&) = default;
};

// What a run (a "kirari play --bench-out") returns to whoever launches it: the card and the driver that
// played, and the measurements. The measurement's level is the one the run really played (the estimated
// level, for a run asked as "auto").
struct BenchReading {
  std::string gpu;
  std::string driver;
  BenchRun run;
  std::int64_t interval_median_us = 0;  // time per frame (gap between two new frames), median
  std::int64_t interval_p95_us = 0;
  std::int64_t interval_p99_us = 0;   // the slowest 1 % of frames: the "1 % low"
  std::int64_t interval_mean_us = 0;  // mean: the average frames per second
  std::int64_t render_median_us = 0;  // composition and submission, median
  int work_height = 0;                // the work height of the played chain; 0: unknown
  std::string rife_model;  // the RIFE model played ("rife_v4.25.onnx"); empty: unknown or another engine
  // The SPAN variant played: "FP16 native", "FP32 native" (span_variants.h, variant_text), "FP16"; empty:
  // without SPAN or an older player.
  std::string span_variant;
  // The engine that played ("cuda", "vulkan"); empty: an older player.
  std::string engine;
  // The new frames shown, and the instants left without a frame on purpose (cuts, held drawings:
  // FrameStats::uninterpolated); 0 new frames: an older player. The verdict of a run with RIFE uses it
  // (machine_calibration.h: credited_fps).
  std::int64_t new_frames = 0;
  std::int64_t uninterpolated = 0;
  // The run's GPU profile: one [[gpu_stage]] table per step; empty: backend without a profile.
  std::vector<gpu::GpuStageSummary> gpu_stages;
  // What the run really played; nothing: an older player, which does not say.
  std::optional<PlayedStages> played;
};

std::string format_reading(const BenchReading& reading);
std::expected<BenchReading, Refusal> parse_reading(std::string_view toml);
std::expected<BenchReading, Refusal> load_reading(const std::filesystem::path& file);
std::expected<void, Refusal> save_reading(const std::filesystem::path& file, const BenchReading& reading);

// The kept result: for this card and this driver, this level, on this date.
struct BenchResult {
  std::string gpu;
  std::string driver;  // empty: unknown; noted in the copied results, not compared (measured_here)
  Tier level = Tier::Normal;
  std::string date;  // YYYY-MM-DD, given by the caller
  // What the exploration found better than the level's chain, on this machine (auto_config.h); 0 or empty:
  // the level's chain as is.
  int work_height = 0;
  std::string rife_model;
  // The engine that played the runs ("cuda", "vulkan"): a level measured under another engine does not hold
  // here (same rule as calibration_use). Empty: unknown.
  std::string engine;
};

// The exploration runs after the level: the next work height step above the one that just held (nullopt: the
// highest is reached or the source is not higher), and the RIFE model above the light one. Pure: the launch
// is in auto_bench_run.h.
std::optional<int> next_work_height(int held, int source_height);
std::optional<std::string> next_rife_model(const std::string& held);

// The version of bench.toml: to be raised when the levels' chains change (models, heights), so that a
// measurement made with other chains no longer decides. 2: the current chains of the levels; 3: the
// calibration's verdict and the recorded engine. 4: Vulkan twice as fast, its version-3 measurement
// underestimates the card; the NVIDIA engine's stays valid (kCudaBenchVersion). 5: levels' chains in FP16
// SPAN, without promoting the model meant for FP8. 6: whole Vulkan RIFE computed in float, without split or
// motion warp; the throughput changes. 7: fused Vulkan RIFE in motion mode, the warp outside the network; the
// throughput changes. 8: Vulkan carries the native recipes (RIFE, SPAN, DistilDRBA), the throughput changes;
// without matrix units, the level plays ArtCNN C4F16 instead of SPAN, like Auto (a version 7 measured SPAN
// there). CUDA 6: native kernels only, without TensorRT. 9 and CUDA 7: a skipped frame counts once instead of
// twice, and SPAN takes half the time under CUDA; an older file judged its levels too harshly. 10: under
// Vulkan, SPAN, RIFE and ArtCNN keep their weights in registers and take less time; an older file
// underestimates the card.
inline constexpr std::int64_t kBenchVersion = 10;
inline constexpr std::int64_t kCudaBenchVersion = 7;
std::string format_bench(const BenchResult& result);
std::expected<BenchResult, Refusal> parse_bench(std::string_view toml);
std::expected<BenchResult, Refusal> load_bench(
    const std::filesystem::path& file);  // absent or unreadable: FileUnreadable refusal
std::expected<void, Refusal> save_bench(const std::filesystem::path& file, const BenchResult& result);

// The branch of a driverVersion written in decimal: its major, encoded at bit 22 by NVIDIA (580 for 580.82)
// as by Mesa (25 for 25.2.4); nothing if it does not parse. The copied results name it.
std::optional<std::uint32_t> driver_major(std::string_view driver);
// Is the measurement from this card and this engine? A new driver, even a new branch, rarely slows a card:
// like calibration.toml, a driver update leaves it followed. Unlike calibration_use, which compares the
// engine asked for, it compares the engine that played the runs with on_cuda (CUDA plays the upscaling here,
// CalibrationHost::on_cuda): bench.toml does not record the engine asked for.
bool measured_here(const BenchResult& measured, const GpuFacts& gpu, bool on_cuda);
// The tier to apply: the measurement if it is from this card and this engine, otherwise the estimate for this
// engine (estimate_for_engine).
Tier effective_tier(const GpuFacts& gpu, const std::optional<BenchResult>& measured, bool on_cuda);

}  // namespace kirari::app::play
