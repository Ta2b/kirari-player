// The machine's calibration (the calibration screen, ui/calibration_screen.h; Video > General > Calibration):
// instead of presets, the player tries chains on the same excerpt, very hard for interpolation
// (media/bench_clip.h), and keeps the best one the machine holds: this display's calibration profile, which
// Auto plays. Nothing is measured without the user's "Calibrate now" (bench/calibration_offer.h).
//
// The tried work heights go up to the sequence's (1080p), on any screen: a 1080p source the card holds is not
// reduced to half the screen. The search tries first the chain the user wants, as few runs as it takes:
// 1. SPAN + RIFE in Instant auto mode, from the estimated level's step: going up to the first step that does
//    not hold, or going down to the first that holds; a card the table estimates right is done in one or two
//    runs;
// 2. if it holds at the highest step with lighter models than the Quality ones, this step replayed with the
//    Quality ones: a card the table underestimates moves up a model. SPAN or RIFE wanted alone (next_wished)
//    does the same;
// 3. if SPAN + RIFE holds nowhere, RIFE alone (SPAN off), then SPAN alone from the estimated step if RIFE
//    alone does not hold either.
// The search always goes to its end: a card the table estimates right is done in one to two minutes
// (kUsualCalibrationSeconds), a card hard to measure in up to about six.
// The models are those of the card's estimated level (auto_config.h: SPAN Balanced Sharp b8f64 and RIFE 4.25
// at Quality and Ultra, SPAN Performance Sharp and RIFE 4.22 lite below), at the Balanced level (FP16) like
// the Auto that will play (candidate_settings, version 6 below). DistilDRBA is not tried. Here the search,
// pure, and the results file; the runs ("kirari play" children, auto_bench_run.h) in the .cpp.
#pragma once

#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/bench/auto_bench_run.h"
#include "app/play/settings/settings.h"
#include "chain/plan/auto_config.h"
#include "media/bench_clip.h"

namespace kirari::app::play {

// --- Versions and thresholds ---

// The version of calibration.toml. 2: heights up to 1080p on any screen, level models in FP16. An older file
// (runs bounded to half the screen, FP8 SPAN, RIFE 4.22 lite) is read for the table but Auto does not follow
// it: it bounds the chain lower than the card holds. 3: the measurement's engine and driver are recorded, and
// a run with RIFE only holds if RIFE really doubles the frame rate: a version 2 may have kept a chain where
// Fast had cut RIFE. 4: a chain only holds with at most kMaxLossPerImage losses per target frame; a version 3
// may have kept a chain that loses one frame per second. 5: Vulkan is twice as fast (SPAN kernels, autotuner,
// fused networks, docs/engines.md); a version-4 Vulkan measurement bounds the card too low. The NVIDIA engine
// did not change: its version 4 is still followed (kCudaCalibrationVersion). 6: FP16 SPAN for all presets;
// the times of the quantized variants do not bound Auto. 7: whole Vulkan RIFE computed in float, without
// split or motion warp. 8: fused Vulkan RIFE in motion mode (warp outside the network, grade once per
// source); the throughput changes. 9: Vulkan carries the native recipes (RIFE, SPAN, DistilDRBA), the
// throughput changes; without matrix units, the runs upscale with ArtCNN C4F16, which Auto plays (a version 8
// measured SPAN there). CUDA 7: the NVIDIA backend no longer goes through TensorRT; a version-6 measurement
// describes a chain that no longer exists. 10 and CUDA 8: the losses are counted per target frame over the
// run's real duration (the player presents on demand, not at each vsync), after a warm-up (kBenchWarmupUs),
// at the calibrated screen's refresh rate (--display-hz), and a trial that played on another engine than the
// first is judged instead of being set aside: an older file judged its chains too harshly. 11 and CUDA 9: the
// trials play without the FPS limit (trial_settings); an older file may have removed interpolation because a
// limit under twice the sequence's rate made every trial with RIFE miss its target. 12: under Vulkan, SPAN,
// RIFE and ArtCNN keep their weights in registers and take less time; an older file bounds the chain too low.
inline constexpr int kCalibrationVersion = 12;
inline constexpr int kCudaCalibrationVersion = 9;
// A run with RIFE holds if the new frames obtained, credited with the instants left without a frame on
// purpose (the sequence's cuts and held drawings), make at least this share of the doubled frame rate. Below
// that, Fast mode lowered the factor for lack of time: no frame is lost, but RIFE does not run.
inline constexpr double kMinRifeShare = 0.95;
// The losses a recommended chain may have, per target frame (target_fps), not per presentation: at 24 fps on
// a 60 Hz screen, the 2 % per presentation of holds (auto_bench.h) make 5 % of the frames, one stutter per
// second. 0.5 %: at most one frame in 200, one per ten seconds of sequence at 24 fps.
inline constexpr double kMaxLossPerImage = 0.005;

// --- Candidate chains and verdict ---

// The models played by the runs; empty: the default ones (SPAN Performance Sharp, RIFE 4.22 lite).
struct CalibrationModels {
  std::string span;
  std::string rife;
  bool operator==(const CalibrationModels&) const = default;
};
// Those of the card's estimated level (level_span_model, level_rife_model). Without matrix units
// (gpu_facts.h: matrix_units), the upscaling is ArtCNN C4F16, the one Auto plays there (auto_config.cpp:
// set_span): a calibration that measured SPAN would bring SPAN back there, which Auto keeps away from these
// cards.
CalibrationModels calibration_models(Tier tier, bool matrices);
// The Quality ones, which family 2's runs play (ChainCandidate::finer); without matrix units, only RIFE moves
// up there.
CalibrationModels finer_models(bool matrices);

struct ChainCandidate {
  bool span = true;
  bool rife = true;
  int height = 0;      // SPAN's work height; without SPAN, 0 (the source as is)
  bool finer = false;  // played with finer_models instead of the level's models (family 2)
  bool operator==(const ChainCandidate&) const = default;
};

struct CandidateTrial {
  ChainCandidate chain;
  bool holds = false;
  double lost_percent = -1.0;  // frames lost or missed, in % of the presentations; < 0: nothing returned
  double fps = 0.0;            // new frames per second obtained, on average
  double low_fps = 0.0;        // the "1 % low": from the longest 1 % of intervals
  double target_fps = 0.0;     // the target ones: the sequence (24 fps), doubled by RIFE
  // Frames lost or missed per target frame, the verdict's scale (kMaxLossPerImage); < 0: unknown (an older
  // file), needs_second_run then takes lost_percent.
  double lost_per_image = -1.0;
  // The engine that played this trial ("cuda", "vulkan"); empty: an older file. The CUDA kernel verdict is
  // per size and model, so a search can play both: each trial counts on the engine that playback will use
  // for that chain.
  std::string engine;
  std::string unplayed;  // what the run left out of the chain (unplayed_part); empty: nothing
};

// The new frames per second of a playback, credited with its instants without a frame on purpose; 0: nothing
// measured. A reading from an older player (without the count) returns the raw frame rate.
double credited_fps(const BenchReading& reading);
// The frame rate a run aims for: the sequence's (24 fps), doubled by RIFE without exceeding the screen's
// (period_us, 0: unknown), which Fast mode does not exceed either; never below the sequence's.
double trial_target_fps(const ChainCandidate& chain, std::int64_t period_us);
// A run's verdict: losses and delay under their thresholds (holds, auto_bench.h), losses under
// kMaxLossPerImage of the target frames, and with RIFE the credited frame rate at kMinRifeShare of target_fps
// at least.
bool trial_holds(const ChainCandidate& chain, const BenchReading& reading, double target_fps);

// The tried heights, from the heaviest to the lightest: all of them up to the sequence's.
std::vector<int> calibration_heights();

// The next run after those already done; nothing when the search is finished. Each family starts from
// start_height (the step at most equal, the lowest if 0), goes up as long as it holds or down as long as it
// does not: a fast card does not build all the steps from the bottom. try_finer: the played models are
// lighter than finer_models, family 2 can move them up.
std::optional<ChainCandidate> next_candidate(const std::vector<CandidateTrial>& tried, int start_height = 0,
                                             bool try_finer = false);
// The stages the user wants (the wizard's tastes, wizard.h): the search only tries the chains that keep them.
// Without SPAN, only RIFE alone is tried; without RIFE, only SPAN alone.
struct CalibrationWish {
  bool span = true;
  bool rife = true;
  bool operator==(const CalibrationWish&) const = default;
};
// A wanted stage plays a heavier model in finer than in models: family 2 has something to try.
bool moves_up(const CalibrationModels& models, const CalibrationModels& finer, const CalibrationWish& wish);
// next_candidate restricted to the wanted stages.
std::optional<ChainCandidate> next_wished(const std::vector<CandidateTrial>& tried, int start_height,
                                          bool try_finer, const CalibrationWish& wish);
// best_candidate among the runs that keep the wanted stages.
ChainCandidate best_wished(const std::vector<CandidateTrial>& tried, const CalibrationWish& wish);
// The step where the calibration starts for this estimated level: the one the estimated Auto plays there.
int calibration_start_height(Tier tier, int display_height);
// The recommended chain, smoothness first: the highest step where SPAN and RIFE hold together, with the
// Quality models if they hold there too; otherwise RIFE alone if it holds; the highest SPAN alone last;
// neither SPAN nor RIFE if nothing holds. RIFE alone only gets the Quality model when SPAN was not wanted
// (next_wished): as the fallback of a search for both, it is not tried with it. The other trials stay in the
// table, for the user to choose.
ChainCandidate best_candidate(const std::vector<CandidateTrial>& tried);
// A chain's settings, on top of the user's (the chosen HDR, the languages… stay): Custom preset, and for the
// rest what the calibrated Auto will write (apply_preset): Hermite reduction, SPAN from models and RIFE at
// the Balanced level (FP16), RIFE in Instant auto mode, SPAN order on Auto, poses kept, "Restore lines" on
// (without it a SPAN run below 1080p would play the source without SPAN).
PlaySettings candidate_settings(const ChainCandidate& chain, PlaySettings base,
                                const CalibrationModels& models = {});
// The settings a trial plays: candidate_settings without the FPS limit. The trial measures the card, against
// a target that ignores the limit (trial_target_fps), and its profile then holds under any limit.
PlaySettings trial_settings(const ChainCandidate& chain, PlaySettings base, const CalibrationModels& models);
// "720p · SPAN · RIFE (auto Instant)"; for the table and the log.
std::string describe(const ChainCandidate& chain);

// --- Calibration result ---

struct MachineCalibration;
// What the calibration kept, told to the user at its end: the chain, the measured frame rate, what was
// lowered for speed, and the frame loss of the setting just above that did not hold. The gain is that of this
// bench only: nothing else is announced.
std::string calibration_notice(const MachineCalibration& calibration);

struct MachineCalibration {
  ChainCandidate chosen;
  std::vector<CandidateTrial> tried;  // in the order played
  std::string gpu;
  std::string date;  // YYYY-MM-DD
  int display_height = 0;
  int version = kCalibrationVersion;  // that of the file read back; below kCalibrationVersion: not followed
  // The models of the recommended chain: the level's, or finer_models when chosen.finer. Family 2's runs
  // (finer) played finer_models, the others the level's.
  CalibrationModels models;
  std::string engine;  // the engine that played the runs ("cuda", "vulkan"); empty: unknown
  // The engine the runs opened on (plays_on_cuda), which the kernel verdict may have left; empty (an older
  // file): engine.
  std::string requested_engine;
  std::string driver;       // the card's driver during the measurement; empty: unknown
  bool on_battery = false;  // measured on battery: kept in the table, not followed by Auto
  bool unsaved = false;     // its file could not be written (never in the file): Auto does not see it
  double display_hz = 0.0;  // the screen's refresh rate during the measurement; 0: unknown
  // TemporalFix played during the retained runs, and at full working size (about four times the cost of
  // half size): its cost is in the bounds. Unknown in older files.
  std::optional<bool> steady;
  bool steady_full = false;
  // "Check the kernels" during the runs (PlaySettings::kernel_check): under Vulkan, off can take slower
  // kernels (SPAN: 19.4 ms against 15.5, docs/engines.md), so the bounds only hold with the same choice. An
  // older file: checked, the default.
  bool kernel_check = true;
  // The precision of the Vulkan engines during the runs (PlaySettings::fast_precision): full precision
  // doubles SPAN's cost (docs/engines.md). An older file: FP16 where invisible, the default.
  bool fast_precision = true;
  // Smoother motion was wanted, but this display shows no frame in between (display_shows_motion): RIFE was
  // not tried, and the card is not what removed it.
  bool motion_unseen = false;
};

// A run is replayed once: when it does not hold, or when it barely holds (more than half the allowed losses
// per target frame, or a frame rate under 97 % of the target).
bool needs_second_run(const CandidateTrial& trial);
// A run far short of its target: a credited frame rate under kClearMissShare of target_fps. A second pass
// would not turn it around, so the search does not spend one on it. A cold start that loses a few frames
// keeps its replay: it costs losses, hardly any throughput (one lost second in ten is 10 % of the rate).
inline constexpr double kClearMissShare = 0.75;
bool clearly_short(const BenchReading& reading, double target_fps);
// The search plays each chain at most twice (a replay), at most 11 chains: 22 runs, rebuilds after a timeout
// not counted. kMaxCalibrationRuns only guards against a search that would loop; it never cuts one short
// (machine_calibration_test.cpp).
inline constexpr int kMaxCalibrationRuns = 24;
// The usual duration of a calibration, which the screen shows: two to three runs of kBenchSeconds and their
// opening, the writing of the clip and the first build of the engines the first time. The search is never
// cut for time: its worst cases measured, 22 runs, take about six minutes.
inline constexpr double kUsualCalibrationSeconds = 120.0;

// The stages a calibration measured (the tastes it was bounded by): each search tries SPAN when it is wanted
// and RIFE when it is wanted (next_wished), so a stage absent from every trial was not wanted, except RIFE on
// a display that shows none of its frames (motion_unseen). Without trials, every stage.
CalibrationWish tried_stages(const MachineCalibration& calibration);
// The stability measured differs from the one wanted (on or off, then its size); an older file: never.
bool stability_differs(const MachineCalibration& calibration, bool steady, bool full);
// "Check the kernels" measured differs from the one wanted, under Vulkan (on_cuda false), where it changes
// the cost of every frame; under CUDA it only runs the verdict once at opening.
bool kernel_check_differs(const MachineCalibration& calibration, bool kernel_check, bool on_cuda);
// The same for the precision of the Vulkan engines, which CUDA does not read.
bool precision_differs(const MachineCalibration& calibration, bool fast_precision, bool on_cuda);

// --- Files ---

// The results file, next to play.toml, which calibrate_machine writes when plan.data is given (and
// plan.write_profile; otherwise its caller does): one per screen height and refresh rate
// (calibration-1440p-144hz.toml), so that a 1440p screen, a 4K TV and two 1080p screens at 60 and 144 Hz
// each keep their own. display_hz ≤ 0: calibration-1440p.toml, the file of older
// versions; display_height ≤ 0: calibration.toml, the old single file.
std::filesystem::path calibration_file(const std::filesystem::path& data_dir, int display_height = 0,
                                       double display_hz = 0.0);
// This screen's calibration: its file, otherwise that of its height alone, otherwise the old calibration.toml
// (read as is; calibration_use says whether it is from another display).
std::expected<MachineCalibration, Refusal> load_calibration_at(const std::filesystem::path& data_dir,
                                                               int display_height, double display_hz = 0.0);
// A display as its calibration file names it ("1080p-144hz"; "1080p" without a known refresh rate).
std::string display_key(int display_height, double display_hz);
// Every calibration of the data folder, the newest first; those that do not read are left out.
std::vector<MachineCalibration> load_calibrations(const std::filesystem::path& data_dir);
// The runs' throwaway folder (BenchPlan::work_dir): specific to this launch, under the user's data folder (a
// fixed name in /tmp would belong to the first account that calibrates, and an unfindable temporary folder
// would give a path relative to the current folder). Empty data_dir: empty path, and calibrate_machine
// refuses.
std::filesystem::path calibration_work_dir(const std::filesystem::path& data_dir);
// The evaluation clip, in the data folder (media/bench_clip.h).
using media::kBenchClipName;
std::string format_calibration(const MachineCalibration& calibration);
std::expected<MachineCalibration, Refusal> parse_calibration(std::string_view text);
std::expected<MachineCalibration, Refusal> load_calibration(const std::filesystem::path& file);
// What Auto does with this calibration on this machine: followed if it is from this version, measured on
// mains power, on this card, at this screen height, by the engine in service and, under Vulkan, with "Check
// the kernels" and the precision as they are now (host.kernel_check and host.fast_precision, when known).
CalibrationUse calibration_use(const MachineCalibration& calibration, const CalibrationHost& host);
// The chain of calibration.toml (data_dir folder) if Auto follows it (calibration_use): the calibrated Auto's
// bounds. std::nullopt otherwise.
std::optional<CalibratedChain> calibrated_chain(const std::filesystem::path& data_dir,
                                                const CalibrationHost& host);
// The same, from a calibration already read (the one the panel has just redone).
std::optional<CalibratedChain> followed_chain(const MachineCalibration& calibration,
                                              const CalibrationHost& host);
std::expected<void, Refusal> save_calibration(const std::filesystem::path& file,
                                              const MachineCalibration& calibration);

// --- Search and runs ---

// A run, as the search asks for it: the chain, its rank (its throwaway folder) and whether it is entitled to
// the long delay of a first engine build. calibrate_machine launches a "kirari play" child; the tests give a
// fake one.
using TrialPlayer =
    std::function<std::expected<BenchReading, Refusal>(const ChainCandidate& chain, int index, bool first)>;
// What the search returns: the kept runs, in the order played, and the card, the driver and the engine the
// readings reported.
struct CalibrationTrials {
  std::vector<CandidateTrial> tried;
  std::string gpu;
  std::string driver;
  std::string engine;
};
// play, with the power source read after each run, the last one included: a laptop unplugged along the way
// throttles its card. seen becomes true at the first reading on battery and stays so.
TrialPlayer watching_battery(TrialPlayer play, std::function<bool()> on_battery, bool& seen);
// What the screen follows of the search. Every member may stay empty.
struct SearchWatch {
  std::function<void(const ChainCandidate&)> starts;    // a run is about to play this chain
  std::function<void(const CandidateTrial&)> recorded;  // a trial is kept, after its replay if any
};
// Where a search starts: the card's estimated step (calibration_start_height), whether its models can move
// up (try_finer, next_candidate) and the stages to keep; and what each run is asked to play besides its
// chain: the stabilization, and the models (empty: not compared).
struct SearchStart {
  int height = 0;
  bool try_finer = false;
  CalibrationWish wish;
  bool steady = false;
  CalibrationModels models;  // the level's, for the chains that are not finer
  CalibrationModels finer;   // finer_models, for family 2's run
};
// What a run did not play as asked, as its reading says (BenchReading::played): "SPAN", "interpolation",
// "stabilization" left out, or the model played in place of the one asked. Empty: it played the chain,
// or an older player does not say. Such a run measured a lighter chain: it does not hold.
std::string unplayed_part(const ChainCandidate& chain, const BenchReading& reading, const SearchStart& asked);
// As calibration.toml keeps them, whatever the interface's language.
inline constexpr std::string_view kUnplayedSteady = "stabilization";
inline constexpr std::string_view kUnplayedMotion = "interpolation";
// The same part named on screen; empty: the trial played its whole chain.
std::string unplayed_words(const CandidateTrial& trial);
// The parts the profile's trials did not play, each named once; empty: they all played their whole chain.
std::string unplayed_parts(const MachineCalibration& calibration);
// The search: next_candidate until the end, each run replayed once when it does not hold or barely holds, or
// when it exceeded its delay. The long delay of a first build is given once per chain: a child that hung
// through it is not waited for as long again. Refusals: Cancelled on a stop request, the first run's if it
// returns nothing, and the refusal that stopped the search when two chains in a row read nothing and no
// trial read held: a profile built on runs that did not play would say that nothing holds.
std::expected<CalibrationTrials, Refusal> run_calibration_trials(const TrialPlayer& play,
                                                                 const std::stop_token& stop,
                                                                 const SearchWatch& watch,
                                                                 const SearchStart& from = {});

// The runs, one after the other: base carries the user's settings (stability and the grade play during the
// runs), tier the card's estimated level (its models: calibration_models, with plan.matrices). The bench
// sequence is written to plan.video if it is missing; the result to plan.data's calibration file for this
// display, unless plan.data is empty, the search was stopped or the card ran on battery (a profile Auto does
// not follow would replace this display's valid one). A file that cannot be written leaves the result, marked
// unsaved. Refusals: Cancelled on a stop request (the writing of the sequence included), DecodeFailed if the
// first run returns nothing. wish: the stages to keep (all by default); RIFE is not tried on a display that
// shows none of its frames (motion_unseen).
std::expected<MachineCalibration, Refusal> calibrate_machine(const BenchPlan& plan, const PlaySettings& base,
                                                             int display_height, Tier tier,
                                                             const std::stop_token& stop,
                                                             const SearchWatch& watch = {},
                                                             const CalibrationWish& wish = {});

// A wanted stage the card could not keep: the screen then offers to measure again without stability, whose
// cost may be what removed it.
bool stage_dropped(const MachineCalibration& calibration, const CalibrationWish& wish);

}  // namespace kirari::app::play
