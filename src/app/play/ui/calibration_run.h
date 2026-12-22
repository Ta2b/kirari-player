// The calibration on its thread (machine_calibration.h: calibrate_machine) while a screen is drawn: the
// calibration screen (calibration_screen.h) and the assistant's "Settings for this PC" screen. The screen
// reads its progress: the time spent, the chain being tried, the trials kept so far, an engine being
// prepared. At its end, the result lines say stage by stage what is kept or removed, and the calibrated
// settings follow.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "app/play/bench/auto_bench_run.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/player/sleep_watch.h"
#include "app/play/settings/settings.h"
#include "chain/plan/gpu_facts.h"
#include "chain/plan/gpu_tier.h"

namespace kirari::app::play {

// What the screen shows of the calibration in progress.
struct CalibrationProgress {
  bool running = false;
  float fraction = 0.0F;  // calibration_fraction, 1 at the end
  int elapsed_s = 0;
  std::optional<ChainCandidate> trying;  // the chain being played
  std::vector<CandidateTrial> trials;    // the trials kept so far, in the order played
  std::string note;                      // an engine being prepared (bench_steps.h), otherwise empty
};

// The bar while the calibration runs: the time spent against the usual duration (85 % at
// kUsualCalibrationSeconds), then slower towards 97 %, never full before the end.
float calibration_fraction(double elapsed_s);

// A calibration started from a screen. When destroyed, it stops the trials in progress.
class CalibrationRun {
 public:
  // plan: the sequence, the trial folder, the screen and where the result is written; tier: the estimated
  // tier, where the trials start.
  CalibrationRun(BenchPlan plan, int display_height, Tier tier);
  ~CalibrationRun();
  CalibrationRun(const CalibrationRun&) = delete;
  CalibrationRun& operator=(const CalibrationRun&) = delete;

  // base: the settings chosen (stability and the grade play during the trials); wish: the stages to keep.
  void start(const PlaySettings& base, const CalibrationWish& wish);
  void cancel();  // "Stop": nothing is written; the screen follows the end with finished() and stop_end
  CalibrationProgress progress() const;
  bool started() const { return worker_.has_value(); }
  bool finished() const;
  // The result once finished: the calibration, or why it failed or was stopped.
  std::optional<std::expected<MachineCalibration, Refusal>> result() const;
  // What a run that failed measured, for the report: its trials, this display and the card given.
  MachineCalibration attempt(const GpuFacts& gpu) const;
  CalibrationWish wish() const { return wish_; }
  bool steady() const { return steady_; }       // stability played during the trials
  bool grade_played() const { return grade_; }  // the HDR grade was on in the settings the trials played
  // The measure played what base asks now: the same grade, lines and stability (with its full size). Another
  // choice made since needs a new measure, otherwise the result would say it includes the grade.
  bool measured_as(const PlaySettings& base) const;

 private:
  struct Shared {
    mutable std::mutex mutex;
    std::int64_t started_us = 0;
    std::int64_t finished_us = 0;  // the time spent stops with the result
    std::optional<ChainCandidate> trying;
    std::vector<CandidateTrial> trials;
    BenchProgress progress;
    std::optional<std::expected<MachineCalibration, Refusal>> result;
  };
  BenchPlan plan_;
  int display_height_ = 0;
  Tier tier_ = Tier::Normal;
  CalibrationWish wish_;
  bool steady_ = false;
  bool grade_ = false;
  PlaySettings base_;  // the settings the trials played
  std::shared_ptr<Shared> shared_;
  // The PC neither sleeps nor turns its screen off while it measures (up to twenty minutes without a key
  // press), whoever started the run: the Calibrate now screen or the assistant. Released on the interface
  // thread, at the first look that sees the result (a const look: hence mutable), or with the run.
  mutable std::optional<AwakeWhile> awake_;
  // The result seen on the interface thread: the PC may sleep again.
  void settle_awake() const;
  // Stops the thread without waiting for it (a Stop, a new measure, the run destroyed).
  void let_go();
  std::optional<std::jthread> worker_;
};

// After "Stop": the run is asked to stop and the screen keeps drawing until its thread ends (joining it on
// the interface thread froze the window while the trial player died). A run that ended before the stop
// reached it keeps its profile; any other end leaves the settings as they were.
enum class StopEnd : unsigned char { Waiting, KeepProfile, Unchanged };
StopEnd stop_end(const std::optional<std::expected<MachineCalibration, Refusal>>& result);

// A result line: a wanted stage, kept or removed, with what the calibration measured of it.
struct StageVerdict {
  std::string name;  // "Sharper picture"
  bool kept = false;
  std::string detail;  // "23.9 frames per second for 24"; removed: why
};
// The result lines: the wanted stages, then stability and the HDR grade when they played during the trials.
std::vector<StageVerdict> stage_verdicts(const MachineCalibration& calibration, const CalibrationWish& wish,
                                         bool steady, bool hdr);

// The settings after a calibration: the calibrated Auto (the player reads the calibration file again at each
// opening and adapts it to the video), the measured chain written for whoever switches to Custom. Without a
// calibration, chosen as it is: Auto plays its estimate and keeps an unticked stage off.
PlaySettings settings_after_calibration(PlaySettings chosen,
                                        const std::optional<MachineCalibration>& calibration);
// "Back to the calibrated profile": Auto again, with the stages, the stability, the kernel check and, under
// Vulkan, the precision the profile was measured with.
PlaySettings calibrated_profile(PlaySettings current, const MachineCalibration& calibration);

}  // namespace kirari::app::play
