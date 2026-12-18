// The assistant's bench (wizard.h, "Measuring your card" screen): the machine calibration
// (machine_calibration.h) bounded by the tastes, on its thread, while the assistant is drawn. The result
// says, stage by stage, what is kept or removed, and becomes Auto's chain.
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
#include "app/play/settings/settings.h"
#include "app/play/ui/wizard.h"
#include "chain/plan/gpu_tier.h"

namespace kirari::app::play {

// What the screen shows of the bench in progress.
struct WizardBenchView {
  bool running = false;
  float fraction = 0.0F;
  std::string note;  // an engine build in progress, otherwise empty
};

// The bench started from the assistant. When destroyed, it stops the trials in progress.
class WizardBench {
 public:
  // plan: the sequence, the trial folder and the screen; base: the settings chosen so far (stability and the
  // grade play during the trials); tier: the estimated tier, where the trials start.
  WizardBench(BenchPlan plan, int display_height, Tier tier);
  ~WizardBench();
  WizardBench(const WizardBench&) = delete;
  WizardBench& operator=(const WizardBench&) = delete;

  void start(const PlaySettings& base, const CalibrationWish& wish);
  void cancel();  // "Cancel and keep the estimate"
  WizardBenchView view() const;
  bool finished() const;
  // The result once finished: the calibration, or why it failed or was cancelled.
  std::optional<std::expected<MachineCalibration, Refusal>> result() const;
  CalibrationWish wish() const { return wish_; }
  // Stability removed to keep another stage (second pass): it is written as off.
  bool flicker_dropped() const;

 private:
  struct BenchTarget;
  struct Shared {
    mutable std::mutex mutex;
    float fraction = 0.0F;
    std::int64_t changed_us = 0;
    BenchProgress progress;
    std::optional<std::expected<MachineCalibration, Refusal>> result;
    bool flicker_dropped = false;
  };
  static void run_bench(Shared& shared, const BenchPlan& plan, const PlaySettings& base,
                        const BenchTarget& target, const std::stop_token& stop);
  BenchPlan plan_;
  int display_height_ = 0;
  Tier tier_ = Tier::Normal;
  CalibrationWish wish_;
  std::shared_ptr<Shared> shared_;
  std::optional<std::jthread> worker_;
};

// A result line: a wanted stage, kept or removed, with what the bench measured of it.
struct StageVerdict {
  std::string name;  // "Sharper picture"
  bool kept = false;
  std::string detail;  // "23.9 frames per second for 24"; removed: why
};
// The result lines for the wizard's tastes, from the calibration. flicker_dropped: stability removed at the
// second pass (WizardBench::flicker_dropped).
std::vector<StageVerdict> stage_verdicts(const Wizard& wizard, const MachineCalibration& calibration,
                                         bool flicker_dropped = false);

// The settings after the bench: the calibrated chain (Auto follows it, calibration.toml written by the
// bench), or without a bench the estimated Auto; a stage unticked without a bench switches to Custom, the
// estimated tier's chain without it (its models: calibration_models, matrices says whether the card has
// matrix units).
PlaySettings settings_after_bench(const Wizard& wizard, PlaySettings chosen,
                                  const std::optional<MachineCalibration>& calibration, Tier tier,
                                  bool flicker_dropped = false, bool matrices = true);

}  // namespace kirari::app::play
