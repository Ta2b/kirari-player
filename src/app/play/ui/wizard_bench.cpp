// The assistant's bench (wizard_bench.h).
#include "app/play/ui/wizard_bench.h"

#include <format>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/thread.h"

namespace kirari::app::play {

struct WizardBench::BenchTarget {
  int height = 0;
  Tier tier = Tier::Normal;
  CalibrationWish wish;
};

namespace {

// The wanted stages the retained chain keeps.
int wished_kept(const ChainCandidate& chosen, const CalibrationWish& wish) {
  return (wish.span && chosen.span ? 1 : 0) + (wish.rife && chosen.rife ? 1 : 0);
}

}  // namespace

// The bench, on its thread. An exception becomes a ThreadFailed refusal, handed to the reporter
// (core/thread.h). A wanted stage removed while stability was running: a second pass without it, kept if it
// removes less (stability goes first, then smoothness, then sharpness).
void WizardBench::run_bench(Shared& shared, const BenchPlan& plan, const PlaySettings& base,
                            const BenchTarget& target, const std::stop_token& stop) {
  const auto progress = [&shared](float fraction) {
    const std::scoped_lock lock(shared.mutex);
    shared.fraction = fraction;
    shared.changed_us = host_now_us();
  };
  auto done = calibrate_machine(plan, base, target.height, target.tier, stop, progress, target.wish);
  const bool all_kept =
      done && wished_kept(done->chosen, target.wish) == wished_kept(ChainCandidate{}, target.wish);
  if (done && !all_kept && base.temporal_fix != TemporalFix::Off && !stop.stop_requested()) {
    log_channel("app")->info("wizard, bench: a stage removed, second pass without stability");
    PlaySettings steadier_off = base;
    steadier_off.temporal_fix = TemporalFix::Off;
    BenchPlan unsaved = plan;
    unsaved.data.clear();  // calibration.toml is only rewritten if this pass is retained
    auto again =
        calibrate_machine(unsaved, steadier_off, target.height, target.tier, stop, progress, target.wish);
    if (again && wished_kept(again->chosen, target.wish) > wished_kept(done->chosen, target.wish)) {
      if (auto saved =
              save_calibration(calibration_file(plan.data, again->display_height, again->display_hz), *again);
          !saved)
        log_channel("app")->warn("calibration.toml: {}", saved.error().detail);
      const std::scoped_lock lock(shared.mutex);
      shared.flicker_dropped = true;
      shared.result = std::move(again);
      return;
    }
  }
  const std::scoped_lock lock(shared.mutex);
  shared.result = std::move(done);
}

WizardBench::WizardBench(BenchPlan plan, int display_height, Tier tier)
    : plan_(std::move(plan)),
      display_height_(display_height),
      tier_(tier),
      shared_(std::make_shared<Shared>()) {
  plan_.shown = &shared_->progress;  // lives as long as shared_, which the thread keeps
}

WizardBench::~WizardBench() {
  cancel();
}

void WizardBench::start(const PlaySettings& base, const CalibrationWish& wish) {
  cancel();
  if (worker_ && worker_->joinable()) worker_->join();
  worker_.reset();
  wish_ = wish;
  shared_ = std::make_shared<Shared>();
  plan_.shown = &shared_->progress;
  shared_->changed_us = host_now_us();
  auto worker = start_thread("calibration", ThreadReport([shared = shared_](const Refusal& refusal) {
                               const std::scoped_lock lock(shared->mutex);
                               if (!shared->result) shared->result = std::unexpected(refusal);
                             }),
                             [shared = shared_, plan = plan_, base, height = display_height_, tier = tier_,
                              wish](const std::stop_token& stop, const ThreadReport&) {
                               run_bench(*shared, plan, base, BenchTarget{height, tier, wish}, stop);
                             });
  if (!worker) {
    log_channel("app")->warn("wizard, bench: {}", worker.error().detail);
    const std::scoped_lock lock(shared_->mutex);
    shared_->result = std::unexpected(std::move(worker.error()));
    return;
  }
  worker_ = std::move(*worker);
}

void WizardBench::cancel() {
  if (worker_) worker_->request_stop();
}

WizardBenchView WizardBench::view() const {
  const std::scoped_lock lock(shared_->mutex);
  if (!worker_ || shared_->result) return {.running = false, .fraction = shared_->result ? 1.0F : 0.0F};
  // The bar also moves during a long trial (a build), without reaching the next step.
  const double waited = static_cast<double>(host_now_us() - shared_->changed_us) / 1e6;
  return {.running = true,
          .fraction = creeping_fraction(shared_->fraction, waited),
          .note = shared_->progress.get().note};
}

bool WizardBench::flicker_dropped() const {
  const std::scoped_lock lock(shared_->mutex);
  return shared_->flicker_dropped;
}

bool WizardBench::finished() const {
  const std::scoped_lock lock(shared_->mutex);
  return shared_->result.has_value();
}

std::optional<std::expected<MachineCalibration, Refusal>> WizardBench::result() const {
  const std::scoped_lock lock(shared_->mutex);
  return shared_->result;
}

// --- Result ---

namespace {

// The best trial played of the retained chain: its achieved frame rate against the target.
const CandidateTrial* trial_of(const MachineCalibration& calibration, const ChainCandidate& chain) {
  for (const CandidateTrial& trial : calibration.tried)
    if (trial.chain == chain) return &trial;
  return nullptr;
}

std::string measured(const CandidateTrial* trial) {
  if (trial == nullptr || trial->target_fps <= 0.0) return {};
  return i18n::tr_format("{:.1f} frames per second for {:.0f}", trial->fps, trial->target_fps);
}

}  // namespace

std::vector<StageVerdict> stage_verdicts(const Wizard& wizard, const MachineCalibration& calibration,
                                         bool flicker_dropped) {
  std::vector<StageVerdict> out;
  const ChainCandidate& chosen = calibration.chosen;
  const CandidateTrial* trial = trial_of(calibration, chosen);
  const CalibrationWish wish = calibration_wish(wizard);
  if (wish.span) {
    out.push_back({.name = i18n::tr("Sharper picture"),
                   .kept = chosen.span,
                   .detail = chosen.span
                                 ? i18n::tr_format("{}p working size · {}", chosen.height, measured(trial))
                                 : i18n::tr("The card does not keep up with it at any size.")});
  }
  if (wish.rife) {
    out.push_back({.name = i18n::tr("Smoother motion"),
                   .kept = chosen.rife,
                   .detail = chosen.rife
                                 ? measured(trial)
                                 : i18n::tr("The card does not keep up with it on top of the rest.")});
  }
  if (!skipped(wizard, WizardStep::Picture) && wizard.steadier)
    out.push_back({.name = i18n::tr("Less flicker"),
                   .kept = !flicker_dropped,
                   .detail = flicker_dropped
                                 ? i18n::tr("Removed first, so that the card keeps up with the rest.")
                                 : i18n::tr("Played during every trial: the measures above include it.")});
  if (!skipped(wizard, WizardStep::Picture) && wizard.hdr_display && wizard.hdr)
    out.push_back({.name = i18n::tr("HDR colours"),
                   .kept = true,
                   .detail = i18n::tr("Played during every trial: the measures above include it.")});
  return out;
}

PlaySettings settings_after_bench(const Wizard& wizard, PlaySettings chosen,
                                  const std::optional<MachineCalibration>& calibration, Tier tier,
                                  bool flicker_dropped, bool matrices) {
  if (calibration && flicker_dropped) chosen.temporal_fix = TemporalFix::Off;
  if (calibration) {
    // Calibrated Auto: the player reads the measured bounds again (calibration.toml) and rebuilds the chain
    // for each video; the measured chain, models included, stays written for whoever switches back to Custom.
    PlaySettings out = candidate_settings(calibration->chosen, std::move(chosen), calibration->models);
    out.preset = Preset::Auto;
    return out;
  }
  const CalibrationWish wish = calibration_wish(wizard);
  if (wish.span && wish.rife) return chosen;  // the estimated Auto
  // Without a bench, Auto would play both stages: the tier's chain, without the unticked stage, in Custom.
  return candidate_settings(
      ChainCandidate{
          .span = wish.span, .rife = wish.rife, .height = wish.span ? calibration_start_height(tier) : 0},
      std::move(chosen), calibration_models(tier, matrices));
}

}  // namespace kirari::app::play
