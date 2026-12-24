// The calibration on its thread, and its result lines (calibration_run.h).
#include "app/play/ui/calibration_run.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/player/pumped_task.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/thread.h"
#include "core/wall_clock.h"

namespace kirari::app::play {

float calibration_fraction(double elapsed_s) {
  constexpr double kAtUsual = 0.85;
  constexpr double kCeiling = 0.97;
  const double t = std::max(0.0, elapsed_s);
  if (t <= kUsualCalibrationSeconds) return static_cast<float>(kAtUsual * t / kUsualCalibrationSeconds);
  // A card hard to measure or a first build of the engines: the bar keeps moving, more and more slowly.
  const double beyond = (t - kUsualCalibrationSeconds) / kUsualCalibrationSeconds;
  return static_cast<float>(kAtUsual + ((kCeiling - kAtUsual) * (1.0 - std::exp(-beyond))));
}

CalibrationRun::CalibrationRun(BenchPlan plan, int display_height, Tier tier)
    : plan_(std::move(plan)),
      display_height_(display_height),
      tier_(tier),
      shared_(std::make_shared<Shared>()) {
  plan_.shown = &shared_->progress;  // lives as long as shared_, which the thread keeps
}

CalibrationRun::~CalibrationRun() {
  let_go();
}

void CalibrationRun::let_go() {
  if (!worker_) return;
  worker_->request_stop();
  // Not joined here, on the interface thread, in the middle of a frame: the stop kills the trial player and
  // waits for its death, which can take seconds. The thread owns copies only (shared_, the plan, the base);
  // the exit joins it (settle_abandoned_threads).
  abandon_thread(std::move(*worker_), [shared = shared_] {
    const std::scoped_lock lock(shared->mutex);
    return shared->result.has_value();
  });
  worker_.reset();
}

void CalibrationRun::start(const PlaySettings& base, const CalibrationWish& wish) {
  let_go();
  wish_ = wish;
  steady_ = base.temporal_fix != TemporalFix::Off;
  grade_ = base.grade;
  base_ = base;
  shared_ = std::make_shared<Shared>();
  plan_.shown = &shared_->progress;
  shared_->started_us = host_now_us();
  awake_.emplace();
  auto worker =
      start_thread("calibration", ThreadReport([shared = shared_](const Refusal& refusal) {
                     const std::scoped_lock lock(shared->mutex);
                     if (shared->result) return;
                     shared->result = std::unexpected(refusal);
                     shared->finished_us = host_now_us();
                   }),
                   [shared = shared_, plan = plan_, base, height = display_height_, tier = tier_, wish](
                       const std::stop_token& stop, const ThreadReport&) {
                     const SearchWatch watch{.starts =
                                                 [shared](const ChainCandidate& chain) {
                                                   const std::scoped_lock lock(shared->mutex);
                                                   shared->trying = chain;
                                                 },
                                             .recorded =
                                                 [shared](const CandidateTrial& trial) {
                                                   const std::scoped_lock lock(shared->mutex);
                                                   // A chain played again on a second visit replaces its
                                                   // line.
                                                   const auto same = std::ranges::find(
                                                       shared->trials, trial.chain, &CandidateTrial::chain);
                                                   if (same != shared->trials.end())
                                                     *same = trial;
                                                   else
                                                     shared->trials.push_back(trial);
                                                 }};
                     auto done = calibrate_machine(plan, base, height, tier, stop, watch, wish);
                     const std::scoped_lock lock(shared->mutex);
                     shared->trying.reset();
                     shared->result = std::move(done);
                     shared->finished_us = host_now_us();
                   });
  if (!worker) {
    log_channel("app")->warn("calibration: {}", worker.error().detail);
    const std::scoped_lock lock(shared_->mutex);
    shared_->result = std::unexpected(std::move(worker.error()));
    shared_->finished_us = shared_->started_us;
    return;
  }
  worker_ = std::move(*worker);
}

void CalibrationRun::cancel() {
  if (worker_) worker_->request_stop();
}

StopEnd stop_end(const std::optional<std::expected<MachineCalibration, Refusal>>& result) {
  if (!result) return StopEnd::Waiting;
  return result->has_value() ? StopEnd::KeepProfile : StopEnd::Unchanged;
}

CalibrationProgress CalibrationRun::progress() const {
  const std::scoped_lock lock(shared_->mutex);
  settle_awake();
  const std::int64_t end = shared_->result ? shared_->finished_us : host_now_us();
  const double elapsed = static_cast<double>(end - shared_->started_us) / 1e6;
  const bool running = worker_.has_value() && !shared_->result;
  return {.running = running,
          .fraction = shared_->result ? 1.0F : calibration_fraction(elapsed),
          .elapsed_s = static_cast<int>(elapsed),
          .trying = shared_->trying,
          .trials = shared_->trials,
          .note = running ? shared_->progress.get().note : std::string()};
}

MachineCalibration CalibrationRun::attempt(const GpuFacts& gpu) const {
  const std::scoped_lock lock(shared_->mutex);
  // The engine the runs open on stands for the one that played: a failed run may not have said it.
  const bool cuda = plan_.requested_engine == "cuda";
  return MachineCalibration{.tried = shared_->trials,
                            .gpu = gpu.name,
                            .date = core::local_today(),
                            .display_height = display_height_,
                            .version = cuda ? kCudaCalibrationVersion : kCalibrationVersion,
                            .engine = plan_.requested_engine,
                            .requested_engine = plan_.requested_engine,
                            .driver = gpu.driver,
                            .display_hz = plan_.display_hz};
}

bool CalibrationRun::measured_as(const PlaySettings& base) const {
  return base_.grade == base.grade && base_.natural_lines == base.natural_lines &&
         base_.temporal_fix == base.temporal_fix && base_.temporal_fix_full == base.temporal_fix_full;
}

void CalibrationRun::settle_awake() const {
  if (awake_ && shared_->result) awake_.reset();
}

bool CalibrationRun::finished() const {
  const std::scoped_lock lock(shared_->mutex);
  settle_awake();
  return shared_->result.has_value();
}

std::optional<std::expected<MachineCalibration, Refusal>> CalibrationRun::result() const {
  const std::scoped_lock lock(shared_->mutex);
  settle_awake();
  return shared_->result;
}

// --- Result ---

namespace {

// The trial played of the retained chain: its achieved frame rate against the target.
const CandidateTrial* trial_of(const MachineCalibration& calibration, const ChainCandidate& chain) {
  for (const CandidateTrial& trial : calibration.tried)
    if (trial.chain == chain) return &trial;
  return nullptr;
}

std::string measured(const CandidateTrial* trial) {
  if (trial == nullptr || trial->target_fps <= 0.0) return {};
  return i18n::tr_format("{:.1f} frames per second for {:.0f}", trial->fps, trial->target_fps);
}

// Why a stage was removed: the card, unless none of its trials ran in full, which says nothing of the card.
std::string dropped_reason(const MachineCalibration& calibration, bool ChainCandidate::* stage,
                           const char* card) {
  std::string parts;
  for (const CandidateTrial& trial : calibration.tried) {
    if (!(trial.chain.*stage) || trial.holds) continue;
    const std::string part = unplayed_words(trial);
    if (part.empty()) return card;
    if (!parts.contains(part)) parts += (parts.empty() ? "" : ", ") + part;
  }
  if (parts.empty()) return card;
  return i18n::tr_format("Its trials could not run in full on this PC ({}).", parts);
}

}  // namespace

std::vector<StageVerdict> stage_verdicts(const MachineCalibration& calibration, const CalibrationWish& wish,
                                         bool steady, bool hdr) {
  std::vector<StageVerdict> out;
  const ChainCandidate& chosen = calibration.chosen;
  const CandidateTrial* trial = trial_of(calibration, chosen);
  if (wish.span) {
    out.push_back({.name = i18n::tr("Sharper picture"),
                   .kept = chosen.span,
                   .detail = chosen.span
                                 ? i18n::tr_format("{}p working size · {}", chosen.height, measured(trial))
                                 : dropped_reason(calibration, &ChainCandidate::span,
                                                  i18n::tr("The card does not keep up with it alongside "
                                                           "the rest."))});
  }
  if (wish.rife) {
    const std::string dropped =
        calibration.motion_unseen
            ? i18n::tr_format("This display, at {:.0f} Hz, shows no frame in between: nothing to measure.",
                              calibration.display_hz)
            : dropped_reason(calibration, &ChainCandidate::rife,
                             i18n::tr("The card does not keep up with it on top of the rest."));
    out.push_back({.name = i18n::tr("Smoother motion"),
                   .kept = chosen.rife,
                   .detail = chosen.rife ? measured(trial) : dropped});
  }
  if (steady) {
    const bool always = !std::ranges::contains(calibration.tried, kUnplayedSteady, &CandidateTrial::unplayed);
    out.push_back(
        {.name = i18n::tr("Steadier picture"),
         .kept = true,
         .detail =
             always ? i18n::tr("Played during every trial: the measures above include it.")
                    : i18n::tr("Could not run in every trial: the measures above do not all include it.")});
  }
  if (hdr)
    out.push_back({.name = i18n::tr("HDR colours"),
                   .kept = true,
                   .detail = i18n::tr("Played during every trial: the measures above include it.")});
  return out;
}

PlaySettings settings_after_calibration(PlaySettings chosen,
                                        const std::optional<MachineCalibration>& calibration) {
  if (!calibration) return chosen;
  PlaySettings out = candidate_settings(calibration->chosen, std::move(chosen), calibration->models);
  out.preset = Preset::Auto;
  return out;
}

PlaySettings calibrated_profile(PlaySettings current, const MachineCalibration& calibration) {
  if (!calibration.tried.empty()) {
    const CalibrationWish wish = tried_stages(calibration);
    current.auto_sharper = wish.span;
    current.auto_smoother = wish.rife;
  }
  if (calibration.steady) {
    if (!*calibration.steady)
      current.temporal_fix = TemporalFix::Off;
    else if (current.temporal_fix == TemporalFix::Off)
      current.temporal_fix = TemporalFix::Normal;
    current.temporal_fix_full = calibration.steady_full;
  }
  current.kernel_check = calibration.kernel_check;
  // CUDA does not read it, and changing it restarts the player.
  if (calibration.engine != "cuda") current.fast_precision = calibration.fast_precision;
  return settings_after_calibration(std::move(current), calibration);
}

}  // namespace kirari::app::play
