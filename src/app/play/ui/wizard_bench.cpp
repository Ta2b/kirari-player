// Le banc de l'assistant (wizard_bench.h).
#include "app/play/ui/wizard_bench.h"

#include <format>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/thread.h"

namespace kirari::app::play {

WizardBench::WizardBench(BenchPlan plan, int display_height, Tier tier)
    : plan_(std::move(plan)),
      display_height_(display_height),
      tier_(tier),
      shared_(std::make_shared<Shared>()) {
  plan_.shown = &shared_->progress;  // vit autant que shared_, que le thread garde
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
                               // Une exception du banc devient un refus ThreadFailed, remis au rapporteur
                               // (core/thread.h).
                               auto done = calibrate_machine(
                                   plan, base, height, tier, stop,
                                   [shared](float fraction) {
                                     const std::scoped_lock lock(shared->mutex);
                                     shared->fraction = fraction;
                                     shared->changed_us = host_now_us();
                                   },
                                   wish);
                               const std::scoped_lock lock(shared->mutex);
                               shared->result = std::move(done);
                             });
  if (!worker) {
    log_channel("app")->warn("assistant, banc : {}", worker.error().detail);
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
  // La barre avance aussi pendant un essai long (une construction), sans atteindre l'étape suivante.
  const double waited = static_cast<double>(host_now_us() - shared_->changed_us) / 1e6;
  return {.running = true,
          .fraction = creeping_fraction(shared_->fraction, waited),
          .note = shared_->progress.get().note};
}

bool WizardBench::finished() const {
  const std::scoped_lock lock(shared_->mutex);
  return shared_->result.has_value();
}

std::optional<std::expected<MachineCalibration, Refusal>> WizardBench::result() const {
  const std::scoped_lock lock(shared_->mutex);
  return shared_->result;
}

// --- Résultat ---

namespace {

// Le meilleur essai joué de la chaîne retenue : sa cadence obtenue contre celle visée.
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

std::vector<StageVerdict> stage_verdicts(const Wizard& wizard, const MachineCalibration& calibration) {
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
                   .kept = true,
                   .detail = i18n::tr("Played during every trial: the measures above include it.")});
  if (!skipped(wizard, WizardStep::Picture) && wizard.hdr_display && wizard.hdr)
    out.push_back({.name = i18n::tr("HDR colours"),
                   .kept = true,
                   .detail = i18n::tr("Played during every trial: the measures above include it.")});
  return out;
}

PlaySettings settings_after_bench(const Wizard& wizard, PlaySettings chosen,
                                  const std::optional<MachineCalibration>& calibration, Tier tier) {
  if (calibration) {
    // Auto calibré : le lecteur relit les bornes mesurées (calibration.toml) et refait la chaîne pour chaque
    // vidéo ; la chaîne mesurée, ses modèles compris, reste écrite pour qui repasse en Personnalisé.
    PlaySettings out = candidate_settings(calibration->chosen, std::move(chosen), calibration->models);
    out.preset = Preset::Auto;
    return out;
  }
  const CalibrationWish wish = calibration_wish(wizard);
  if (wish.span && wish.rife) return chosen;  // l'Auto estimé
  // Sans banc, l'Auto jouerait les deux étages : la chaîne du niveau, sans l'étage décoché, en Personnalisé.
  return candidate_settings(
      ChainCandidate{
          .span = wish.span, .rife = wish.rife, .height = wish.span ? calibration_start_height(tier) : 0},
      std::move(chosen), calibration_models(tier));
}

}  // namespace kirari::app::play
