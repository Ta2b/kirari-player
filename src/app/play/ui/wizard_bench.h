// Le banc de l'assistant (wizard.h, écran « Kirari mesure votre carte ») : la calibration de la machine
// (machine_calibration.h) bornée par les goûts, sur son thread, pendant que l'assistant se dessine. Le
// résultat dit, étage par étage, ce qui est gardé ou retiré, et devient la chaîne de l'Auto.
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

// Ce que l'écran montre du banc en cours.
struct WizardBenchView {
  bool running = false;
  float fraction = 0.0F;
  std::string note;  // une construction de moteur en cours, sinon vide
};

// Le banc lancé depuis l'assistant. Détruit, il arrête les essais en cours.
class WizardBench {
 public:
  // plan : la séquence, le dossier des essais et l'écran ; base : les réglages choisis jusque-là (la
  // stabilité et le grade y jouent pendant les essais) ; tier : le niveau estimé, d'où partent les essais.
  WizardBench(BenchPlan plan, int display_height, Tier tier);
  ~WizardBench();
  WizardBench(const WizardBench&) = delete;
  WizardBench& operator=(const WizardBench&) = delete;

  void start(const PlaySettings& base, const CalibrationWish& wish);
  void cancel();  // « Annuler et garder l'estimation »
  WizardBenchView view() const;
  bool finished() const;
  // Le résultat une fois fini : la calibration, ou pourquoi elle a échoué ou a été annulée.
  std::optional<std::expected<MachineCalibration, Refusal>> result() const;
  CalibrationWish wish() const { return wish_; }
  // La stabilité retirée pour garder un autre étage (second passage) : elle s'écrit éteinte.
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

// Une ligne du résultat : un étage voulu, gardé ou retiré, avec ce que le banc en a mesuré.
struct StageVerdict {
  std::string name;  // « Image plus nette »
  bool kept = false;
  std::string detail;  // « 1080p · 23,9 i/s pour 24 » ; retiré : pourquoi
};
// Les lignes du résultat pour les goûts de wizard, d'après la calibration.
// flicker_dropped : la stabilité retirée au second passage (WizardBench::flicker_dropped).
std::vector<StageVerdict> stage_verdicts(const Wizard& wizard, const MachineCalibration& calibration,
                                         bool flicker_dropped = false);

// Les réglages après le banc : la chaîne calibrée (Auto la suit, calibration.toml écrit par le banc), ou sans
// banc l'Auto estimé ; un étage décoché sans banc passe en Personnalisé, la chaîne du niveau estimé sans lui
// (ses modèles : calibration_models, matrices dit si la carte a des unités matricielles).
PlaySettings settings_after_bench(const Wizard& wizard, PlaySettings chosen,
                                  const std::optional<MachineCalibration>& calibration, Tier tier,
                                  bool flicker_dropped = false, bool matrices = true);

}  // namespace kirari::app::play
