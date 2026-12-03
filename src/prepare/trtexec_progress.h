// Progression d'une construction lue dans la sortie de trtexec, pour l'OSD.
//
// trtexec n'imprime pas de pourcentage : chaque ligne repère connue fixe une
// fraction, qui ne recule jamais. Les repères viennent des journaux de trtexec
// 10 et 11 (à vérifier sur trtexec 11.3) ; une ligne inconnue ne change rien. Entre « Finished parsing » et
// « Total Activation Memory », trtexec n'écrit rien (il n'est pas lancé en --verbose) : la barre de l'OSD
// avance alors avec le temps attendu (app/play/ui/build_progress.h), pas avec ces repères (C05-08) ; le
// constructeur dans le processus, lui, donne chaque étape (monitored).
#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace kirari::prepare {

struct BuildStage {
  float fraction = 0.0F;  // 0 à 1
  std::string stage;      // clé anglaise, traduite par l'interface (build_stage_text)
};

class TrtexecProgress {
 public:
  // Le constructeur dans le processus (gpu/nvidia/trt/build_in_process.h) écrit « &&&& PROGRESS 0.4321
  // <phase> » à chaque étape du moniteur de TensorRT : la fraction de la construction, rapportée ici à
  // [kMonitorFrom, kMonitorTo] ; trtexec n'en écrit jamais.
  static constexpr float kMonitorFrom = 0.10F;
  static constexpr float kMonitorTo = 0.90F;
  static std::optional<BuildStage> monitored(std::string_view line);
  // Rend une étape quand la ligne fait avancer la construction.
  std::optional<BuildStage> feed(std::string_view line);

  bool passed() const { return passed_; }  // « &&&& PASSED » vu
  bool failed() const { return failed_; }  // « &&&& FAILED » vu
  // « v110300 » de « &&&& RUNNING … [TensorRT v110300] » : la version de TensorRT que trtexec a chargée ;
  // vide pour toute autre ligne.
  static std::string reported_version(std::string_view line);
  // Dernière ligne d'erreur « [E] », pour le détail d'un refus ; vide sinon.
  const std::string& last_error() const { return last_error_; }

 private:
  float fraction_ = 0.0F;
  bool passed_ = false;
  bool failed_ = false;
  std::string last_error_;
};

}  // namespace kirari::prepare
