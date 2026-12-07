// Pourcentage affiché pendant la préparation d'un moteur.
//
// Les étapes du constructeur Vulkan (mesure des noyaux, porte de qualité) disent l'avancement réel : la barre
// les suit. Sans elles, la barre avance au temps écoulé rapporté à la durée attendue (celle des préparations
// passées, build_history.h, ou une durée par défaut mise à l'échelle des pixels), ralentit au-delà, ne recule
// jamais et n'atteint 100 % qu'à la fin ; les repères du début et de la fin servent de plancher.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace kirari::app::play {

// L'étape rapportée par le backend dans la langue de l'interface ; une étape inconnue reste telle quelle.
std::string build_stage_text(std::string_view stage);

// Durée attendue, en secondes, sans construction précédente du modèle.
inline constexpr double kDefaultBuildSeconds = 60.0;

class BuildProgress {
 public:
  BuildProgress(double expected_seconds, std::int64_t started_us);

  // Repère de la construction (fraction 0 à 1, étape du backend) : plancher de la barre. Une étape du
  // constructeur Vulkan au-delà de son début fait suivre à la barre les étapes, et non plus le temps attendu.
  void marker(float fraction, std::string_view stage = {});
  void finish() { finished_ = true; }
  // La fraction à afficher à cet instant, 0 à 1 ; 1 seulement une fois finie.
  float fraction(std::int64_t now_us) const;
  double elapsed_seconds(std::int64_t now_us) const;
  // Le temps restant estimé, comme la copie de fichiers de Windows ou 7-Zip : au départ la durée attendue
  // (préparations passées), puis, dès que les étapes du constructeur disent l'avancement, de plus en plus la
  // vitesse observée (écoulé ÷ fraction), pondérée par la fraction faite. L'estimation peut donc remonter
  // quand une étape lente commence ; 0 une fois la durée estimée dépassée ou la construction finie.
  double remaining_seconds(std::int64_t now_us) const;
  bool stepped() const { return stepped_; }
  // Plus d'une fois et demie la durée attendue (B24-08) : la barre à 99 % ne dirait plus rien, l'écran
  // passe à la barre sans pourcentage, avec le temps écoulé dans le détail.
  bool overdue(std::int64_t now_us) const {
    return !finished_ && !stepped_ && elapsed_seconds(now_us) > 1.5 * expected_s_;
  }
  double expected_seconds() const { return expected_s_; }

 private:
  double expected_s_;
  std::int64_t started_us_;
  float marker_ = 0.0F;
  bool stepped_ = false;  // des étapes du constructeur sont venues
  bool finished_ = false;
};

// Durée attendue pour préparer un modèle à pixels (hauteur × largeur de l'entrée), sans préparation passée
// mesurée (build_history.h) : first_s à kReferencePixels, allongé en pixels^0,8 pour une entrée plus grande,
// jamais raccourci.
double expected_build_seconds(std::int64_t pixels, double first_s = kDefaultBuildSeconds);

}  // namespace kirari::app::play
