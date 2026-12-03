// Pourcentage affiché pendant la construction d'un moteur TensorRT.
//
// Le constructeur dans le processus (gpu/nvidia/trt/build_in_process.h) rapporte chaque étape de TensorRT :
// la barre les suit. trtexec, lui (constructeur brut, recettes certifiées), ne donne que quelques repères
// (prepare/trtexec_progress.h), et le choix des tactiques, l'essentiel du temps, n'en a aucun : la barre
// avance alors au temps écoulé rapporté à la durée attendue (celle des constructions précédentes du même
// modèle, mise à l'échelle des pixels), ralentit au-delà, ne recule jamais et n'atteint 100 % qu'à la fin ;
// ses repères servent de plancher.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::app::play {

// L'étape de construction de prepare (une clé anglaise, prepare/trtexec_progress.cpp) dans la langue de
// l'interface ; une étape inconnue reste telle quelle.
std::string build_stage_text(std::string_view stage);

// Durée attendue, en secondes, sans construction précédente du modèle.
inline constexpr double kDefaultBuildSeconds = 60.0;

class BuildProgress {
 public:
  BuildProgress(double expected_seconds, std::int64_t started_us);

  // Repère de la construction (fraction 0 à 1, étape de prepare) : plancher de la barre. Une étape du
  // moniteur de TensorRT (« Choosing tactics » au-delà de son début, constructeur dans le processus) fait
  // suivre à la barre les étapes, et non plus le temps attendu.
  void marker(float fraction, std::string_view stage = {});
  void finish() { finished_ = true; }
  // La fraction à afficher à cet instant, 0 à 1 ; 1 seulement une fois finie.
  float fraction(std::int64_t now_us) const;
  double elapsed_seconds(std::int64_t now_us) const;
  // Le temps restant estimé, comme la copie de fichiers de Windows ou 7-Zip : au départ la durée attendue
  // (constructions passées), puis, dès que les étapes du moniteur disent l'avancement, de plus en plus la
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
  bool stepped_ = false;  // des étapes du moniteur sont venues
  bool finished_ = false;
};

// Une construction passée, lue dans un journal de construction du cache (*.build.log : la ligne
// de commande de trtexec, puis « Engine built in 60.2 sec »).
struct PastBuild {
  std::filesystem::path onnx;
  int width = 0;  // forme optimale de l'entrée
  int height = 0;
  std::int64_t pixels = 0;  // hauteur × largeur
  double seconds = 0.0;
};
std::optional<PastBuild> read_build_log(std::string_view text);
// Les constructions lisibles du cache, dans l'ordre du dossier (128 au plus).
std::vector<PastBuild> past_builds(const std::filesystem::path& cache_dir);

// B08-12 : un moteur chargé par la chaîne, tel que prepare_engine l'a construit : le graphe vraiment donné à
// la construction (la variante mouvement dérivée, le manifeste d'un fusionné, une variante de SPAN) et la
// taille de son entrée.
struct LoadedEngine {
  std::filesystem::path onnx;
  int width = 0;
  int height = 0;
};
// La construction passée est-elle celle de ce moteur ? Le même fichier à la même taille ; pour un fusionné
// (manifeste « .rifefused », « .drbafused »), un de ses morceaux, nommés d'après le manifeste.
bool built_from(const LoadedEngine& engine, const PastBuild& past);

// Durée attendue pour construire onnx à pixels (hauteur × largeur de l'entrée) : la construction
// passée du même modèle la plus proche en pixels, allongée en pixels^0,8 pour une entrée plus grande
// (SPAN : 60 s en 720p, 116 s en 1080p sur la 4070 Ti), jamais raccourcie ; sans historique, first_s
// (kDefaultBuildSeconds par défaut) à kReferencePixels, allongé de même.
double expected_build_seconds(const std::filesystem::path& cache_dir, const std::filesystem::path& onnx,
                              std::int64_t pixels, double first_s = kDefaultBuildSeconds);

}  // namespace kirari::app::play
