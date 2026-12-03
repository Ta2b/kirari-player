// Les durées réelles des préparations de moteurs, de la demande au moteur prêt, quel que soit le backend
// (TensorRT, noyaux natifs, Vulkan) : la barre de préparation s'y règle (build_progress.h). Les journaux de
// trtexec ne donnent que le temps de trtexec seul, et rien pour les autres backends : la barre y prenait une
// durée par défaut, filait à 30 % puis sautait à 100 %, ou rampait à 99 % pendant le chargement et l'essai
// du natif qui suivent.
//
// Un fichier texte à côté des moteurs (build-times.tsv) : modèle, largeur, hauteur, backend, secondes ; la
// dernière ligne d'une clé l'emporte.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::app::play {

struct BuildKey {
  std::string model;  // le nom du fichier du modèle, sans dossier
  int width = 0;
  int height = 0;
  std::string backend;  // « tensorrt », « vulkan »
};

struct BuildRecord {
  BuildKey key;
  double seconds = 0.0;
};

// Les lignes lisibles d'un texte build-times.tsv ; une ligne fautive est sautée.
std::vector<BuildRecord> parse_build_history(std::string_view text);
// Le texte du fichier : une ligne par clé, la plus récente, au plus kMaxBuildRecords.
std::string format_build_history(const std::vector<BuildRecord>& records);
inline constexpr std::size_t kMaxBuildRecords = 256;

// La durée attendue pour cette clé : la mesure de la même clé, sinon celle du même modèle et du même
// backend à la taille la plus proche, mise à l'échelle des pixels ; rien sans mesure de ce modèle.
std::optional<double> recorded_build_seconds(const std::vector<BuildRecord>& records, const BuildKey& key);

// Lecture et écriture du fichier du dossier des moteurs. L'écriture est atomique ; un échec n'est que dit
// au journal (la barre retombe sur les journaux de trtexec).
std::vector<BuildRecord> read_build_history(const std::filesystem::path& engines_dir);
void record_build(const std::filesystem::path& engines_dir, const BuildKey& key, double seconds);

// Le temps restant affiché, arrondi au-dessus : à la seconde sous 10 s, pour que le décompte finisse
// comme celui d'une copie, à 5 s jusqu'à 2 min, à la minute au-delà ; 0 seulement pour une estimation
// épuisée (l'écran dit alors « finalisation »).
std::int64_t shown_remaining_seconds(double remaining);

}  // namespace kirari::app::play
