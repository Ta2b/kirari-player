// La carte en haut à gauche qui confirme la série d'un dossier avant de mettre à jour les listes d'anime
// (list_tracker.h, choix de Tatoub) : « Sousou no Frieren (2023, 28 ép.) ? » avec Yes, Other season (les
// autres candidates d'AniList, à choisir dans la carte) et Not this folder. Elle paraît au début d'un épisode
// d'un dossier jamais confirmé, part seule après kSeriesCardUs sans réponse (le temps s'arrête tant que la
// souris est dessus) et revient à l'épisode suivant. Le menu (settings_lists.h) garde de quoi changer
// ensuite.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

#include "app/play/session/list_tracker.h"
#include "app/play/ui/motion.h"

namespace kirari::app::play {

inline constexpr std::int64_t kSeriesCardUs = 20'000'000;

struct SeriesAnswer {
  std::filesystem::path folder;
  std::optional<AniListSeries> chosen;  // rien : « pas ce dossier »
};

class SeriesCard {
 public:
  // Un nouvel épisode : une carte partie sans réponse peut revenir.
  void new_file() { gone_ = false; }
  // Le tour : la question du suivi (rien : pas de carte) ; masked, le menu ouvert par-dessus. Vrai tant que
  // la carte est à l'écran ou bouge : l'interface se recompose.
  bool follow(std::int64_t now_us, const std::optional<SeriesQuestion>& question, bool masked);
  // La dessine à ce coin ; la réponse donnée à ce tour. hovered : la souris est dessus.
  std::optional<SeriesAnswer> draw(std::int64_t now_us, float left, float top, float scale, bool& hovered);

 private:
  std::optional<SeriesQuestion> question_;
  std::size_t picked_ = 0;    // la candidate proposée
  bool choosing_ = false;     // « Other season » : la liste des candidates ouverte
  bool gone_ = false;         // partie sans réponse pour cet épisode
  std::int64_t seen_us_ = 0;  // temps passé à l'écran sans la souris dessus
  std::int64_t last_us_ = 0;
  bool hovered_ = false;
  Appear motion_;
};

}  // namespace kirari::app::play
