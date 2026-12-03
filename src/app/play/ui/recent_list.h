// La liste « Reprendre » de l'accueil : les dernières vidéos laissées en cours (resume.h), lues une fois à
// l'ouverture de l'accueil, sans toucher au disque pour les montrer. Un fichier absent (disque débranché)
// reste dans la liste : il ne se signale qu'au clic, où la lecture le dirait de toute façon. Recherche :
// notes « Accueil et reprise » (mpv, VLC, MPC-HC, Kodi, Jellyfin, Plex, KOReader).
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "app/play/session/resume.h"

namespace kirari::app::play {

// Une ligne de la liste, prête à dessiner.
struct RecentRow {
  std::filesystem::path file;
  std::string title;       // le nom sans étiquettes d'équipe ni de format (recent_title)
  std::string remaining;   // « 12 min left », ou la position quand la durée est inconnue
  float progress = -1.0F;  // 0 à 1 ; négatif : durée inconnue, pas de barre
};

// Le nom d'une vidéo pour la liste : le nom de fichier sans extension, sans les étiquettes entre crochets ou
// parenthèses qui le précèdent ou le suivent ([Groupe], [1080p], (BD)), soulignés et points changés en
// espaces. Le nom entier quand il ne resterait rien. Pur.
std::string recent_title(const std::filesystem::path& file);

// Les lignes de la liste depuis la mémoire de reprise, la plus récente d'abord. Pur (sans le disque).
std::vector<RecentRow> recent_rows(const std::vector<RecentVideo>& videos);

}  // namespace kirari::app::play
