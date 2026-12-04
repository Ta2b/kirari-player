// Où va une capture d'écran (lot 5) : le dossier Images du système, puis « Kirari », puis la série (le titre
// lu dans le nom du fichier, episode_name.h, sinon le dossier de la vidéo), et un nom qui dit l'épisode et
// l'instant : « Images/Kirari/Sousou no Frieren/[SubsPlease] Sousou no Frieren - 01 (1080p) 12-03.250.png ».
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace kirari::app::play {

// Un nom sans les caractères que Windows refuse (< > : " / \ | ? * et les contrôles), ni espace ou point au
// bout ; « Kirari » s'il ne reste rien.
std::string file_name_safe(std::string_view name);

// « 12-03.250 », « 1-02-03.250 » au-delà d'une heure : l'instant, lisible et triable dans un nom de fichier.
std::string screenshot_clock(std::int64_t position_us);

// Le chemin de la capture de video à position_us sous pictures ; un fichier déjà là donne « … (2).png ».
std::filesystem::path screenshot_path(const std::filesystem::path& pictures,
                                      const std::filesystem::path& video, std::int64_t position_us);

}  // namespace kirari::app::play
