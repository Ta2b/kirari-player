// Le plafond des parcours du dossier de la vidéo (épisode voisin, sous-titres externes) : B35-07, un dossier de
// 20 000 fichiers sur un partage réseau ne retarde pas la première image.
#pragma once

#include <cstddef>

namespace kirari::app::play {

inline constexpr std::size_t kMaxScannedEntries = 5000;

}  // namespace kirari::app::play
