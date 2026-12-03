// Calage de la cadence sur un écran fixe : la sortie doit tenir un nombre entier k de vsyncs
// par image, sinon le motif 1-2 (x4 à 144 Hz) saccade. Ce fichier donne la vitesse de lecture
// qui rattrape l'écart.
#pragma once

#include <cstdint>
#include <optional>

#include "core/profile.h"
#include "core/types.h"

namespace kirari::core {

namespace pacing {
// L'audio suit la vitesse par rééchantillonnage, borné à 0,125 %.
inline constexpr double kMaxSpeedChange = 0.00125;
inline constexpr int kMaxVsyncsPerFrame = 16;
}  // namespace pacing

// La vitesse de lecture qui fait tenir à chaque image de output_fps un nombre entier de vsyncs d'un écran
// fixe à refresh_hz, à kMaxSpeedChange près ; rien sans calage possible (sortie plus rapide que l'écran,
// rapport trop loin d'un entier, valeur inconnue). Rien n'est pas « calé à la vitesse 1 ».
std::optional<double> vsync_lock(double refresh_hz, double output_fps);

}  // namespace kirari::core
