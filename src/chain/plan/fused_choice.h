// Les moteurs fusionnés de l'interpolation (kernels/spec/rife_fused.h, drba_fused.h) : faut-il les essayer
// pour cette lecture ? Ils le sont quand le réglage le veut, que le moteur le fait et que leur réseau est le
// moteur du mouvement. Ce qui reste, la reconnaissance du modèle
// et la construction des moteurs, se juge en les tentant (chain_setup.cpp, player_engines.cpp) : un refus
// garde le réseau entier.
#pragma once

#include <string>
#include <string_view>

#include "chain/plan/chain_settings.h"

namespace kirari::app::play {

// --- RIFE ---

// Vide : RIFE fusionné s'essaie. Sinon la raison, pour le journal. RIFE l'est aussi quand son entrée est
// celle de v1 (11 plans).
std::string rife_fused_declined(const ChainSettings& settings, bool backend_does_it, int rife_planes);

// La voie image du RIFE entier est la seule qualifiée pour Vulkan stable. L'option explicite du banc
// la demande toujours aussi sur les autres moteurs (notamment TensorRT).
bool rife_image_required(bool explicit_image, std::string_view backend_name);

// --- DistilDRBA ---

// Vide : DistilDRBA fusionné s'essaie. Sinon la raison, pour le journal.
std::string drba_fused_declined(const ChainSettings& settings, bool backend_does_it);

}  // namespace kirari::app::play
