// RIFE fusionné (kernels/spec/rife_fused.h) : faut-il l'essayer pour cette lecture ? Il l'est quand le
// réglage le veut, que le moteur le fait, que RIFE est le moteur du mouvement au cran Équilibre (le modèle
// tel que livré) et que son entrée est celle de v1 (11 plans). Ce qui reste, la reconnaissance du modèle et
// la construction des six moteurs, se juge en les tentant (chain_setup.cpp) : un refus garde le RIFE entier.
#pragma once

#include <string>
#include <string_view>

#include "app/play/settings/settings.h"

namespace kirari::app::play {

// Vide : RIFE fusionné s'essaie. Sinon la raison, pour le journal.
// tier : le cran que la lecture aura vraiment (model_tier, model_choice.h), pas celui du réglage : un cran
// Qualité ou Performance dont le graphe manque retombe sur le modèle livré, celui que la découpe connaît
// (A31-06).
std::string rife_fused_declined(const PlaySettings& settings, bool backend_does_it, int rife_planes,
                                PrecisionTier tier);

// La voie image du RIFE entier est la seule qualifiée pour Vulkan stable. L'option explicite du banc
// la demande toujours aussi sur les autres moteurs (notamment TensorRT).
bool rife_image_required(bool explicit_image, std::string_view backend_name);

}  // namespace kirari::app::play
