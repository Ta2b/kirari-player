// Les moteurs fusionnés de l'interpolation (kernels/spec/rife_fused.h, drba_fused.h) : faut-il les essayer
// pour cette lecture ? Ils le sont quand le réglage le veut, que le moteur le fait et que leur réseau est le
// moteur du mouvement au cran Équilibre (le modèle tel que livré). Ce qui reste, la reconnaissance du modèle
// et la construction des moteurs, se juge en les tentant (chain_setup.cpp, player_engines.cpp) : un refus
// garde le réseau entier.
#pragma once

#include <string>
#include <string_view>

#include "app/play/chain/plan/precision.h"
#include "app/play/settings/settings.h"

namespace kirari::app::play {

// --- RIFE ---

// Vide : RIFE fusionné s'essaie. Sinon la raison, pour le journal. RIFE l'est aussi quand son entrée est
// celle de v1 (11 plans). tier : le cran que la lecture aura vraiment (model_tier, model_choice.h), pas celui
// du réglage : un cran Qualité ou Performance dont le graphe manque retombe sur le modèle livré, celui que la
// découpe connaît (A31-06).
std::string rife_fused_declined(const PlaySettings& settings, bool backend_does_it, int rife_planes,
                                PrecisionTier tier);

// La voie image du RIFE entier est la seule qualifiée pour Vulkan stable. L'option explicite du banc
// la demande toujours aussi sur les autres moteurs (notamment TensorRT).
bool rife_image_required(bool explicit_image, std::string_view backend_name);

// --- DistilDRBA ---

// Vide : DistilDRBA fusionné s'essaie. Sinon la raison, pour le journal. Le cran de précision se juge à part
// (drba_tier), une fois le modèle trouvé.
std::string drba_fused_declined(const PlaySettings& settings, bool backend_does_it);

// Ce que DistilDRBA charge pour le cran demandé (A31-06, A31-07) :
//  - Qualité avec son graphe « _fp32 » : ce graphe, en moteur entier ;
//  - Performance : la chaîne fusionnée FP16 quand elle s'essaie, plus rapide et plus juste que le graphe
//    « _fp8 » entier (tools/release/publier-modeles-fp8.sh) ; ce graphe seulement sans elle, sur un moteur
//    FP8 ;
//  - tout le reste, dont un cran dont le graphe manque : le modèle livré, fusionné s'il s'essaie.
struct DrbaTier {
  PrecisionTier tier = PrecisionTier::Balanced;  // le graphe à charger
  bool fused = false;                            // la chaîne fusionnée s'essaie
  std::string why;                               // vide si le cran demandé est rendu tel quel
};
DrbaTier drba_tier(PrecisionTier asked, bool fused_possible, TierSupport graphs);

}  // namespace kirari::app::play
