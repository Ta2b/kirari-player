// La carte du poste de mesure, la RTX 4070 Ti : deux chemins réglés et mesurés sur elle seule y sont allumés
// d'office, sans option ni case au menu (docs/moteurs.md, « Réservé à la RTX 4070 Ti »). Les autres cartes,
// RTX 40 comprises, ne les ont pas : personne ne les y a mesurés.
//
// - le warp cubique RIFE 4K sur sources RVB groupées (gpu::kTrialPackedWarp), +127 Mo de mémoire vidéo ;
// - les splats de GMFSS écrits directement dans l'entrée du GridNet natif (gpu::kTrialGmfssDirectSplats).
//
// Le backend NVIDIA les garde en plus à sm 8.9 et à leurs tailles mesurées.
#pragma once

#include <string_view>

namespace kirari::app::play {

inline constexpr std::string_view kReferenceCard = "NVIDIA GeForce RTX 4070 Ti";

// Le nom tel que Vulkan et CUDA le donnent ; une 4070 Ti SUPER (autre puce, 16 Go) n'en est pas une.
constexpr bool reference_card(std::string_view gpu_name) {
  return gpu_name == kReferenceCard;
}

}  // namespace kirari::app::play
