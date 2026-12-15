// Le verdict des noyaux CUDA natifs dans la chaîne (ADR 0018, engines/kernel_verdict.h) : le SPAN chargé sous
// CUDA se compare à la référence Vulkan du même modèle à la taille de travail ; un refus fait passer la
// chaîne sur Vulkan, le dit au journal et à l'écran, et se garde pour ne pas recommencer à chaque ouverture.
//
// Écart à l'ADR, gardé sur mesure : le verdict tourne à l'ouverture, avant la lecture, et non sur un fil à
// part pendant qu'elle a commencé. À froid, 1,1 s en 1080p (la plus grande entrée du SPAN ×2) et 0,7 s en
// 720p sur une RTX 4070 Ti, sous le seuil de 2 s par chaîne de l'ADR ; rien ensuite tant que la clé du
// verdict (carte, pilote, module, modèle, taille) ne change pas. Un fil à part ajouterait la bascule en
// pleine lecture pour au plus une seconde. La bibliothèque du lecteur est une pour toute la chaîne, donc un
// refus envoie tous les réseaux sur Vulkan, pas le seul SPAN. RIFE, DistilDRBA, TemporalFix et GMFSS ne sont
// pas encore jugés (entrées multiples, ou pas de manifeste Vulkan pour GMFSS).
#pragma once

#include <expected>

#include "app/play/live/chain_setup.h"

namespace kirari::app::play {

enum class KernelCheck : std::uint8_t {
  Passed,   // sortie conforme, ou verdict gardé conforme
  Refused,  // sous le seuil : la chaîne doit passer sur Vulkan
  Skipped,  // pas sous CUDA, coupé (--no-kernel-check, case Avancé) ou sans référence Vulkan
};

// Le verdict du SPAN de c (c.engine, déjà chargé). Rien n'est jugé hors du backend CUDA.
KernelCheck check_span_kernels(Player& p, const gpu::BackendInit& init, const ChainEngines& c,
                               const PlaySettings& settings);

// p.library et c.backend passent sur la bibliothèque Vulkan ; le SPAN chargé et sa variante sont relâchés.
// Refus : pas de Vulkan installé, ou il refuse l'appareil.
std::expected<void, Refusal> move_chain_to_vulkan(Player& p, const gpu::BackendInit& init, ChainEngines& c);

}  // namespace kirari::app::play
