// Le choix déduit d'une couche que ni le cache ni une table ne connaissent : rien ne se mesure, la règle
// vient de ce qu'on sait de la famille. Déduit, non mesuré. Sur une carte à matrices coopératives, le premier
// candidat matriciel, déjà en tête (Target::matrix_first). Sans matrices, la règle de ncnn pour ses conv 3 ×
// 3 de pas 1 (convolution_vulkan.cpp : Winograd dès 16 canaux, calcul en fp16 empaqueté quand l'appareil
// l'a), puis le noyau direct en fp16 empaqueté à deux pixels par invocation, que la table Ada mesure 1,34
// fois plus rapide que le direct en sommes float. Le choix passe ensuite par la vérification contre le noyau
// direct et par la porte de bout en bout, qui rendent les sommes en float à une couche trop loin de la
// référence.
#pragma once

#include <span>

#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net {

// Le candidat déduit parmi ceux de la couche (dans leur ordre : celui des variantes matricielles, ou du
// direct, en tête) ; jamais vide si candidates ne l'est pas.
const KernelChoice& deduced_choice(const Target& target, std::span<const KernelChoice> candidates);

}  // namespace kirari::gpu::vk::net
