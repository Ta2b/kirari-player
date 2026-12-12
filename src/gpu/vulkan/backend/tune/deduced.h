// Le choix déduit d'une couche que ni le cache ni une table ne connaissent : rien ne se mesure, la règle
// vient de ce qu'on sait de la famille. Déduit, non mesuré. Sur une carte à matrices coopératives, le premier
// candidat matriciel, déjà en tête (Target::matrix_first), et sur une petite grille celui qui remplit la
// carte (net/conv_matrix.h, matrix_fill_first). Sans matrices, la règle de ncnn pour ses conv 3 × 3 de pas 1
// (convolution_vulkan.cpp : Winograd dès 16 canaux, calcul en fp16 empaqueté quand l'appareil l'a), puis le
// noyau direct en fp16 empaqueté à deux pixels par invocation, que la table Ada mesure 1,34 fois plus rapide
// que le direct en sommes float. Le choix passe ensuite par la vérification contre le noyau direct et par la
// porte de bout en bout, qui rendent les sommes en float à une couche trop loin de la référence. Les recettes
// de l'abaissement (Target::wino_cn, tile_weights ; docs/moteurs.md) remplacent le rang d'une table ou le
// choix déduit par leur variante, pour la mesurer face à la table sans campagne de tables : déduit lui aussi,
// jugé par la même vérification et la même porte.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net {

// Le candidat déduit parmi ceux de la couche (dans leur ordre : celui des variantes matricielles, ou du
// direct, en tête) ; jamais vide si candidates ne l'est pas.
const KernelChoice& deduced_choice(const Target& target, std::span<const KernelChoice> candidates);

// Une variante Winograd vertical cN_wino (« c64_wino », « c96_wino_f32 »…).
bool cn_wino_choice(const KernelChoice& choice);

// Ce qu'un essai prend à la place de chosen, parmi les candidats ; chosen sans essai ou sans remplaçant.
// Target::wino_cn : le premier cN_wino de la couche (ses réglages d'ordinaire les plus rapides en tête), à 64
// canaux seulement sur une petite grille (pixels de sortie connus, au plus detail::kMatrixSplitMaxPixels).
// Target::tile_weights : le jumeau d'un coopmat aux poids par tuiles (mêmes réglages, huitième à 1).
const KernelChoice& trial_choice(const Target& target, const KernelChoice& chosen,
                                 std::span<const KernelChoice> candidates, std::uint64_t pixels = 0);

// Les rangs d'une table, chacun précédé de ce que l'essai prend à sa place (sans doublon) : un remplaçant qui
// ne concorde pas laisse le rang d'origine.
std::vector<KernelChoice> with_trials(const Target& target, std::span<const KernelChoice> ranks,
                                      std::span<const KernelChoice> candidates);

}  // namespace kirari::gpu::vk::net
