// Le choix déduit d'une couche que ni le cache ni une table ne connaissent : rien ne se mesure, la règle
// vient de ce qu'on sait de la famille. Déduit, non mesuré. Sur une carte à matrices coopératives, le premier
// candidat matriciel, déjà en tête (Target::matrix_first), et sur une petite grille celui qui remplit la
// carte (net/conv_matrix.h, matrix_fill_first). Sans matrices, la conv par tuiles d'abord (32 canaux d'entrée
// et plus, 1 × 1 comprises ; 64 sur une petite grille, jusqu'à 32 × 32 pixels), puis selon la taille de la
// grille : le noyau direct en fp16 empaqueté à quatre pixels par invocation sur une grande (64 canaux et
// plus), à un sur une moyenne, Winograd en fp16 empaqueté sur une petite ; en sommes float, le direct à
// quatre quads hors des petites grilles. Notre Winograd F(2×2) d'un quad par invocation n'est pas celui de
// ncnn, en GEMM : il perd 1,7 à 4 fois hors des petites grilles (tune/deduced.cpp). Le choix passe ensuite
// par la vérification contre le noyau direct et par la porte de bout en bout, qui rendent les sommes en float
// à une couche trop loin de la référence. Les recettes de l'abaissement (Target::wino_cn, tile_weights ;
// docs/engines.md) remplacent le rang d'une table ou le choix déduit par leur variante, pour la mesurer face
// à la table sans campagne de tables : déduit lui aussi, jugé par la même vérification et la même porte.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net {

// Le candidat déduit parmi ceux de la couche (dans leur ordre : celui des variantes matricielles, ou du
// direct, en tête) ; jamais vide si candidates ne l'est pas. pixels : ceux de la sortie, lot compris (0 : non
// connus, la règle des petites grilles) ; channels : les canaux d'entrée d'un groupe (0 : non connus, ou une
// 1 × 1) ; outputs : les canaux de sortie de la Conv, avant un DepthToSpace fondu (0 : non connus) ;
// pointwise_channels : ceux d'une 1 × 1, que seule la conv par tuiles compte ; stride : le plus grand pas de
// la Conv (1 : pas 1, ou non connu).
const KernelChoice& deduced_choice(const Target& target, std::span<const KernelChoice> candidates,
                                   std::uint64_t pixels = 0, std::uint32_t channels = 0,
                                   std::uint32_t outputs = 0, std::uint32_t pointwise_channels = 0,
                                   std::uint32_t stride = 1);

// Matrices sur une petite grille (au plus detail::kMatrixSplitMaxPixels pixels de sortie), 128 canaux
// d'entrée au moins et au plus 2^18 pixels × canaux : le coopmat à tuiles à halo, canaux découpés en deux sur
// la grille, s'il est candidat ; nullptr sinon. Il passe devant la table de la famille (tune/autotune.cpp).
const KernelChoice* small_halo_split(const Target& target, std::span<const KernelChoice> candidates,
                                     std::uint64_t pixels, std::uint32_t channels);

// Matrices de 2^14 à 2^18 pixels de sortie, 16 canaux d'entrée au moins : le coopmat à tuiles à halo de deux
// tuiles de M sur quatre sous-groupes, poids par tuiles, sommes en float, s'il est candidat ; nullptr sinon.
// Sous la porte stricte, il passe devant les tables (tune/autotune.cpp).
const KernelChoice* halo_tile(const Target& target, std::span<const KernelChoice> candidates,
                              std::uint64_t pixels, std::uint32_t channels);

// Matrices, Conv de pas 2 de moins de 2^14 pixels de sortie et 48 canaux d'entrée au moins : le coopmat à
// tuiles à halo d'une tuile de M sur quatre sous-groupes, canaux découpés sur la grille s'il le peut, s'il
// est candidat ; nullptr sinon. Il passe devant la table de la famille (tune/autotune.cpp), relevée avant que
// les tuiles à halo ne lisent le pas 2. Les règles des tuiles à halo de pas 1 (small_halo_split, halo_tile)
// ne s'y appliquent pas.
const KernelChoice* strided_halo(const Target& target, std::span<const KernelChoice> candidates,
                                 std::uint64_t pixels, std::uint32_t channels);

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
