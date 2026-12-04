// La variante winograd_tiles d'une Conv 3 × 3 de pas 1 : le Winograd F(2×2, 3×3) des cartes sans matrices
// coopératives (net_conv_wino.glsl) à WT tuiles voisines par invocation au lieu d'une, le blocage en
// registres des noyaux CUDA (kernels/conv/conv.cuh, Rows lignes par warp) : chaque poids lu sert WT fois, et
// les colonnes communes à deux tuiles ne se lisent qu'une fois. Même module que winograd (constante WT), même
// rangement des poids ; chaque tuile somme dans le même ordre, la sortie est celle de winograd au bit près.
// Proposée derrière chaque candidat winograd, que l'autotuner seul retient. Interne à l'abaissement
// (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kWinogradTiles = "winograd_tiles";             // float
inline constexpr std::string_view kWinogradTilesPacked = "winograd_tiles_f16p";  // fp16 empaqueté
// quads × WT au plus : les sommes de 16 × 4 × quads × WT floats tiennent en registres.
inline constexpr std::uint32_t kWinogradTilesMax = 4;
// WT proposé, à un quad seulement : sous lavapipe, un quad et WT 4 ou deux quads et WT 2 étaient trois à
// cinq fois plus lents que winograd (les sommes débordent des registres), un quad et WT 2 aussi rapide ou
// plus.
inline constexpr std::uint32_t kWinogradTilesProposed = 2;

// La variante winograd de même calcul (« winograd » ou « winograd_f16p »), rien pour une autre variante.
std::optional<std::string_view> wino_tiles_base(std::string_view variant);

// Derrière chaque candidat winograd {1, groupe} de out : {1, groupe, kWinogradTilesProposed}.
void add_wino_tiles_candidates(std::vector<KernelChoice>& out);

}  // namespace kirari::gpu::vk::net::detail
