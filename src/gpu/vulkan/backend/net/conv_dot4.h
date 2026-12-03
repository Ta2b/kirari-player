// La variante dot4_int8 d'une Conv quantifiée en INT8 (ConvAttrs::in_quant, quant_grid Int8) : produits
// scalaires de quatre octets (Target::int_dot4, VK_KHR_shader_integer_dot_product accéléré), pour les cartes
// sans matrices coopératives (RDNA 1 et 2, GTX 16, Pascal). Noyau net_conv_dot4_int8_f16 : même calcul que
// coopmat_int8 (net/conv_low_bit.h), sans tuiles ; mêmes biais et échelles, poids réordonnés par paquets de
// 16 canaux d'entrée (dot4_weights). Derrière le noyau direct, qui reste le choix par défaut et la référence
// de l'autotuner. Interne à l'abaissement (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kDot4Int8 = "dot4_int8";
inline constexpr std::string_view kDot4Int8Shader = "net_conv_dot4_int8_f16";

// La variante convient-elle au nœud ? Produits accélérés annoncés, shader compilé, Conv à groupe unique dont
// l'entrée float16 en Nhwc16 est arrondie à la grille INT8, poids constants sur la grille INT8.
bool dot4_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target);

// Les candidats de la variante, ajoutés à out : tuning {pixels par invocation, taille du groupe}.
void add_dot4_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                         std::vector<KernelChoice>& out);

// Les octets [prise][cinp][np] de low_bit_blobs réordonnés en [prise][cinp / 16][np][16] : les 16 canaux
// d'entrée d'un canal de sortie se suivent, un uvec4 du noyau.
std::vector<std::byte> dot4_weights(const std::vector<std::byte>& matrix, std::uint32_t taps,
                                    std::uint32_t cin_padded, std::uint32_t cout_padded);

}  // namespace kirari::gpu::vk::net::detail
