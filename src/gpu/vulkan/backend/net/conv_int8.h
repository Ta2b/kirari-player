// La variante coopmat_int8 d'une Conv quantifiée en INT8 (ConvAttrs::in_quant) : tuiles s8 → s32 des RDNA 3
// et 4 et des RTX (Target::matrix_i8, net_conv_coopmat_int8.glsl). Interne à l'abaissement
// (net/lower_conv.cpp, net/conv_dot4.cpp) : éligibilité, candidats de l'autotuner, poids et échelles rangés.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kMatrixInt8 = "coopmat_int8";  // produits INT8 × INT8, sommes entières
inline constexpr std::string_view kMatrixInt8Shader = "net_conv_coopmat_int8_f16";

// Taille de sous-groupe des matrices coopératives : 32 exigé quand l'appareil le permet (les WMMA des RDNA en
// wave32, comme llama.cpp ; le pilote AMD annonce 64 par défaut), sinon celle du pilote.
std::uint32_t matrix_subgroup(const Target& target);

// La variante convient-elle au nœud ? Tuiles INT8 annoncées par le pilote, shader compilé, Conv à groupe
// unique dont l'entrée float16 en Nhwc16 est arrondie à la grille INT8, au plus 16 tuiles de 16 canaux de
// sortie, poids constants rangés sur la grille (recover_int8_weights).
bool int8_matrix_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target);

// Les candidats de la variante, si elle est éligible, ajoutés à out : derrière le noyau direct, qui reste le
// choix par défaut et la référence de l'autotuner (sortie comparée avant de retenir la variante).
void add_int8_matrix_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                std::vector<KernelChoice>& out);

// Les poids rangés [ky][kx][cin arrondi][cout arrondi] en octets INT8, puis les biais et les échelles
// (in_scale × échelle de chaque canal) ; nullopt si les poids ne tombent pas sur la grille.
struct Int8Blobs {
  std::vector<std::byte> weights;
  std::vector<std::byte> bias;
};
std::optional<Int8Blobs> int8_blobs(const lower::Tensor& weights, const lower::Tensor* bias, float in_scale,
                                    std::uint32_t cin_padded, std::uint32_t cout_padded);

}  // namespace kirari::gpu::vk::net::detail
