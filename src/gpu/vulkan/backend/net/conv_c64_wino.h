// La variante c64_wino d'une Conv float16 : 3 × 3 de 64 canaux vers 64, pas 1, bord 1, par Winograd F(2,3)
// vertical en matrices coopératives à sommes float16 (net_conv_c64_wino_f16.comp), le noyau des corps de
// SPAN. Comme les autres sommes float16, sa sortie a droit à l'écart des variantes à précision réduite
// (tune/autotune.h, low_precision). En fin de liste : l'autotuner seul la retient. Interne à l'abaissement
// (net/lower_conv.cpp, net/lower.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"
#include "lower/memory_plan.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kC64Wino = "c64_wino";
inline constexpr std::string_view kC64WinoShader = "net_conv_c64_wino_f16";

// Mémoire partagée que déclare le noyau pour pairs paires de lignes : la fenêtre (2 × pairs + 2 lignes de
// 34 pixels de 9 uvec4) ou les quatre plans de sommes (pairs × 32 pixels × 64 demis chacun), le plus grand.
std::uint32_t c64_wino_shared_bytes(std::uint32_t pairs);

// La variante convient-elle au nœud ? Tuiles 16 × 16 × 16 à sommes float16, sous-groupes de 32, Conv 3 × 3
// de pas 1, sans dilatation, bord 1, groupe unique, ni FP8 ni INT8, 64 canaux d'entrée et de sortie (avant un
// DepthToSpace fondu), entrée float16 en Nhwc16, poids constants.
bool c64_wino_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target);

// Les candidats, ajoutés à out : tuning {paires de lignes, parts des canaux de sortie}.
void add_c64_wino_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                             std::vector<KernelChoice>& out);

// La porte de fin de bloc de SPAN que le nœud peut calculer dans son épilogue (le mode kGate des noyaux CUDA,
// nets/span/native.cuh) : le seul lecteur de sa sortie v, une Conv 1 × 1 de 64 canaux vers 64 à porte
// (Epilogue::gate, sortie = activation(W1·v + b1) × (v + r)), sans PRelu ni DepthToSpace ; v n'est ni une
// sortie du graphe ni rangée dans un autre tenseur. Le nœud lui-même : ni résiduel, ni porte, ni
// DepthToSpace. Rien sinon.
std::optional<std::size_t> c64_wino_gate(const lower::Graph& graph, std::size_t node,
                                         std::span<const lower::Alias> aliases);

// Poids transformés, en float16 : pour chaque colonne de prise dx et chaque point p (g0, (g0 + g1 + g2) / 2,
// (g0 − g1 + g2) / 2, g2, gi la prise de la ligne i), la matrice 64 × 64 (canal d'entrée, canal de sortie)
// rangée en tuiles 16 × 16 : [dx × 4 + p][entrée / 16][sortie / 16][16][16].
std::vector<std::byte> c64_wino_weights(const lower::Tensor& w);

}  // namespace kirari::gpu::vk::net::detail
