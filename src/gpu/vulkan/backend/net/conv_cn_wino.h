// La variante cN_wino d'une Conv float16 : 3 × 3 de C canaux vers C (16, 32, 48 ou 64), pas 1, bord 1, par
// Winograd F(2,3) vertical en matrices coopératives à sommes float16 (net_conv_cn_wino_f16.comp, un module
// par largeur), le noyau des corps de SPAN (C64, et C48 d'AnimeJaNai Performance) et d'ArtCNN (C32, C16),
// comme nets/span/wino.cuh sous CUDA. Une variante par largeur, « c<C>_wino », nommée comme son module : le
// cache de l'autotuner et les artefacts gardent ainsi le nom c64_wino d'avant la généralisation. Comme les
// autres sommes float16, sa sortie a droit à l'écart des variantes à précision réduite (tune/autotune.h,
// low_precision). En fin de liste : l'autotuner seul la retient. Interne à l'abaissement (net/lower_conv.cpp,
// net/lower.cpp).
// Sous Target::wino_cn (posé sur NVIDIA, backend.cpp) s'ajoutent la largeur 96 (la queue de DistilDRBA, huit
// ResConv à 96 canaux en Winograd vertical sous CUDA, nets/drba/tail.cuh) et les formes à sommes en float («
// c<C>_wino_f32 », modules net_conv_c<C>_wino_f32) : mêmes produits float16, sommes et plans de sommes en
// float, sans porte fondue. Celles-ci ne sont pas à précision réduite : la porte stricte de RIFE, DistilDRBA
// et TemporalFix les garde, là où elle écarte les sommes float16.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"
#include "lower/graph.h"
#include "lower/memory_plan.h"

namespace kirari::gpu::vk::net::detail {

// Les largeurs compilées (src/gpu/vulkan/backend/CMakeLists.txt, NAMED) : sommes float16 par défaut, puis
// celles de Target::wino_cn, en sommes float16 (96) et en sommes float (toutes).
inline constexpr std::array<std::uint32_t, 4> kWinoChannels{16, 32, 48, 64};
inline constexpr std::array<std::uint32_t, 1> kWinoTrialChannels{96};
inline constexpr std::array<std::uint32_t, 5> kWinoFloatChannels{16, 32, 48, 64, 96};

// « c<C>_wino » (« c<C>_wino_f32 » en sommes float), le nom de la variante, et « net_conv_c<C>_wino_f16 »
// (« _f32 »), celui de son module.
std::string cn_wino_variant(std::uint32_t channels, bool float_sums = false);
std::string cn_wino_shader(std::uint32_t channels, bool float_sums = false);

// La largeur d'une variante cN_wino, rien pour une autre variante ; float_sums dit sa forme.
struct WinoForm {
  std::uint32_t channels = 0;
  bool float_sums = false;
  friend bool operator==(const WinoForm&, const WinoForm&) = default;
};
std::optional<WinoForm> cn_wino_form(std::string_view variant);
std::optional<std::uint32_t> cn_wino_channels(std::string_view variant);

// Les colonnes de sortie d'un groupe (constante TW du noyau) : 16 pour la queue de DistilDRBA (96 canaux en
// sommes float16), 32 sinon. Son corps en 1080p (120 × 68) ne donnait que 136 groupes à 32 colonnes ; à 16,
// comme les blocs de 16 × 2 pixels de nets/drba/tail.cuh, 272 : RTX 4070 Ti, banc à instant seul, 26-28 →
// 24-25 µs par couche, 214 → 197 µs pour les huit.
std::uint32_t cn_wino_tile_width(std::uint32_t channels, bool float_sums = false);

// Mémoire partagée que déclare le noyau de C canaux pour pairs paires de lignes : la fenêtre (2 × pairs + 2
// lignes de TW + 2 pixels de C / 8 + 1 uvec4) ou les quatre plans de sommes (pairs × TW pixels × C demis
// chacun, ou floats en sommes float), le plus grand.
std::uint32_t cn_wino_shared_bytes(std::uint32_t channels, std::uint32_t pairs, bool float_sums = false);

// La largeur C si la variante convient au nœud, rien sinon. Tuiles 16 × 16 × 16 (à sommes float16 pour la
// forme float16), sous-groupes de 32, Conv 3 × 3 de pas 1, sans dilatation, bord 1, groupe unique, ni FP8 ni
// INT8, C canaux d'entrée et de sortie (avant un DepthToSpace fondu) pris dans kWinoChannels (plus
// kWinoTrialChannels, ou kWinoFloatChannels en sommes float, sous Target::wino_cn), entrée float16 en
// Nhwc16, poids constants.
std::optional<std::uint32_t> cn_wino_eligible(const lower::Graph& graph, const lower::Node& node,
                                              const Target& target, bool float_sums = false);

// Les candidats, ajoutés à out : tuning {paires de lignes, parts des canaux de sortie} ; les formes à sommes
// float après celles à sommes float16, sous Target::wino_cn seulement. Là où chaque somme
// float16 d'une tuile prend un registre de 32 bits (Target::matrix_f16_sums_wide, RDNA 3), pas plus de deux
// tuiles de 16 canaux de sortie par sous-groupe : à trois et quatre (48 et 64 canaux en une part), ACO
// déverse 211 et 1 116 VGPR sur gfx1152 (porte fondue, Mesa 25.2.8, appareil RADV nul).
void add_cn_wino_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                            std::vector<KernelChoice>& out);

// La porte de fin de bloc de SPAN que le nœud peut calculer dans son épilogue (le mode kGate des noyaux CUDA,
// nets/span/native.cuh) : le seul lecteur de sa sortie v, une Conv 1 × 1 de C canaux vers C à porte
// (Epilogue::gate, sortie = activation(W1·v + b1) × (v + r)), sans PRelu ni DepthToSpace ; v n'est ni une
// sortie du graphe ni rangée dans un autre tenseur. Le nœud lui-même : ni résiduel, ni porte, ni
// DepthToSpace. Rien sinon.
std::optional<std::size_t> cn_wino_gate(const lower::Graph& graph, std::size_t node,
                                        std::span<const lower::Alias> aliases);

// Poids transformés, en float16 : pour chaque colonne de prise dx et chaque point p (g0, (g0 + g1 + g2) / 2,
// (g0 − g1 + g2) / 2, g2, gi la prise de la ligne i), la matrice C × C (canal d'entrée, canal de sortie)
// rangée en tuiles 16 × 16 : [dx × 4 + p][entrée / 16][sortie / 16][16][16], chaque tuile en lignes (entrée,
// sortie), ou en colonnes (sortie, entrée) avec columns (B_COLS, essai --vk-weights-columns). C : w.dims[0],
// égal à w.dims[1].
std::vector<std::byte> cn_wino_weights(const lower::Tensor& w, bool columns = false);

}  // namespace kirari::gpu::vk::net::detail
