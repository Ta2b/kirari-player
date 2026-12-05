// Réglages et candidats de la variante coopmat d'une Conv float16 (net_conv_coopmat.glsl, tuiles de
// 16 × 16 × 16) : tuning {tm, sous-groupes, B partagée, épilogue en registres, halo, tuiles de canaux par
// groupe, tranches de K, poids par tuiles}, les absents à 0 (une tranche de K). L'éligibilité du nœud et
// l'émission restent dans net/lower_conv.cpp ; ici, ce qui ne dépend que des formes et de l'appareil.
// Interne à l'abaissement.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/program.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kMatrix = "coopmat";
inline constexpr std::string_view kMatrixAcc16 = "coopmat_acc16";  // sommes en float16
inline constexpr std::uint32_t kMatrixMaxSplit = 8;                // tranches de K au plus
// Découpe de K proposée jusque-là : au-delà, la grille remplit l'appareil sans elle.
inline constexpr std::uint64_t kMatrixSplitMaxPixels = 256ULL * 256ULL;

struct MatrixTuning {
  std::uint32_t tm = 0;
  std::uint32_t subgroups = 0;
  std::uint32_t shared_b = 0;  // 1 : B de l'étape en mémoire partagée
  std::uint32_t direct = 0;    // 1 : épilogue en registres (DIRECT_EPI)
  std::uint32_t halo = 0;      // 1 : tuiles 2D avec halo
  std::uint32_t ntg = 0;       // tuiles de 16 canaux de sortie par groupe, 0 : toutes
  std::uint32_t split = 1;     // tranches de K (SPLIT), 1 : aucune
  std::uint32_t tiled_b = 0;   // 1 : poids par tuiles de 16 × 16 (matrix_weights_tiled, modules « _tb »)
};
MatrixTuning matrix_tuning(const KernelChoice& choice);

// Ce que les candidats lisent d'une Conv que la variante sait calculer.
struct MatrixShape {
  lower::Dims result;            // forme calculée, avant le DepthToSpace fondu
  std::uint32_t cinp = 16;       // canaux d'entrée rangés en Nhwc16, multiple de 16
  std::optional<Window> window;  // absente : ni halo ni découpe de K
  bool direct_epilogue = false;  // l'épilogue en registres convient (direct_epilogue_eligible)
};

// Les candidats de la variante, dans l'ordre : sommes en float, B partagée, sommes en float16 ; tuiles à
// halo ; épilogue en registres ; canaux découpés sur la grille ; les mêmes aux poids par tuiles ; découpe de
// K. Tous derrière le premier, que l'autotuner seul départage. Avec Target::weights_columns, pas de jumeaux
// aux poids par tuiles : chaque candidat lit déjà ses poids par tuiles, en colonnes.
void add_matrix_candidates(const Target& target, const MatrixShape& shape, std::vector<KernelChoice>& out);

// Tuiles de 16 canaux de sortie.
std::uint32_t matrix_tiles(std::uint32_t cout);
// Canaux d'entrée par étape : le plus grand de 64, 32, 16 qui divise cinp et tient en mémoire partagée.
std::uint32_t matrix_step_channels(std::uint32_t cinp, std::uint32_t subgroups, std::uint32_t tm,
                                   std::uint32_t np, std::uint32_t max_shared);
// Variante à halo : le plus grand de 64, 32, 16 qui divise cinp et dont les deux fenêtres tiennent.
std::uint32_t matrix_halo_step_channels(std::uint32_t cinp, std::uint32_t subgroups, std::uint32_t hpix,
                                        std::uint32_t max_shared);

// La découpe de K tient-elle ? Au plus kMatrixMaxSplit tranches, au moins une étape par tranche, sans halo ni
// épilogue en registres.
bool matrix_split_fits(const MatrixTuning& t, std::uint32_t steps);

// Constantes de net_conv_reduce après une Conv coopmat découpée : les 30 premières de la Conv, puis celles de
// la Conv directe (quads, groupe de 256, un pixel, DepthToSpace, sans grille FP8, tranches).
std::vector<std::uint32_t> matrix_reduce_constants(std::span<const std::uint32_t> conv,
                                                   const lower::Epilogue& e, std::uint32_t split);

// Le module du noyau : net_conv_coopmat_f16 ou _acc16, « _tb » aux poids par tuiles.
std::string_view matrix_shader(bool acc16, bool tiled_b);

// La matrice B d'une Conv en float16 (net/weights.h) : en colonnes avec Target::weights_columns, sinon par
// tuiles (tiled) ou en lignes.
std::vector<std::byte> matrix_b_blob(const lower::Tensor& w, std::uint32_t cin_padded,
                                     std::uint32_t cout_padded, bool tiled, const Target& target);
// B_COLS, la constante qui suit les dernières de coopmat et de cN_wino, ajoutée seulement avec
// Target::weights_columns : sans l'essai, le programme d'avant reste le même.
void add_b_columns(std::vector<std::uint32_t>& constants, const Target& target);

}  // namespace kirari::gpu::vk::net::detail
