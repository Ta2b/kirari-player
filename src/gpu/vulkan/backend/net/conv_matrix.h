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
// Sous-groupes qu'un dispatch doit lancer pour occuper une carte : 768, comme les 192 blocs de 4 warps du
// natif sur la même couche, environ 13 par SM d'une RTX 4070 Ti (60 SM). Déduit, non mesuré : le bloc 0 de
// RIFE 4.25 (192 canaux à 34 × 60) n'en lance que 128 au premier réglage, et y passe 0,10 à 0,27 ms par
// couche contre 0,018 ms en natif (profil par dispatch, RTX 4070 Ti) ; les 64 canaux à
// 136 × 240 de son bloc 3 en lancent 1 020 et gardent leur réglage.
inline constexpr std::uint64_t kMatrixFillSubgroups = 768;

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
// Le premier est le choix déduit (tune/deduced.h) : sur une petite grille où il ne lance pas
// kMatrixFillSubgroups sous-groupes, celui qui les lance passe devant (matrix_fill_first).
void add_matrix_candidates(const Target& target, const MatrixShape& shape, std::vector<KernelChoice>& out);

// Sous-groupes que lance un réglage sans halo : tuiles de pixels × images × groupes de canaux × tranches de
// K, fois les sous-groupes d'un groupe (la grille de net_conv_coopmat.glsl).
std::uint64_t matrix_subgroups_launched(const MatrixShape& shape, const MatrixTuning& t);

// Le candidat en tête quand le premier n'occupe pas la carte : parmi les sommes en float sans halo, le
// premier qui lance kMatrixFillSubgroups sous-groupes, sans découpe de K d'abord, puis à la découpe la plus
// courte ; sinon celui qui en lance le plus. Les autres gardent leur ordre.
void matrix_fill_first(const MatrixShape& shape, std::vector<KernelChoice>& matrix);

// Tuiles de 16 canaux de sortie.
std::uint32_t matrix_tiles(std::uint32_t cout);
// Canaux d'entrée par étape : le plus grand de 64, 32, 16 qui divise cinp et tient en mémoire partagée.
std::uint32_t matrix_step_channels(std::uint32_t cinp, std::uint32_t subgroups, std::uint32_t tm,
                                   std::uint32_t np, std::uint32_t max_shared);
// Le pas que les tuiles à halo savent lire : 1 ou 2 dans chaque sens (net_conv_coopmat.glsl, HALO).
bool matrix_halo_stride(const Window& win);
// Pixels de la fenêtre d'un groupe à halo de rows lignes de sortie (matrix_halo_pixels).
std::uint32_t matrix_window_pixels(std::uint32_t rows, const Window& win);
// Variante à halo : le plus grand de 64, 32, 16 qui divise cinp et dont les deux fenêtres tiennent ; au plus
// kc_max s'il est posé (essai KIRARI_AB_VK_HALO_KC, Target::halo_kc_max).
std::uint32_t matrix_halo_step_channels(std::uint32_t cinp, std::uint32_t subgroups, std::uint32_t hpix,
                                        std::uint32_t max_shared, std::uint32_t kc_max = 0);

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
