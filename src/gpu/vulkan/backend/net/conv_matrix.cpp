#include "gpu/vulkan/backend/net/conv_matrix.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>

#include "gpu/vulkan/backend/net/conv_int8.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/weights.h"

namespace kirari::gpu::vk::net::detail {
namespace {

constexpr std::uint32_t kMaxGroups = 65535;

std::uint64_t pixels_of(const MatrixShape& s) {
  return static_cast<std::uint64_t>(s.result[2]) * static_cast<std::uint64_t>(s.result[3]);
}

std::uint32_t tiles_of(const MatrixShape& s) {
  return matrix_tiles(static_cast<std::uint32_t>(s.result[1]));
}

// Le réglage tient-il dans l'appareil ? Groupes du dispatch dans la limite en x, au plus 16 tuiles de sommes
// par sous-groupe (tm × tuiles de canaux du groupe), invocations du groupe, mémoire partagée sans B partagée.
bool fits(const Target& target, std::uint64_t pixels, std::uint32_t group_tiles, std::uint32_t subgroups,
          std::uint32_t tm) {
  const std::uint64_t block = static_cast<std::uint64_t>(subgroups) * tm * 16;
  return (pixels + block - 1) / block <= target.max_workgroup_count_x && tm * group_tiles <= 16 &&
         subgroups * matrix_subgroup(target) <= target.max_workgroup_invocations &&
         matrix_shared_bytes(subgroups, tm, 16, 0) <= target.max_shared_memory;
}

// 8 sous-groupes (256 invocations en wave32) : les grandes images des RDNA4 et des Ada. Troisième réglage à
// 1 : B de chaque étape copiée en mémoire partagée une fois pour tout le groupe, plutôt que lue par chaque
// sous-groupe dans le tampon des poids. 16 sous-groupes et tm 8 en fin de liste : la mémoire partagée plus
// grande des RDNA 4 les permet ; l'autotuner les écarte (taille, sortie discordante) quand l'appareil ne les
// tient pas.
void add_base(const Target& target, const MatrixShape& shape, std::vector<KernelChoice>& out) {
  const std::uint32_t tiles = tiles_of(shape);
  for (const std::uint32_t subgroups : {4U, 2U, 8U, 16U}) {
    for (const std::uint32_t tm : {2U, 1U, 4U, 8U}) {
      if (!fits(target, pixels_of(shape), tiles, subgroups, tm)) continue;
      out.push_back({.variant = std::string(kMatrix), .tuning = {tm, subgroups}});
      if (tm == 2 && matrix_shared_bytes(subgroups, tm, 16, tiles * 16) <= target.max_shared_memory)
        out.push_back({.variant = std::string(kMatrix), .tuning = {tm, subgroups, 1}});
      if (target.matrix_f16_acc)
        out.push_back({.variant = std::string(kMatrixAcc16), .tuning = {tm, subgroups}});
    }
  }
}

// Tuiles 2D avec halo (cinquième réglage à 1) : Conv de pas 1 ou 2 à plusieurs prises, B lue dans le
// tampon ; en fin de liste, comme l'épilogue en registres, que l'autotuner seul retient.
void add_halo(const Target& target, const MatrixShape& shape, std::vector<KernelChoice>& out) {
  const std::optional<Window>& win = shape.window;
  if (!win || !matrix_halo_stride(*win) || win->kh * win->kw == 1) return;
  const auto height = static_cast<std::uint32_t>(shape.result[2]);
  const auto wide = static_cast<std::uint32_t>(shape.result[3]);
  const std::size_t count = out.size();
  for (std::size_t i = 0; i < count; ++i) {
    if (out[i].tuning.size() > 2) continue;  // B partagée
    const std::uint32_t tm = out[i].tuning[0];
    const std::uint32_t subgroups = out[i].tuning[1];
    const std::uint32_t hpix = matrix_window_pixels(subgroups * tm, *win);
    if ((wide + 15) / 16 > target.max_workgroup_count_x ||
        (height + (subgroups * tm) - 1) / (subgroups * tm) > kMaxGroups ||
        matrix_halo_shared_bytes(subgroups, 16, hpix) > target.max_shared_memory) {
      continue;
    }
    KernelChoice c = out[i];
    c.tuning = {tm, subgroups, 0, 0, 1};
    out.push_back(c);
    // Canaux de sortie en deux sur la grille, qu'une petite image remplit mieux (tune/deduced.h,
    // small_halo_split).
    const std::uint32_t tiles = tiles_of(shape);
    if (tiles > 2 && tiles % 2 == 0) {
      c.tuning = {tm, subgroups, 0, 0, 1, 2};
      out.push_back(c);
    }
  }
}

// Épilogue en registres (quatrième réglage à 1, sommes en float) : en fin de liste, l'autotuner seul les
// retient ; sans lui, la première variante reste celle par la mémoire partagée.
void add_direct_epilogue(std::vector<KernelChoice>& out) {
  const std::size_t count = out.size();
  for (std::size_t i = 0; i < count; ++i) {
    if (out[i].variant != kMatrix) continue;  // sommes en float seulement
    KernelChoice c = out[i];
    c.tuning.resize(std::max<std::size_t>(c.tuning.size(), 4), 0);
    c.tuning[3] = 1;
    out.push_back(std::move(c));
  }
}

// Canaux découpés sur la grille (sixième réglage : tuiles de 16 canaux par groupe, V1) : des tuiles de pixels
// plus hautes (tm) là où toutes les tuiles de canaux d'un groupe ne tiendraient pas ; en fin de liste, pour
// l'autotuner seul.
void add_channel_split(const Target& target, const MatrixShape& shape, std::vector<KernelChoice>& out) {
  const std::uint32_t tiles = tiles_of(shape);
  for (const std::uint32_t ntg : {2U, 4U, 8U}) {
    if (ntg >= tiles || tiles % ntg != 0) continue;
    const std::uint64_t z = static_cast<std::uint64_t>(shape.result[0]) * (tiles / ntg);
    if (z > kMaxGroups) continue;
    for (const std::uint32_t subgroups : {2U, 4U, 8U}) {
      for (const std::uint32_t tm : {2U, 4U, 8U}) {
        if (!fits(target, pixels_of(shape), ntg, subgroups, tm)) continue;
        out.push_back({.variant = std::string(kMatrix), .tuning = {tm, subgroups, 0, 0, 0, ntg}});
      }
    }
  }
}

// Poids par tuiles de 16 × 16 (huitième réglage à 1) : chaque candidat d'avant, une fois de plus, ses
// lectures de B en blocs de 512 octets contigus (en mémoire partagée aussi, sans conflit de bancs) au lieu de
// 16 lignes au pas Np. Mêmes produits, même sortie au bit près ; seul le temps les départage, d'où
// l'autotuner.
void add_tiled_b(std::vector<KernelChoice>& out) {
  const std::size_t count = out.size();
  for (std::size_t i = 0; i < count; ++i) {
    KernelChoice c = out[i];
    c.tuning.resize(8, 0);
    c.tuning[6] = 1;
    c.tuning[7] = 1;
    out.push_back(std::move(c));
  }
}

// Découpe de K (septième réglage) : pour les petites images, où la grille ne remplit pas l'appareil (les
// blocs de DistilDRBA et de RIFE à 768 × 1280 descendent à 12 × 20), chaque tranche des étapes dans ses
// groupes, puis net_conv_reduce. Sommes en float ou en float16, sans halo ni épilogue en registres, poids en
// matrice ; en fin de liste, l'autotuner seul la retient, contre le noyau direct.
void add_k_split(const Target& target, const MatrixShape& shape, std::vector<KernelChoice>& out) {
  const std::optional<Window>& win = shape.window;
  if (!win || pixels_of(shape) > kMatrixSplitMaxPixels) return;
  const std::uint32_t tiles = tiles_of(shape);
  for (const std::uint32_t subgroups : {4U, 2U}) {
    for (const std::uint32_t tm : {1U, 2U}) {
      if (!fits(target, pixels_of(shape), tiles, subgroups, tm)) continue;
      const std::uint32_t steps =
          win->kh * win->kw * shape.cinp /
          matrix_step_channels(shape.cinp, subgroups, tm, 0, target.max_shared_memory);
      for (const std::uint32_t split : {2U, 4U, 8U}) {
        if (split > steps || static_cast<std::uint64_t>(shape.result[0]) * tiles * split > kMaxGroups)
          continue;
        out.push_back({.variant = std::string(kMatrix), .tuning = {tm, subgroups, 0, 0, 0, 0, split}});
        if (target.matrix_f16_acc && subgroups == 4)
          out.push_back({.variant = std::string(kMatrixAcc16), .tuning = {tm, subgroups, 0, 0, 0, 0, split}});
      }
    }
  }
}

}  // namespace

MatrixTuning matrix_tuning(const KernelChoice& choice) {
  const auto at = [&choice](std::size_t i) { return choice.tuning.size() > i ? choice.tuning[i] : 0U; };
  return {.tm = at(0),
          .subgroups = at(1),
          .shared_b = at(2),
          .direct = at(3),
          .halo = at(4),
          .ntg = at(5),
          .split = std::max(1U, at(6)),
          .tiled_b = at(7)};
}

void add_matrix_candidates(const Target& target, const MatrixShape& shape, std::vector<KernelChoice>& out) {
  std::vector<KernelChoice> matrix;
  add_base(target, shape, matrix);
  add_halo(target, shape, matrix);
  if (shape.direct_epilogue) add_direct_epilogue(matrix);
  add_channel_split(target, shape, matrix);
  // Les poids en colonnes (essai) sont déjà rangés par tuiles : leurs jumeaux « _tb » seraient les mêmes.
  if (!target.weights_columns) add_tiled_b(matrix);
  add_k_split(target, shape, matrix);
  matrix_fill_first(shape, matrix);
  out.insert(out.end(), matrix.begin(), matrix.end());
}

std::uint64_t matrix_subgroups_launched(const MatrixShape& shape, const MatrixTuning& t) {
  const std::uint32_t tiles = tiles_of(shape);
  const std::uint64_t block = static_cast<std::uint64_t>(std::max(1U, t.subgroups)) * std::max(1U, t.tm) * 16;
  const std::uint64_t x = (pixels_of(shape) + block - 1) / block;
  const std::uint64_t channel_groups = t.ntg == 0 ? 1 : (tiles + t.ntg - 1) / t.ntg;
  const auto images = static_cast<std::uint64_t>(std::max<std::int64_t>(1, shape.result[0]));
  return x * images * channel_groups * t.split * std::max(1U, t.subgroups);
}

void matrix_fill_first(const MatrixShape& shape, std::vector<KernelChoice>& matrix) {
  if (matrix.empty()) return;
  const auto launched = [&shape](const KernelChoice& c) {
    return matrix_subgroups_launched(shape, matrix_tuning(c));
  };
  if (launched(matrix.front()) >= kMatrixFillSubgroups) return;
  // Sommes en float, comme le premier : la porte stricte (RIFE, DistilDRBA) n'en garde pas d'autres.
  const auto eligible = [](const KernelChoice& c) {
    return c.variant == kMatrix && matrix_tuning(c).halo == 0;
  };
  auto best = matrix.end();
  for (auto it = matrix.begin(); it != matrix.end(); ++it) {
    if (!eligible(*it)) continue;
    if (best == matrix.end()) {
      best = it;
      continue;
    }
    const bool fills = launched(*it) >= kMatrixFillSubgroups;
    const bool best_fills = launched(*best) >= kMatrixFillSubgroups;
    if (fills != best_fills) {
      if (fills) best = it;
      continue;
    }
    // Les deux remplissent : la découpe la plus courte (une tranche d'abord, sans passe de réduction) ;
    // aucun : celui qui lance le plus.
    if (fills ? matrix_tuning(*it).split < matrix_tuning(*best).split : launched(*it) > launched(*best))
      best = it;
  }
  if (best == matrix.end() || launched(*best) <= launched(matrix.front())) return;
  std::rotate(matrix.begin(), best, std::next(best));
}

std::uint32_t matrix_tiles(std::uint32_t cout) {
  return (cout + 15) / 16;
}

// Moins d'étapes, moins de barrières : le plus grand paquet d'abord.
std::uint32_t matrix_step_channels(std::uint32_t cinp, std::uint32_t subgroups, std::uint32_t tm,
                                   std::uint32_t np, std::uint32_t max_shared) {
  for (const std::uint32_t kc : {64U, 32U}) {
    if (cinp % kc == 0 && matrix_shared_bytes(subgroups, tm, kc, np) <= max_shared) return kc;
  }
  return 16;
}

bool matrix_halo_stride(const Window& win) {
  return (win.sh == 1 || win.sh == 2) && (win.sw == 1 || win.sw == 2);
}

std::uint32_t matrix_window_pixels(std::uint32_t rows, const Window& win) {
  return matrix_halo_pixels(rows, win.kh, win.kw, win.dh, win.dw, win.sh, win.sw);
}

std::uint32_t matrix_halo_step_channels(std::uint32_t cinp, std::uint32_t subgroups, std::uint32_t hpix,
                                        const Target& target) {
  for (const std::uint32_t kc : {64U, 32U}) {
    if (target.halo_kc_max != 0 && kc > target.halo_kc_max) continue;
    if (cinp % kc == 0 && matrix_halo_shared_bytes(subgroups, kc, hpix) <= target.max_shared_memory)
      return kc;
  }
  return 16;
}

bool matrix_split_fits(const MatrixTuning& t, std::uint32_t steps) {
  return t.split >= 1 && t.split <= kMatrixMaxSplit &&
         (t.split == 1 || (t.halo == 0 && t.direct == 0 && t.split <= steps));
}

std::vector<std::uint32_t> matrix_reduce_constants(std::span<const std::uint32_t> conv,
                                                   const lower::Epilogue& e, std::uint32_t split) {
  std::vector<std::uint32_t> out(conv.begin(), conv.begin() + 30);
  out.insert(out.end(), {1U, 256U, 1U});
  for (const std::uint32_t c : space_constants(e)) out.push_back(c);
  out.insert(out.end(), {0U, 0U, split});
  return out;
}

std::vector<std::byte> matrix_b_blob(const lower::Tensor& w, std::uint32_t cin_padded,
                                     std::uint32_t cout_padded, bool tiled, const Target& target) {
  if (target.weights_columns) return matrix_weights_columns(w, cin_padded, cout_padded);
  return tiled ? matrix_weights_tiled(w, cin_padded, cout_padded)
               : matrix_weights(w, cin_padded, cout_padded);
}

void add_b_columns(std::vector<std::uint32_t>& constants, const Target& target) {
  if (target.weights_columns) constants.push_back(1);
}

std::string_view matrix_shader(bool acc16, bool tiled_b) {
  if (tiled_b) return acc16 ? "net_conv_coopmat_tb_acc16" : "net_conv_coopmat_tb_f16";
  return acc16 ? "net_conv_coopmat_acc16" : "net_conv_coopmat_f16";
}

}  // namespace kirari::gpu::vk::net::detail
