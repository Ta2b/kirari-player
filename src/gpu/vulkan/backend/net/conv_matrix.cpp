// Settings and candidates of the coopmat variant; the contract is in conv_matrix.h.
#include "gpu/vulkan/backend/net/conv_matrix.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>

#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/weights.h"

namespace kirari::gpu::vk::net::detail {
namespace {

std::uint64_t pixels_of(const MatrixShape& s) {
  return static_cast<std::uint64_t>(s.result[2]) * static_cast<std::uint64_t>(s.result[3]);
}

std::uint32_t tiles_of(const MatrixShape& s) {
  return matrix_tiles(static_cast<std::uint32_t>(s.result[1]));
}

// Does the setting fit in the device? Dispatch groups within the limit in x, at most 16 sum tiles per
// subgroup (tm × channel tiles of the group), invocations of the group, shared memory without shared B.
bool fits(const Target& target, std::uint64_t pixels, std::uint32_t group_tiles, std::uint32_t subgroups,
          std::uint32_t tm) {
  const std::uint64_t block = static_cast<std::uint64_t>(subgroups) * tm * 16;
  return (pixels + block - 1) / block <= target.max_workgroup_count_x && tm * group_tiles <= 16 &&
         subgroups * matrix_subgroup(target) <= target.max_workgroup_invocations &&
         matrix_shared_bytes(subgroups, tm, 16, 0) <= target.max_shared_memory;
}

// 8 subgroups (256 invocations in wave32): the large images of RDNA4 and Ada. Third setting at 1: B of each
// step copied into shared memory once for the whole group, rather than read by each subgroup from the weight
// buffer. 16 subgroups and tm 8 at the end of the list: the larger shared memory of RDNA 4 allows them; the
// autotuner sets them aside (size, mismatching output) when the device cannot hold them.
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

// 2D tiles with halo (fifth setting at 1): Conv with stride 1 or 2 and several taps, B read from the buffer;
// at the end of the list, like the register epilogue, which only the autotuner picks.
void add_halo(const Target& target, const MatrixShape& shape, std::vector<KernelChoice>& out) {
  const std::optional<Window>& win = shape.window;
  if (!win || !matrix_halo_stride(*win) || win->kh * win->kw == 1) return;
  const auto height = static_cast<std::uint32_t>(shape.result[2]);
  const auto wide = static_cast<std::uint32_t>(shape.result[3]);
  const std::size_t count = out.size();
  for (std::size_t i = 0; i < count; ++i) {
    if (out[i].tuning.size() > 2) continue;  // shared B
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
    // Output channels split in two on the grid, which a small image fills better (tune/deduced.h,
    // small_halo_split).
    const std::uint32_t tiles = tiles_of(shape);
    if (tiles > 2 && tiles % 2 == 0) {
      c.tuning = {tm, subgroups, 0, 0, 1, 2};
      out.push_back(c);
    }
  }
}

// Register epilogue (fourth setting at 1, float sums): at the end of the list, only the autotuner picks them;
// without it, the first variant stays the one through shared memory.
void add_direct_epilogue(std::vector<KernelChoice>& out) {
  const std::size_t count = out.size();
  for (std::size_t i = 0; i < count; ++i) {
    if (out[i].variant != kMatrix) continue;  // float sums only
    KernelChoice c = out[i];
    c.tuning.resize(std::max<std::size_t>(c.tuning.size(), 4), 0);
    c.tuning[3] = 1;
    out.push_back(std::move(c));
  }
}

// Channels split on the grid (sixth setting: tiles of 16 channels per group): taller pixel tiles (tm) where
// all the channel tiles of a group would not fit; at the end of the list, for the autotuner only.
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

// Weights by 16 × 16 tiles (eighth setting at 1): each earlier candidate, once more, its reads of B in
// contiguous 512-byte blocks (in shared memory too, without bank conflicts) instead of 16 rows at stride Np.
// Same products, same output to the bit; only time tells them apart, hence the autotuner.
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

// K split (seventh setting): for small images, where the grid does not fill the device (the blocks of
// DistilDRBA and RIFE at 768 × 1280 go down to 12 × 20), each slice of the steps in its groups, then
// net_conv_reduce. Float or float16 sums, without halo or register epilogue, weights as a matrix; at the end
// of the list, only the autotuner picks it, against the direct kernel.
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
  // The weights in columns (trial) are already stored by tiles: their "_tb" twins would be the same.
  if (!target.weights_columns) add_tiled_b(matrix);
  add_k_split(target, shape, matrix);
  matrix_fill_first(shape, matrix);
  out.insert(out.end(), matrix.begin(), matrix.end());
}

void keep_float_sums(std::vector<KernelChoice>& matrix) {
  std::erase_if(matrix, [](const KernelChoice& c) { return c.variant == kMatrixAcc16; });
  // The tiles that float16 sums take on a large grid (tune/deduced.cpp, matrix_choice).
  for (const std::uint32_t subgroups : {8U, 4U}) {
    const std::vector<std::uint32_t> tile{4, subgroups, 0, 0, 1, 0, 1, 1};
    const auto halo = std::ranges::find(matrix, tile, &KernelChoice::tuning);
    if (halo == matrix.end()) continue;
    std::rotate(matrix.begin(), halo, std::next(halo));
    return;
  }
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
  // Float sums, like the first one: the strict gate keeps no others.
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
    // Both fill: the shortest split (one slice first, without a reduction pass); neither: the one that
    // launches the most.
    if (fills ? matrix_tuning(*it).split < matrix_tuning(*best).split : launched(*it) > launched(*best))
      best = it;
  }
  if (best == matrix.end() || launched(*best) <= launched(matrix.front())) return;
  std::rotate(matrix.begin(), best, std::next(best));
}

std::uint32_t matrix_subgroup(const Target& target) {
  if (target.subgroup_min != 0 && target.subgroup_min <= 32 && target.subgroup_max >= 32) return 32;
  return target.subgroup_size;
}

std::uint32_t matrix_tiles(std::uint32_t cout) {
  return (cout + 15) / 16;
}

// Fewer steps, fewer barriers: the largest pack first.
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
                                        std::uint32_t max_shared) {
  for (const std::uint32_t kc : {64U, 32U}) {
    if (cinp % kc == 0 && matrix_halo_shared_bytes(subgroups, kc, hpix) <= max_shared) return kc;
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
  out.push_back(split);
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
