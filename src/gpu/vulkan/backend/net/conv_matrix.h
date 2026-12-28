// Settings and candidates of the coopmat variant of a float16 Conv (net_conv_coopmat.glsl, 16 × 16 × 16
// tiles): tuning {tm, subgroups, shared B, register epilogue, halo, channel tiles per group, K slices,
// weights by tiles}, the absent ones at 0 (one K slice). The node's eligibility and the emission stay in
// net/lower_conv.cpp; here, what only depends on the shapes and the device. Internal to the lowering.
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
inline constexpr std::string_view kMatrixAcc16 = "coopmat_acc16";  // sums in float16
inline constexpr std::uint32_t kMatrixMaxSplit = 8;                // K slices at most
// K split offered up to here: beyond that, the grid fills the device without it.
inline constexpr std::uint64_t kMatrixSplitMaxPixels = 256ULL * 256ULL;
// Subgroups that a dispatch must launch to occupy a card: 768, like the 192 blocks of 4 warps of the native
// kernel on the same layer, about 13 per SM of an RTX 4070 Ti (60 SMs). Deduced, not measured: block 0 of
// RIFE 4.25 (192 channels at 34 × 60) only launches 128 at the first setting, and spends 0.10 to 0.27 ms per
// layer there against 0.018 ms natively (per-dispatch profile, RTX 4070 Ti); the 64 channels at 136 × 240 of
// its block 3 launch 1,020 and keep their setting.
inline constexpr std::uint64_t kMatrixFillSubgroups = 768;

struct MatrixTuning {
  std::uint32_t tm = 0;
  std::uint32_t subgroups = 0;
  std::uint32_t shared_b = 0;  // 1: B of the step in shared memory
  std::uint32_t direct = 0;    // 1: register epilogue (DIRECT_EPI)
  std::uint32_t halo = 0;      // 1: 2D tiles with halo
  std::uint32_t ntg = 0;       // tiles of 16 output channels per group, 0: all
  std::uint32_t split = 1;     // K slices (SPLIT), 1: none
  std::uint32_t tiled_b = 0;   // 1: weights by 16 × 16 tiles (matrix_weights_tiled, "_tb" modules)
};
MatrixTuning matrix_tuning(const KernelChoice& choice);

// What the candidates read of a Conv that the variant can compute.
struct MatrixShape {
  lower::Dims result;            // computed shape, before the fused DepthToSpace
  std::uint32_t cinp = 16;       // input channels stored in Nhwc16, multiple of 16
  std::optional<Window> window;  // absent: neither halo nor K split
  bool direct_epilogue = false;  // the register epilogue suits (direct_epilogue_eligible)
};

// The variant's candidates, in order: float sums, shared B, float16 sums; halo tiles; register epilogue;
// channels split on the grid; the same with weights by tiles; K split. All behind the first one, which only
// the autotuner decides between. With Target::weights_columns, no twins with weights by tiles: each candidate
// already reads its weights by tiles, in columns. The first one is the deduced choice (tune/deduced.h): on a
// small grid where it does not launch kMatrixFillSubgroups subgroups, the one that launches them goes first
// (matrix_fill_first).
void add_matrix_candidates(const Target& target, const MatrixShape& shape, std::vector<KernelChoice>& out);

// Two layers joined in one (lower::kConvRim) are the last of their network: the float16 sums, which cost its
// image more than the rest of its layers together, leave the list, and the float sums of the same halo tiles
// go first.
void keep_float_sums(std::vector<KernelChoice>& matrix);

// Subgroup size of the cooperative matrices: 32 required when the device allows it (the WMMA of RDNA in
// wave32, like llama.cpp; the AMD driver advertises 64 by default), otherwise the driver's.
std::uint32_t matrix_subgroup(const Target& target);

// Subgroups that a setting without halo launches: pixel tiles × images × channel groups × K slices, times the
// subgroups of a group (the grid of net_conv_coopmat.glsl).
std::uint64_t matrix_subgroups_launched(const MatrixShape& shape, const MatrixTuning& t);

// The candidate in front when the first does not occupy the card: among the float sums without halo, the
// first that launches kMatrixFillSubgroups subgroups, without K split first, then with the shortest split;
// otherwise the one that launches the most. The others keep their order.
void matrix_fill_first(const MatrixShape& shape, std::vector<KernelChoice>& matrix);

// Tiles of 16 output channels.
std::uint32_t matrix_tiles(std::uint32_t cout);
// Input channels per step: the largest of 64, 32, 16 that divides cinp and fits in shared memory.
std::uint32_t matrix_step_channels(std::uint32_t cinp, std::uint32_t subgroups, std::uint32_t tm,
                                   std::uint32_t np, std::uint32_t max_shared);
// The stride that halo tiles can read: 1 or 2 in each direction (net_conv_coopmat.glsl, HALO).
bool matrix_halo_stride(const Window& win);
// Pixels of the window of a halo group of rows output rows (matrix_halo_pixels).
std::uint32_t matrix_window_pixels(std::uint32_t rows, const Window& win);
// Halo variant: the largest of 64, 32, 16 that divides cinp and whose two windows fit.
std::uint32_t matrix_halo_step_channels(std::uint32_t cinp, std::uint32_t subgroups, std::uint32_t hpix,
                                        std::uint32_t max_shared);

// Does the K split fit? At most kMatrixMaxSplit slices, at least one step per slice, without halo or register
// epilogue.
bool matrix_split_fits(const MatrixTuning& t, std::uint32_t steps);

// Constants of net_conv_reduce after a split coopmat Conv: the first 30 of the Conv, then those of the direct
// Conv (quads, group of 256, one pixel, DepthToSpace, slices).
std::vector<std::uint32_t> matrix_reduce_constants(std::span<const std::uint32_t> conv,
                                                   const lower::Epilogue& e, std::uint32_t split);

// The kernel's module: net_conv_coopmat_f16 or _acc16, "_tb" with weights by tiles.
std::string_view matrix_shader(bool acc16, bool tiled_b);

// The B matrix of a float16 Conv (net/weights.h): in columns with Target::weights_columns, otherwise by tiles
// (tiled) or in rows.
std::vector<std::byte> matrix_b_blob(const lower::Tensor& w, std::uint32_t cin_padded,
                                     std::uint32_t cout_padded, bool tiled, const Target& target);
// B_COLS, the constant that follows the last ones of coopmat and cN_wino, added only with
// Target::weights_columns: without the trial, the earlier program stays the same.
void add_b_columns(std::vector<std::uint32_t>& constants, const Target& target);

}  // namespace kirari::gpu::vk::net::detail
