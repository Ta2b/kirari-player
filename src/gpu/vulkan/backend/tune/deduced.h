// The deduced choice of a layer that neither the cache nor a table knows: nothing is measured, the rule comes
// from what we know of the family. Deduced, not measured. On a card with cooperative matrices, the first
// matrix candidate, already first (Target::matrix_first), and on a small grid the one that fills the card
// (net/conv_matrix.h, matrix_fill_first). Without matrices, the tiled conv first, which reads its input by
// sixteen channels: from 32 on, 1 × 1 included (64 on a small grid, up to 32 × 32 pixels), and 16 where the
// layer has 32 outputs, or 16 on NVIDIA's driver. Then, depending on the grid size: the direct kernel in
// packed fp16 with four pixels per invocation on a large one (64 channels and more), with one on a medium
// one, Winograd in packed fp16 on a small one; in float sums, the direct kernel with four quads outside small
// grids. Our F(2×2) Winograd with one quad per invocation is not ncnn's, in GEMM: it loses 1.7 to 4 times
// outside small grids (tune/deduced.cpp). The choice then goes through the check against the direct kernel
// and the end-to-end gate, which send a layer too far from the reference back to float sums. The lowering
// recipes (Target::wino_cn, tile_weights; docs/engines.md) replace a table's rank or the deduced choice with
// their variant, to measure it against the table without a table campaign: deduced too, judged by the same
// check and the same gate.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net {

// The deduced candidate among those of the layer (in their order: the matrix variants', or the direct
// kernel's, first); never empty if candidates is not. pixels: those of the output, batch included (0:
// unknown, the small grid rule); channels: the input channels of a group (0: unknown, or a 1 × 1); outputs:
// the output channels of the Conv, before a fused DepthToSpace (0: unknown); pointwise_channels: those of a 1
// × 1, which only the tiled conv counts; stride: the largest stride of the Conv (1: stride 1, or unknown);
// spread: the output pixels that a pixel of the Conv fills (a fused DepthToSpace; 1: none), which the tiled
// conv computes at once.
const KernelChoice& deduced_choice(const Target& target, std::span<const KernelChoice> candidates,
                                   std::uint64_t pixels = 0, std::uint32_t channels = 0,
                                   std::uint32_t outputs = 0, std::uint32_t pointwise_channels = 0,
                                   std::uint32_t stride = 1, std::uint32_t spread = 1);

// Matrices on a small grid (at most detail::kMatrixSplitMaxPixels output pixels), 128 input channels at least
// and at most 2^18 pixels × channels: the coopmat with halo tiles, channels split in two on the grid, if it
// is a candidate; nullptr otherwise. It goes ahead of the family's table (tune/autotune.cpp).
const KernelChoice* small_halo_split(const Target& target, std::span<const KernelChoice> candidates,
                                     std::uint64_t pixels, std::uint32_t channels);

// Matrices from 2^14 to 2^18 output pixels, 16 input channels at least: the coopmat with halo tiles of two M
// tiles on four subgroups, weights by tiles, float sums, if it is a candidate; nullptr otherwise. Under the
// strict gate, it goes ahead of the tables (tune/autotune.cpp).
const KernelChoice* halo_tile(const Target& target, std::span<const KernelChoice> candidates,
                              std::uint64_t pixels, std::uint32_t channels);

// Matrices, stride-2 Conv with fewer than 2^14 output pixels and 48 input channels at least: the coopmat with
// halo tiles of one M tile on four subgroups, channels split on the grid if it can, if it is a candidate;
// nullptr otherwise. It goes ahead of the family's table (tune/autotune.cpp), recorded before the halo tiles
// could read stride 2. The rules of the stride-1 halo tiles (small_halo_split, halo_tile) do not apply there.
const KernelChoice* strided_halo(const Target& target, std::span<const KernelChoice> candidates,
                                 std::uint64_t pixels, std::uint32_t channels);

// The candidates to time on the card itself against the choice of the table or of the rule, at the first
// opening (Autotuner::duel): the kernels that no table has measured, each in its first settings; none without
// one. products: those of a pass of the layer, a small one is not worth a duel. strict: the strict gate,
// which a Winograd rounded in float16 would make fail on the whole piece (lowering_recipe_target).
// Target::lane_wino: Winograd with one tile per lane (net/conv_lane_wino.h); Target::resident: the weights
// kept in registers (net/conv_resident.h), both in float sums if they are offered; Target::matrix_wino:
// Winograd on cooperative matrices (net/conv_matrix_wino.h); Target::matrix_window: a window of the input per
// group on them (net/conv_window.h); Target::matrix_resident: weights kept in
// registers on matrices, by Winograd and directly (net/conv_resident_matrix.h); Target::matrix_m8: products
// of eight rows (net/conv_m8.h); Target::relay: the 3 × 3 and the end of SPAN's blocks with their weights in
// registers (net/conv_relay.h), in float16 sums.
std::vector<KernelChoice> challengers(const Target& target, std::span<const KernelChoice> candidates,
                                      std::uint64_t products, bool strict);

// A vertical Winograd cN_wino variant ("c64_wino", "c96_wino_f32"…).
bool cn_wino_choice(const KernelChoice& choice);

// What a lowering recipe takes in place of chosen, among the candidates; chosen without a recipe or without a
// replacement. An input in planes: its kernel (net/conv_planes.h). An enlarged image: its own too
// (net/conv_window.h). Target::wino_cn: the first cN_wino of the
// layer (its usually fastest settings first; on a large grid, one row pair and four channel parts). The
// float16-sum forms are taken on every grid; the float-sum forms on a large grid (more than
// detail::kMatrixSplitMaxPixels output pixels) only when the deduced choice is not a halo tile and the layer
// has other than 64 channels. Target::tile_weights: the twin of a coopmat with weights by tiles (same
// settings, the eighth at 1).
const KernelChoice& recipe_choice(const Target& target, const KernelChoice& chosen,
                                  std::span<const KernelChoice> candidates, std::uint64_t pixels = 0);

// The ranks of a table, each preceded by what the recipe takes in its place (without duplicates): a
// replacement that does not agree leaves the original rank.
std::vector<KernelChoice> with_recipes(const Target& target, std::span<const KernelChoice> ranks,
                                       std::span<const KernelChoice> candidates);

}  // namespace kirari::gpu::vk::net
