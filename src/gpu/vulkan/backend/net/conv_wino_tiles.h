// The winograd_tiles variant of a 3 × 3 Conv with stride 1: the Winograd F(2×2, 3×3) of the cards without
// cooperative matrices (net_conv_wino.glsl) with WT neighbouring tiles per invocation instead of one, the
// register blocking of the CUDA kernels (kernels/conv/conv.cuh, Rows rows per warp): each weight read serves
// WT times, and the columns shared by two tiles are only read once. Same module as winograd (constant WT),
// same weight layout; each tile sums in the same order, the output is winograd's to the bit. Offered behind
// each winograd candidate, which only the autotuner picks. Internal to the lowering (net/lower_conv.cpp,
// net/lower.cpp).
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/program.h"

namespace kirari::gpu::vk::net::detail {

inline constexpr std::string_view kWinogradTiles = "winograd_tiles";             // float
inline constexpr std::string_view kWinogradTilesPacked = "winograd_tiles_f16p";  // packed fp16
// quads × WT at most: the sums of 16 × 4 × quads × WT floats fit in registers.
inline constexpr std::uint32_t kWinogradTilesMax = 4;
// WT offered, with one quad only: under lavapipe, one quad and WT 4 or two quads and WT 2 were three to five
// times slower than winograd (the sums spill out of the registers), one quad and WT 2 as fast or faster.
inline constexpr std::uint32_t kWinogradTilesProposed = 2;

// The winograd variant with the same computation ("winograd" or "winograd_f16p"), nothing for another
// variant.
std::optional<std::string_view> wino_tiles_base(std::string_view variant);

// Behind each winograd candidate {1, group} of out: {1, group, kWinogradTilesProposed}.
void add_wino_tiles_candidates(std::vector<KernelChoice>& out);

}  // namespace kirari::gpu::vk::net::detail
