// The cN_wino variant of a float16 Conv: 3 × 3 from C channels to C (16, 32, 48 or 64), stride 1, border 1,
// through vertical Winograd F(2,3) on cooperative matrices with float16 sums (net_conv_cn_wino_f16.comp, one
// module per width), the kernel of the bodies of SPAN (C64, and C48 of AnimeJaNai Performance) and ArtCNN
// (C32, C16), like nets/span/wino.cuh under CUDA. One variant per width, "c<C>_wino", named like its module:
// the autotuner cache and the artifacts thus keep the name c64_wino from before the generalization. Like the
// other float16 sums, its output is entitled to the tolerance of the reduced precision variants
// (tune/autotune.h, low_precision). At the end of the list: only the autotuner picks it. Internal to the
// lowering (net/lower_conv.cpp, net/lower.cpp). Under Target::wino_cn (set on NVIDIA, backend.cpp) come the
// width 96 (DistilDRBA's tail, eight ResConvs at 96 channels in vertical Winograd under CUDA,
// nets/drba/tail.cuh) and the float-sum forms ("c<C>_wino_f32", modules net_conv_c<C>_wino_f32): same float16
// products, sums and sum planes in float, without a fused gate. Not reduced precision for the gate: the
// strict gate of RIFE, DistilDRBA and TemporalFix keeps them, where it sets aside the float16 sums. But their
// transformed weights and their input transform round in float16 before the float sums, two roundings more
// than coopmat in float sums: their loss is announced (tune/autotune.h, announced_precision).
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

// The compiled widths (src/gpu/vulkan/backend/CMakeLists.txt, NAMED): float16 sums by default, then those of
// Target::wino_cn, in float16 sums (96) and in float sums (all).
inline constexpr std::array<std::uint32_t, 4> kWinoChannels{16, 32, 48, 64};
inline constexpr std::array<std::uint32_t, 1> kWinoRecipeChannels{96};
inline constexpr std::array<std::uint32_t, 5> kWinoFloatChannels{16, 32, 48, 64, 96};

// "c<C>_wino" ("c<C>_wino_f32" in float sums), the name of the variant, and "net_conv_c<C>_wino_f16"
// ("_f32"), that of its module.
std::string cn_wino_variant(std::uint32_t channels, bool float_sums = false);
std::string cn_wino_shader(std::uint32_t channels, bool float_sums = false);

// The width of a cN_wino variant, nothing for another variant; float_sums gives its form.
struct WinoForm {
  std::uint32_t channels = 0;
  bool float_sums = false;
  friend bool operator==(const WinoForm&, const WinoForm&) = default;
};
std::optional<WinoForm> cn_wino_form(std::string_view variant);
std::optional<std::uint32_t> cn_wino_channels(std::string_view variant);

// The output columns of a group (kernel constant TW): 16 for DistilDRBA's tail (96 channels in float16 sums),
// 32 otherwise. Its body at 1080p (120 × 68) only gave 136 groups at 32 columns; at 16, like the 16 × 2 pixel
// blocks of nets/drba/tail.cuh, 272: RTX 4070 Ti, single-instant bench, 26-28 → 24-25 µs per layer, 214 → 197
// µs for the eight.
std::uint32_t cn_wino_tile_width(std::uint32_t channels, bool float_sums = false);

// Shared memory that the kernel of C channels declares for pairs row pairs: the window (2 × pairs + 2 rows of
// TW + 2 pixels of C / 8 + 1 uvec4) or the four sum planes (pairs × TW pixels × C halves each, or floats in
// float sums), whichever is larger.
std::uint32_t cn_wino_shared_bytes(std::uint32_t channels, std::uint32_t pairs, bool float_sums = false);

// The width C if the variant suits the node, nothing otherwise. 16 × 16 × 16 tiles (with float16 sums for the
// float16 form), subgroups of 32, 3 × 3 Conv with stride 1, without dilation, border 1, single group, neither
// FP8 nor INT8, C input and output channels (before a fused DepthToSpace) taken from kWinoChannels (plus
// kWinoRecipeChannels, or kWinoFloatChannels in float sums, under Target::wino_cn), float16 input in Nhwc16,
// constant weights.
std::optional<std::uint32_t> cn_wino_eligible(const lower::Graph& graph, const lower::Node& node,
                                              const Target& target, bool float_sums = false);

// The candidates, added to out: tuning {row pairs, output channel parts}; the float-sum forms after the
// float16-sum ones, under Target::wino_cn only. Where each float16 sum of a tile takes a 32-bit register
// (Target::matrix_f16_sums_wide, RDNA 3), no more than two tiles of 16 output channels per subgroup: at three
// and four (48 and 64 channels in one part), ACO spills 211 and 1,116 VGPRs on gfx1152 (fused gate, Mesa
// 25.2.8, null RADV device).
void add_cn_wino_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                            std::vector<KernelChoice>& out);

// SPAN's end-of-block gate that the node can compute in its epilogue (the kGate mode of the CUDA kernels,
// nets/span/native.cuh): the only reader of its output v, a 1 × 1 Conv from C channels to C with a gate
// (Epilogue::gate, output = activation(W1·v + b1) × (v + r)), without PRelu or DepthToSpace; v is neither a
// graph output nor stored in another tensor. The node itself: neither residual, nor gate, nor DepthToSpace.
// Nothing otherwise.
std::optional<std::size_t> cn_wino_gate(const lower::Graph& graph, std::size_t node,
                                        std::span<const lower::Alias> aliases);

// Transformed weights, in float16: for each tap column dx and each point p (g0, (g0 + g1 + g2) / 2, (g0 − g1
// + g2) / 2, g2, gi the tap of row i), the C × C matrix (input channel, output channel) stored in 16 × 16
// tiles: [dx × 4 + p][input / 16][output / 16][16][16], each tile in rows (input, output), or in columns
// (output, input) with columns (B_COLS, trial --vk-weights-columns). C: w.dims[0], equal to w.dims[1].
std::vector<std::byte> cn_wino_weights(const lower::Tensor& w, bool columns = false);

}  // namespace kirari::gpu::vk::net::detail
