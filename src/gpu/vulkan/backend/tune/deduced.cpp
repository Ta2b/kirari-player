// The deduced choice of a layer without measurement or table (tune/deduced.h).
#include "gpu/vulkan/backend/tune/deduced.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/net/conv_held_stride.h"
#include "gpu/vulkan/backend/net/conv_held_sums.h"
#include "gpu/vulkan/backend/net/conv_held_wino.h"
#include "gpu/vulkan/backend/net/conv_lane_wino.h"
#include "gpu/vulkan/backend/net/conv_m8.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/conv_matrix_wino.h"
#include "gpu/vulkan/backend/net/conv_planes.h"
#include "gpu/vulkan/backend/net/conv_relay.h"
#include "gpu/vulkan/backend/net/conv_resident.h"
#include "gpu/vulkan/backend/net/conv_resident_matrix.h"
#include "gpu/vulkan/backend/net/conv_resident_wino.h"
#include "gpu/vulkan/backend/net/conv_window.h"
#include "gpu/vulkan/backend/net/mat_mul_matrix.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/presets.h"

namespace kirari::gpu::vk::net {

namespace {

// Without matrices: output pixels (batch included) and input channels beyond which the direct kernel takes
// four pixels per invocation, and pixels below which Winograd goes before the direct kernel.
constexpr std::uint64_t kDirectFourPixelsMin = 512ULL * 512ULL;
constexpr std::uint32_t kDirectFourPixelsMinChannels = 64;
constexpr std::uint64_t kWinogradMaxPixels = 128ULL * 128ULL;
// Tiled Conv: a step reads sixteen input channels of a tap (net_conv.glsl, KC), so that they count by
// sixteens. Thirty-two at least (64 up to kTiledSplitMaxPixels pixels, the only ones measured), or sixteen
// where the layer computes kTiledNarrowMinOutputs channels at least.
constexpr std::uint32_t kTiledStepChannels = 16;
constexpr std::uint32_t kTiledMinChannels = 32;
constexpr std::uint32_t kTiledSmallMinChannels = 64;
constexpr std::uint32_t kTiledNarrowMinOutputs = 32;
// The grids of its settings, in pixels: K slices up to the first, sixteen quads beyond the second for
// kTiledWideMinOutputs channels at least. On NVIDIA's driver, two packs beyond kPacksMinPixels.
constexpr std::uint64_t kTiledSplitMaxPixels = 32ULL * 32ULL;
constexpr std::uint64_t kTiledMidMaxPixels = 240ULL * 136ULL;
constexpr std::uint32_t kTiledWideMinOutputs = 48;
constexpr std::uint64_t kPacksMinPixels = 64ULL * 64ULL;
constexpr std::uint64_t kPacksLargeMinPixels = 512ULL * 512ULL;
// Less than one quad of output channels (TemporalFix's confidence, 32 → 1): neither tiles, which compute at
// least 16, nor four pixels per invocation for the direct kernel in float sums.
constexpr std::uint32_t kOneQuadOutputs = 4;
constexpr std::uint32_t kMatrixSmallMinChannels = 64;
constexpr std::uint32_t kHaloSplitMinChannels = 128;
// At most 128 channels at 60 × 34: 192 channels at 60 × 34 (RIFE 4.25, block 0 at 1080p) lose there, 0.512 →
// 0.650 ms for nine layers in playback; 192 at 30 × 17 and 128 at 60 × 34 gain there.
constexpr std::uint64_t kHaloSplitMaxElements = std::uint64_t{1} << 18;
constexpr std::uint32_t kMatrixBigMinChannels = 16;
constexpr std::uint64_t kHaloTileMinPixels = std::uint64_t{1} << 14;
constexpr std::uint64_t kHaloTileMaxPixels = std::uint64_t{1} << 18;
constexpr std::uint32_t kStridedHaloMinChannels = 48;

const KernelChoice* find(std::span<const KernelChoice> candidates, std::string_view variant,
                         std::span<const std::uint32_t> tuning) {
  const auto it = std::ranges::find_if(candidates, [&](const KernelChoice& c) {
    return c.variant == variant && std::ranges::equal(c.tuning, tuning);
  });
  return it == candidates.end() ? nullptr : &*it;
}

// The candidate with weights by tiles of a halo setting. Under Target::weights_columns, whose weights are
// already by tiles, it is offered without its last three elements (net/conv_matrix.cpp,
// add_matrix_candidates).
const KernelChoice* find_tiled(const Target& target, std::span<const KernelChoice> candidates,
                               std::string_view variant, const std::array<std::uint32_t, 8>& tuning) {
  return find(candidates, variant, std::span(tuning).first(target.weights_columns ? 5 : 8));
}

}  // namespace

const KernelChoice* small_halo_split(const Target& target, std::span<const KernelChoice> candidates,
                                     std::uint64_t pixels, std::uint32_t channels) {
  if (!target.matrix_units || pixels == 0 || pixels > detail::kMatrixSplitMaxPixels ||
      channels < kHaloSplitMinChannels || pixels * channels > kHaloSplitMaxElements)
    return nullptr;
  return find(candidates, "coopmat", std::array<std::uint32_t, 6>{1, 4, 0, 0, 1, 2});
}

// Eight rows of 16 pixels per group, the window of KC channels copied once for the nine taps: the 2D tiles of
// the common CUDA convolutions (conv_kernel, 32 × 8 pixels). RIFE 4.25 at 1080p, RTX 4070 Ti, with matrices,
// variant forced in the network, one profiled pass per variant: 3 × 3 64 → 64 at 136 × 240 (block 3) 65 → 44
// µs, 32 → 32 at 272 × 480 (block 4) 49 → 40 µs, 4.214 → 3.995 ms per frame (4.22 lite 4.190 → 4.001); the
// other halo tiles, from 42 to 80 µs. Beyond 2^18 pixels, the large grid rule stays: TemporalFix (batches of
// 6 at 272 × 480 and 544 × 960) lost 1.7 % there at full size (12.594 → 12.814 ms) and 2.6 % at half size,
// its 3 × 3 with 32 channels from 0.934 to 1.035 ms.
const KernelChoice* halo_tile(const Target& target, std::span<const KernelChoice> candidates,
                              std::uint64_t pixels, std::uint32_t channels) {
  if (!target.matrix_units || pixels < kHaloTileMinPixels || pixels > kHaloTileMaxPixels ||
      channels < kMatrixBigMinChannels)
    return nullptr;
  return find_tiled(target, candidates, "coopmat", {2, 4, 0, 0, 1, 0, 1, 1});
}

// The block heads of RIFE and DistilDRBA (3 × 3 with stride 2): the input tile and its halo once per channel
// pack, like the CUDA kernels (gpu/nvidia/kernels/conv/conv.cuh, four warps on four rows), rather than one
// copy of A per tap. At 1080p, RTX 4070 Ti, per-dispatch profile, in the network, earlier choice against halo
// tiles (µs): RIFE 4.25, 64 → 128 at 34 × 60, 31.7 → 12.3, and 48 → 96 at 68 × 120, 30.7 → 19.5; DistilDRBA,
// from 48 to 109 input channels up to 68 × 120, 16.4 → 8.2, 18.4 → 12.3, 30.4 → 22.4, 29.7 → 12.3, 28.6 →
// 23.6 (single instant −4 to −5 %). They lost under 48 channels (RIFE, 15 → 96, 8.7 → 11.9) and from 2^14
// pixels on (28 → 48 and 32 → 64 at 136 × 240, 23.0 → 25.9 and 29.2 → 35.4; TemporalFix, batches of 6, up to
// 36.9 → 50.2): the earlier choice stays there. 96 → 192 at 34 × 60 (RIFE, block 0) loses little there, 20.5
// → 22.5, and gains at 17 × 30 (DistilDRBA).
const KernelChoice* strided_halo(const Target& target, std::span<const KernelChoice> candidates,
                                 std::uint64_t pixels, std::uint32_t channels) {
  if (!target.matrix_units || pixels == 0 || pixels >= kHaloTileMinPixels ||
      channels < kStridedHaloMinChannels)
    return nullptr;
  if (const KernelChoice* c = find(candidates, "coopmat", std::array<std::uint32_t, 6>{1, 4, 0, 0, 1, 2}))
    return c;
  return find(candidates, "coopmat", std::array<std::uint32_t, 5>{1, 4, 0, 0, 1});
}

namespace {

// Cooperative matrices: small grid, then large grid; nullptr outside their rules. With stride 2, the stride-2
// halo tiles alone, then the small grid rule.
const KernelChoice* matrix_choice(const Target& target, std::span<const KernelChoice> candidates,
                                  std::uint64_t pixels, std::uint32_t channels, std::uint32_t stride) {
  // Cooperative matrices on a small grid (at most detail::kMatrixSplitMaxPixels output pixels, 64 input
  // channels at least): two M tiles, two subgroups, two output tiles per group, rather than the K split
  // first. DistilDRBA at 1080p, strict gate, RTX 4070 Ti ([.drba_fused_bench], µs per layer): 192 → 192 at 30
  // × 17, 68 → 33; 128 → 128 at 60 × 34, 45 → 27; 96 → 96 at 120 × 68, 87 → 31; the network 2.53 → 2.07 ms at
  // a single instant, fused RIFE 4.25 6.57 → 5.83 ms. TemporalFix + SPAN + RIFE chain in playback, fresh
  // cache: unchanged (RIFE 7.05 → 6.91 ms). From 128 channels on a very small image (kHaloSplitMaxElements),
  // the scheme of DistilDRBA's "resident" kernels in CUDA: one row of 16 pixels per subgroup, four subgroups,
  // the whole window in shared memory, two groups per pixel tile that share the output channels (fuller
  // grid). DistilDRBA at 1080p, RTX 4070 Ti, in playback, fresh cache, ABBA of eight passes: 2.25 → 1.99 ms
  // (body 128 → 128 at 60 × 34 and 192 → 192 at 30 × 17, 0.385 and 0.321 → 0.356 and 0.223 ms for nine);
  // bench [.drba_fused_bench] 2.13 → 1.56 ms at a single instant.
  if (stride > 1) {
    if (const KernelChoice* c = strided_halo(target, candidates, pixels, channels)) return c;
  } else {
    if (const KernelChoice* c = small_halo_split(target, candidates, pixels, channels)) return c;
    if (const KernelChoice* c = halo_tile(target, candidates, pixels, channels)) return c;
  }
  if (target.matrix_units && pixels != 0 && pixels <= detail::kMatrixSplitMaxPixels &&
      channels >= kMatrixSmallMinChannels) {
    if (const KernelChoice* c = find(candidates, "coopmat", std::array<std::uint32_t, 6>{2, 2, 0, 0, 0, 2}))
      return c;
  }
  // With stride 2, the halo tiles of large grids are not measured: the earlier sequence (none).
  if (stride > 1) return nullptr;
  // Matrices on a large grid (beyond detail::kMatrixSplitMaxPixels output pixels, 16 input channels at
  // least): halo tiles (the window of KC channels copied once for the KH × KW taps), four M tiles, eight
  // subgroups and float16 sums when they are allowed, otherwise one tile, four subgroups and the register
  // epilogue. TemporalFix s2 at 1080p, outside the Ada table, RTX 4070 Ti, in playback, fresh cache: 3 × 3
  // from 25 and 32 to 32 channels at 6 × 960 × 540, 3.00 and 1.90 (cN_wino) → 1.43 and 1.41 ms; 32 → 1, 1.53
  // (tiles without matrices) → 0.94 ms; window 14.85 → 12.2 ms. On RDNA 3 (Target::matrix_f16_sums_wide), the
  // same tile in float sums: a tile of float16 sums takes 8 VGPRs there as in float (GPUOpen, "How to
  // accelerate AI applications on RDNA 3 using WMMA") and no separate throughput is advertised for them
  // (deduced, not measured), but ACO spills 181 VGPRs at 64 channels, 41 at 48 and 70 on RIFE's 2 × 2 from 32
  // to 52 channels, against none in float sums (navi31 and gfx1150, Mesa 25.2.8, null device,
  // [.isa_audit_candidates]). RDNA 4 does not spill: unchanged. Eight subgroups take 46 KiB of shared memory
  // at 64 channels: under a driver that gives 32 KiB (AMD's on Windows), four of them, with the same work per
  // subgroup. Deduced, not measured: per 16 pixels of a 3 × 3 from 64 to 64 channels, ACO (gfx1150, Mesa
  // 26.3.3) issues 5,458 cycles of vector instructions and 597 reads of memory there, against 7,232 and 2,381
  // with one tile and the register epilogue, which reads the weights again for each tile.
  if (target.matrix_units && pixels > detail::kMatrixSplitMaxPixels && channels >= kMatrixBigMinChannels) {
    for (const std::uint32_t subgroups : {8U, 4U}) {
      const std::array<std::uint32_t, 8> tile{4, subgroups, 0, 0, 1, 0, 1, 1};
      if (target.matrix_f16_sums_wide) {
        if (const KernelChoice* c = find_tiled(target, candidates, "coopmat", tile)) return c;
      }
      if (const KernelChoice* c = find_tiled(target, candidates, "coopmat_acc16", tile)) return c;
    }
    return find_tiled(target, candidates, "coopmat", {1, 4, 0, 1, 1, 0, 1, 1});
  }
  return nullptr;
}

// Whether a layer without matrices goes to the Conv by tiles in shared memory (net_conv.glsl,
// KIRARI_CONV_TILED, float sums); grid: the pixels it computes, batch included.
bool tiled_pays(const Target& target, std::uint64_t grid, std::uint32_t channels, std::uint32_t outputs,
                bool pointwise) {
  if (grid == 0 || (outputs != 0 && outputs < kOneQuadOutputs)) return false;
  const std::uint32_t read = (channels + kTiledStepChannels - 1) / kTiledStepChannels * kTiledStepChannels;
  if (grid <= kTiledSplitMaxPixels) return read >= kTiledSmallMinChannels;
  if (read >= kTiledMinChannels) return true;
  const std::uint32_t least = target.nvidia_tiles ? kTiledStepChannels : kTiledNarrowMinOutputs;
  return read == kTiledStepChannels && !pointwise && outputs >= least;
}

// A setting of the tiled conv: quads per group, invocations, quads per invocation, 0, K slices, packs of four
// pixels per invocation.
using TiledSetting = std::array<std::uint32_t, 6>;

// RTX 4070 Ti with --vk-no-matrix, against the direct kernel and Winograd. DistilDRBA at 1080p, µs per layer:
// 192 → 192 at 17 × 30, 107 → 40; 128 → 128 at 34 × 60, 145 → 62; 96 → 96 at 68 × 120, 215 → 92. Large grids,
// ms per pass in playback: SPAN, 64 channels, 110.1 → 77.2 (81.6 with eight quads); TemporalFix, 25.4 → 22.8.
// The RX 6500's autotune takes tiles for these layers too, 1 × 1 included, in settings of its own (its
// table).
TiledSetting tiled_setting(std::uint64_t grid, std::uint32_t outputs) {
  if (grid <= kTiledSplitMaxPixels) return {4, 64, 1, 0, 8, 1};
  if (grid <= kTiledMidMaxPixels) return {8, 128, 1, 0, 1, 1};
  return {outputs >= kTiledWideMinOutputs ? 16U : 8U, 128, 2, 0, 1, 1};
}

// NVIDIA's driver (Target::nvidia_tiles): each 3 × 3 of the playback networks at 1080p under twelve settings,
// T4 and L4 at 900 MHz, ms per launch. Two packs of four pixels share each weight read: 64 → 64 at 540 × 960
// (SPAN), 12.7 → 10.1 on the T4; 32 → 32 at 1080 × 1920 (ArtCNN), 13.7 → 10.7; at 6 × 540 × 960
// (TemporalFix), 9.18 → 7.43 on the L4. One quad per invocation on a medium grid, 64 → 64 at 136 × 240
// (RIFE), 1.01 → 0.77 and 0.444 → 0.401, except where the outputs leave a quarter of the eight quads idle. 48
// outputs fill three quarters of sixteen quads, four per invocation: 48 → 48 at 540 × 960 (SPAN), 9.5 → 6.9
// on the T4. 96 outputs take one pack: 0.589 → 0.542 at 68 × 120.
TiledSetting nvidia_tiled_setting(std::uint64_t grid, std::uint32_t outputs) {
  constexpr std::uint32_t kGroupOutputs = 32;  // of eight quads
  if (grid <= kTiledSplitMaxPixels) return {8, 64, 2, 0, 4, 1};
  if (outputs == 48) return {16, 128, 4, 0, 1, 1};
  if (grid <= kPacksMinPixels) return {8, 128, 1, 0, 1, 1};
  if (outputs % 48 == 0 && outputs % 64 != 0) return {8, 128, 2, 0, 1, 1};
  const bool large = grid > kPacksLargeMinPixels;
  if (large && outputs % 64 == 0) return {16, 128, 2, 0, 1, 2};
  const std::uint32_t computed = (outputs + kGroupOutputs - 1) / kGroupOutputs * kGroupOutputs;
  return {8, 128, large || 4 * outputs <= 3 * computed ? 2U : 1U, 0, 1, 2};
}

const KernelChoice* tiled_choice(const Target& target, std::span<const KernelChoice> candidates,
                                 std::uint64_t grid, std::uint32_t channels, std::uint32_t outputs,
                                 bool pointwise) {
  if (!tiled_pays(target, grid, channels, outputs, pointwise)) return nullptr;
  const TiledSetting tiled =
      target.nvidia_tiles && !pointwise ? nvidia_tiled_setting(grid, outputs) : tiled_setting(grid, outputs);
  // One pack is not named in a tuning (net/lower_conv.cpp, add_tiled_candidates).
  return find(candidates, "tiled", std::span(tiled).first(tiled[5] == 1 ? 5 : 6));
}

// The direct kernel (packed fp16, then in float sums), then Winograd; nullptr without any.
const KernelChoice* direct_choice(const Target& target, std::span<const KernelChoice> candidates,
                                  std::uint64_t pixels, std::uint32_t channels, std::uint32_t outputs) {
  const auto direct = std::ranges::find(candidates, std::string_view("direct"), &KernelChoice::variant);
  const std::uint32_t quads = direct != candidates.end() && !direct->tuning.empty() ? direct->tuning[0] : 0;
  // The direct kernel in packed fp16 with the default quads (first direct), 64 invocations.
  const auto packed_direct = [&](std::uint32_t pixels_per_invocation) -> const KernelChoice* {
    if (quads == 0) return nullptr;
    if (pixels_per_invocation == 1)
      return find(candidates, "direct_f16p", std::array<std::uint32_t, 2>{quads, 64});
    return find(candidates, "direct_f16p", std::array<std::uint32_t, 3>{quads, 64, pixels_per_invocation});
  };
  // Measured without matrices (RTX 4070 Ti with --vk-no-matrix, bench [.wino_tiles_bench], µs; direct_f16p at
  // 1, 2 and 4 pixels, winograd_f16p): 3 × 3 64 → 64 at 540 × 960, 3,904, 8,004, 2,670, 4,442; 32 → 32 at 540
  // × 960, 634, 2,156, 654, 1,441; 64 → 64 at 136 × 240, 228, 599, 457, 935; 128 → 128 at 68 × 120, 433,
  // 1,175, 3,226, 212. Two pixels store their sums in local memory on NVIDIA (160 bytes,
  // KIRARI_AB_VK_PIPELINE_STATS): never first. Unrolling the loops of net_conv.glsl avoids it but slows SPAN
  // without matrices by 2.5 % (101.5 → 104.2 ms): set aside. Winograd only keeps the small grids. The 1 × 1
  // (channels not passed here) keep one pixel: 256 → 64 at 540 × 960, 3,724 µs with one pixel and four quads
  // against 10,404 with four pixels; 64 → 64, 786 against 1,723 with two. Not measured on RDNA 2 or Intel.
  if (pixels > kDirectFourPixelsMin && channels >= kDirectFourPixelsMinChannels) {
    if (const KernelChoice* c = packed_direct(4)) return c;
  }
  if (pixels > kWinogradMaxPixels) {
    // Eight quads, offered for the 1 × 1 only (lower_conv.cpp): 256 → 64 at 540 × 960, 1,745 µs against 3,724
    // with four; 64 → 64, 478 against 786.
    if (const KernelChoice* c = find(candidates, "direct_f16p", std::array<std::uint32_t, 2>{8, 64}))
      return c;
    if (const KernelChoice* c = packed_direct(1)) return c;
    // Under one quad of outputs, one pixel in float sums too: 32 → 1 at 6 × 480 × 270, the first three of the
    // RX 6500's autotune at one pixel (1,64,1,32, then 1,128,1,32 and 1,64 at 1.074); ACO (navi21, Mesa
    // 26.3.1) estimates four pixels twice as expensive there, the tiles six times. Deduced on NVIDIA.
    if (outputs != 0 && outputs < kOneQuadOutputs && quads != 0) {
      if (const KernelChoice* c = find(candidates, "direct", std::array<std::uint32_t, 2>{quads, 64}))
        return c;
    }
    // Float sums only (verification unchecked, strict gate): a 1 × 1 with eight quads, a 3 × 3 with four
    // pixels when its float twins exist (net/conv_float_twins.h; same bench, µs: 64 → 64 at 540 × 960, 2,853
    // against 5,003 with one pixel; 32 → 32, 759 against 1,098; 64 → 64 at 136 × 240, 207 against 374),
    // otherwise the direct kernel with four quads, 64 invocations (5,463 against 5,076 µs with Winograd,
    // 1,063 against 1,368, 336 against 941).
    if (const KernelChoice* c = find(candidates, "direct", std::array<std::uint32_t, 2>{8, 64})) return c;
    // Two pixels on Intel Gen12, where four spill (Target::direct_two_pixels; compiled, not measured).
    if (channels > 0 && quads != 0) {
      const std::uint32_t per_invocation = target.direct_two_pixels ? 2 : 4;
      if (const KernelChoice* c =
              find(candidates, "direct", std::array<std::uint32_t, 3>{quads, 64, per_invocation}))
        return c;
    }
    if (const KernelChoice* c = find(candidates, "direct", std::array<std::uint32_t, 2>{4, 64})) return c;
    if (direct != candidates.end()) return &*direct;
  }
  // Winograd F(2×2, 3×3): its candidates only exist for a 3 × 3 conv that suits it and without matrix units
  // (lower_conv.cpp); one quad, 64 invocations, the driver's subgroup size.
  const std::array<std::uint32_t, 2> wino{1, 64};
  if (const KernelChoice* c = find(candidates, "winograd_f16p", wino)) return c;
  if (const KernelChoice* c = find(candidates, "winograd", wino)) return c;
  if (const KernelChoice* c = packed_direct(1)) return c;
  return nullptr;
}

}  // namespace

const KernelChoice& deduced_choice(const Target& target, std::span<const KernelChoice> candidates,
                                   std::uint64_t pixels, std::uint32_t channels, std::uint32_t outputs,
                                   std::uint32_t pointwise_channels, std::uint32_t stride,
                                   std::uint32_t spread) {
  const KernelChoice& first = candidates.front();
  if (const KernelChoice* c = matrix_choice(target, candidates, pixels, channels, stride)) return *c;
  if (target.matrix_first && matrix_variant(first)) return first;
  const bool pointwise = channels == 0;
  if (const KernelChoice* c = tiled_choice(target, candidates, pixels / std::max(spread, 1U),
                                           pointwise ? pointwise_channels : channels, outputs, pointwise))
    return *c;
  if (const KernelChoice* c = direct_choice(target, candidates, pixels, channels, outputs)) return *c;
  return first;
}

std::vector<KernelChoice> challengers(const Target& target, std::span<const KernelChoice> candidates,
                                      std::uint64_t products, bool strict) {
  // 0.025 ms at the peak rate of an RX 6500 XT (16 compute units, 128 float16 products per cycle each): the
  // blocks of DistilDRBA chain eight layers of 169 M products.
  constexpr std::uint64_t kMinProducts = std::uint64_t{1} << 27;
  // The kernels that hold their weights take half the time on NVIDIA's cards without matrices, on small
  // layers too: on a T4, 5.46 -> 5.23 ms per image of DistilDRBA by those from 26 to 85 M products. With
  // matrices, held_sums takes 16 µs instead of 28 for the 85 M on an L4.
  constexpr std::uint64_t kMinHeldProducts = std::uint64_t{1} << 24;
  std::vector<KernelChoice> out;
  const bool holds =
      (target.resident && target.nvidia_tiles) || (target.matrix_resident && target.matrix_lanes);
  // A MatMul has one other kernel, which takes at most a quarter of the time of the direct one (960 × 192 ×
  // 192 twice, 71 M products: 45 µs, then 11 on an L4).
  const bool factors = std::ranges::contains(candidates, detail::kMatrixProduct, &KernelChoice::variant);
  if (products < (holds || factors ? kMinHeldProducts : kMinProducts)) return out;
  for (const auto& [offered, untried] :
       {std::pair{target.lane_wino, detail::kLaneWino}, std::pair{target.resident, detail::kResident},
        std::pair{target.resident, detail::kHeldWino}, std::pair{target.matrix_wino, detail::kMatrixWino},
        std::pair{target.matrix_window, detail::kWindow},
        std::pair{target.matrix_resident, detail::kResidentWino},
        std::pair{target.matrix_resident, detail::kMatrixResident},
        std::pair{target.matrix_resident && target.matrix_lanes, detail::kHeldSums},
        std::pair{target.matrix_m8 != 0, detail::kMatrixM8}, std::pair{target.resident, detail::kHeldStride},
        std::pair{target.matrix_units, detail::kMatrixProduct}, std::pair{target.relay, detail::kRelay},
        std::pair{target.relay, detail::kBlockEnd}}) {
    if (!offered) continue;
    const auto it = std::ranges::find_if(candidates, [&](const KernelChoice& c) {
      return c.variant.starts_with(untried) && (!strict || !announced_precision(c));
    });
    if (it == candidates.end()) continue;
    out.push_back(*it);
    if (untried != detail::kMatrixWino) continue;
    // The same tiles, whose output channels go to another number of groups.
    const auto other = std::ranges::find_if(it + 1, candidates.end(), [&](const KernelChoice& c) {
      return c.variant == it->variant &&
             std::ranges::equal(std::span(c.tuning).first(2), std::span(it->tuning).first(2));
    });
    if (other != candidates.end()) out.push_back(*other);
  }
  return out;
}

bool cn_wino_choice(const KernelChoice& choice) {
  const std::string_view v = choice.variant;
  return v.starts_with('c') && (v.ends_with("_wino") || v.ends_with("_wino_f32"));
}

// chosen returned as is when nothing replaces it: each caller passes a table rank or a candidate, never a
// temporary.
// NOLINTBEGIN(bugprone-return-const-ref-from-parameter)
const KernelChoice& recipe_choice(const Target& target, const KernelChoice& chosen,
                                  std::span<const KernelChoice> candidates, std::uint64_t pixels) {
  // An input in planes: the direct kernel, the only other one that reads it, goes through it value by value.
  if (const auto planes = std::ranges::find(candidates, detail::kPlanes, &KernelChoice::variant);
      planes != candidates.end())
    return *planes;
  // The Conv of an enlarged image: every other kernel multiplies its zeros, more than half of its weights.
  if (const auto enlarge = std::ranges::find_if(
          candidates, [](const KernelChoice& c) { return c.variant.starts_with(detail::kEnlarge); });
      enlarge != candidates.end())
    return *enlarge;
  // On a large grid, cN_wino in float16 sums (fused SPAN gate) goes ahead of everything: SPAN b8f64, RTX 4070
  // Ti, in playback, verification checked: 15.5 ms with c64_wino against 19.4 with coopmat_acc16 halo tiles
  // at 1080p, 3.65 against 4.51 ms at 540p. In float sums, at 64 channels, the choice stays. On a small grid,
  // where coopmat does not occupy the card, c64_wino_f32 wins (RIFE 4.25, block 3, 64 channels at 136 × 240:
  // 0.051 ms against 0.086 with coopmat_tb, per-dispatch profile).
  const bool small_grid = pixels != 0 && pixels <= detail::kMatrixSplitMaxPixels;
  const bool halo = (chosen.variant == "coopmat" || chosen.variant == "coopmat_acc16") &&
                    chosen.tuning.size() > 4 && chosen.tuning[4] == 1;
  // On a large grid, the halo tiles of the deduced choice stay ahead of cN_wino in float sums (TemporalFix
  // s2, 32 → 32 at 6 × 960 × 540: 1.90 ms with c32_wino_f32 against 1.41).
  if (target.wino_cn) {
    const auto eligible = [small_grid, halo](const KernelChoice& c) {
      if (!cn_wino_choice(c)) return false;
      const bool float_sums = c.variant.ends_with("_wino_f32");
      return small_grid || !float_sums || (!halo && !c.variant.starts_with("c64_"));
    };
    // On a large grid, one row pair and four channel parts first: at 540p, c64_wino 1,4 / 2,4 / 1,2 take
    // 0.122 / 0.139 / 0.189 ms per SPAN layer.
    const auto it = std::ranges::find_if(candidates, [&eligible](const KernelChoice& c) {
      return eligible(c) && std::ranges::equal(c.tuning, std::array<std::uint32_t, 2>{1, 4});
    });
    if (!small_grid && it != candidates.end()) return *it;
    const auto any = std::ranges::find_if(candidates, eligible);
    if (any != candidates.end()) return *any;
  }
  const bool coopmat = chosen.variant == "coopmat" || chosen.variant == "coopmat_acc16";
  // Eighth setting at 1: already by tiles; seventh above 1: K split, without a tiled twin.
  if (!target.tile_weights || !coopmat || (chosen.tuning.size() > 7 && chosen.tuning[7] != 0) ||
      (chosen.tuning.size() > 6 && chosen.tuning[6] > 1))
    return chosen;
  KernelChoice twin = chosen;
  twin.tuning.resize(8, 0);
  twin.tuning[6] = 1;
  twin.tuning[7] = 1;
  const auto it = std::ranges::find(candidates, twin);
  return it == candidates.end() ? chosen : *it;
}
// NOLINTEND(bugprone-return-const-ref-from-parameter)

std::vector<KernelChoice> with_recipes(const Target& target, std::span<const KernelChoice> ranks,
                                       std::span<const KernelChoice> candidates) {
  std::vector<KernelChoice> out;
  for (const KernelChoice& rank : ranks) {
    for (const KernelChoice* c : {&recipe_choice(target, rank, candidates), &rank})
      if (!std::ranges::contains(out, *c)) out.push_back(*c);
  }
  return out;
}

}  // namespace kirari::gpu::vk::net
