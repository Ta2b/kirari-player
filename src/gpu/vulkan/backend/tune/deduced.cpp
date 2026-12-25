// The deduced choice of a layer without measurement or table (tune/deduced.h).
#include "gpu/vulkan/backend/tune/deduced.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/conv_resident.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/presets.h"

namespace kirari::gpu::vk::net {

namespace {

// Without matrices: output pixels (batch included) and input channels beyond which the direct kernel takes
// four pixels per invocation, and pixels below which Winograd goes before the direct kernel.
constexpr std::uint64_t kDirectFourPixelsMin = 512ULL * 512ULL;
constexpr std::uint32_t kDirectFourPixelsMinChannels = 64;
constexpr std::uint64_t kWinogradMaxPixels = 128ULL * 128ULL;
// Tiled Conv: input channels at least (64 up to kTiledSplitMaxPixels output pixels, the only ones measured),
// K slices up to there, sixteen quads beyond kTiledMidMaxPixels for 48 output channels at least.
constexpr std::uint32_t kTiledMinChannels = 32;
constexpr std::uint32_t kTiledSmallMinChannels = 64;
constexpr std::uint64_t kTiledSplitMaxPixels = 32ULL * 32ULL;
constexpr std::uint64_t kTiledMidMaxPixels = 240ULL * 136ULL;
constexpr std::uint32_t kTiledWideMinOutputs = 48;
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
  return find(candidates, "coopmat", std::array<std::uint32_t, 8>{2, 4, 0, 0, 1, 0, 1, 1});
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
  // [.isa_audit_candidates]). RDNA 4 does not spill: unchanged.
  if (target.matrix_units && pixels > detail::kMatrixSplitMaxPixels && channels >= kMatrixBigMinChannels) {
    using T = std::array<std::uint32_t, 8>;
    if (target.matrix_f16_sums_wide) {
      if (const KernelChoice* c = find(candidates, "coopmat", T{4, 8, 0, 0, 1, 0, 1, 1})) return c;
    }
    if (const KernelChoice* c = find(candidates, "coopmat_acc16", T{4, 8, 0, 0, 1, 0, 1, 1})) return c;
    if (const KernelChoice* c = find(candidates, "coopmat", T{1, 4, 0, 1, 1, 0, 1, 1})) return c;
  }
  return nullptr;
}

const KernelChoice* tiled_choice(std::span<const KernelChoice> candidates, std::uint64_t pixels,
                                 std::uint32_t channels, std::uint32_t outputs) {
  // Conv by tiles in shared memory (net_conv.glsl, KIRARI_CONV_TILED, float sums). Measured without matrices
  // (RTX 4070 Ti with --vk-no-matrix, against the earlier Winograd and direct kernel). Small grids,
  // DistilDRBA at 1080p ([.drba_fused_bench], strict gate, µs per layer): 192 → 192 at 30 × 17, 107 → 40 with
  // four quads and eight K slices; 128 → 128 at 60 × 34, 145 → 62 with eight quads on 128 invocations; 96 →
  // 96 at 120 × 68, 215 → 92; ConvTranspose of the block ends, 103 → 38, 149 → 81, 420 → 190. Large grids,
  // TemporalFix + SPAN + RIFE 4.25 chain in playback (fresh cache, ms per pass): two quads per invocation;
  // SPAN, 64 channels at 960 × 540, 110.1 → 77.2 with sixteen quads (81.6 with eight); TemporalFix, 32
  // channels, 25.4 → 22.8 with eight (24.9 with sixteen); RIFE, last block of 32 channels at 480 × 272, 11.8
  // → 10.7. The bench of a single layer ([.drba_corps_banc], set aside) gave them twice as slow as in the
  // engine. Not measured on Intel. The 1 × 1 count their channels there (deduced_choice, pointwise_channels).
  // TemporalFix window at 1080p, same card, in playback, per-dispatch profile, deduced choices against
  // autotune: 48 → 48 at 6 × 240 × 135, 0.86 ms with the direct kernel against 0.084 with tiles; 64 → 64 at 6
  // × 120 × 68, 0.093 against 0.026; the window 19.4 ms deduced against 14.55 with autotune, the difference
  // almost entirely in these 1 × 1. The RDNA 2 autotune (RX 6500, RADV) takes them too: 48 → 48 at 6 × 120 ×
  // 68 with 16,128,2,0,1, this choice, and 64 → 64 at 6 × 60 × 34 with 8,64,1,0,1 (8,128,1,0,1 here). SPAN (1
  // × 1 from 48 to 256 channels at 960 × 540): deduced, not measured. On a medium grid, from 32 channels on:
  // the autotunes take them there where the deduced choice kept the direct kernel. RX 6500 (RADV, rc.46): 48
  // → 96 at 120 × 68 (block 2 of DistilDRBA and RIFE) with 12,64,3,0,1, 8,128,1,0,1 third, the direct kernel
  // outside the first three; 32 → 64 at 6 × 60 × 34 (TemporalFix) and at 240 × 136 (RIFE 4.25) with
  // 16,64,4,0,1; 48 → 96 at 6 × 30 × 17 with 16,256,1,0,1,2. RTX 4070 Ti with --vk-no-matrix, in playback:
  // the same outputs (96 channels at 120 × 68, 64 at 240 × 136) with tiles at autotune, about 0.15 ms in all
  // with two layers under 32 channels. The fixed parts of DistilDRBA's heads (net/head_split.h, 48 channels),
  // without a table rank, go there too: deduced, not measured. Not under one quad of outputs: 32 → 1 at 6 ×
  // 960 × 540 (TemporalFix, confidence), 1.16 ms with tiles against 0.65 with Winograd at autotune (RTX 4070
  // Ti with --vk-no-matrix, in playback); at 6 × 480 × 270, the RX 6500's autotune only puts the direct
  // kernel in its first three. The outputs are those of the Conv before a fused DepthToSpace: the last layer
  // of SPAN (48, then 3 channels in 4K) takes sixteen quads, like any layer with 48 outputs (deduced, not
  // measured).
  const bool outputs_fill = outputs == 0 || outputs >= kOneQuadOutputs;
  if (pixels != 0 && channels >= kTiledMinChannels && outputs_fill) {
    std::array<std::uint32_t, 5> tiled{};
    if (pixels > kTiledMidMaxPixels)
      tiled = outputs >= kTiledWideMinOutputs ? std::array<std::uint32_t, 5>{16, 128, 2, 0, 1}
                                              : std::array<std::uint32_t, 5>{8, 128, 2, 0, 1};
    else if (pixels > kTiledSplitMaxPixels)
      tiled = {8, 128, 1, 0, 1};
    else if (channels >= kTiledSmallMinChannels)
      tiled = {4, 64, 1, 0, 8};
    if (const KernelChoice* c = find(candidates, "tiled", tiled)) return c;
  }
  return nullptr;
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
                                   std::uint32_t pointwise_channels, std::uint32_t stride) {
  const KernelChoice& first = candidates.front();
  if (const KernelChoice* c = matrix_choice(target, candidates, pixels, channels, stride)) return *c;
  if (target.matrix_first && matrix_variant(first)) return first;
  const std::uint32_t tiled_channels = channels != 0 ? channels : pointwise_channels;
  if (const KernelChoice* c = tiled_choice(candidates, pixels, tiled_channels, outputs)) return *c;
  if (const KernelChoice* c = direct_choice(target, candidates, pixels, channels, outputs)) return *c;
  return first;
}

const KernelChoice* challenger(const Target& target, std::span<const KernelChoice> candidates,
                               std::uint64_t products, bool strict) {
  // 0.05 ms at the peak rate of an RX 6500 XT (16 compute units, 128 float16 products per cycle each).
  constexpr std::uint64_t kMinProducts = std::uint64_t{1} << 28;
  if (!target.resident || products < kMinProducts) return nullptr;
  const auto suits = [strict](const KernelChoice& c) {
    return c.variant.starts_with(detail::kResident) && (!strict || !announced_precision(c));
  };
  const auto it = std::ranges::find_if(candidates, suits);
  return it == candidates.end() ? nullptr : &*it;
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
