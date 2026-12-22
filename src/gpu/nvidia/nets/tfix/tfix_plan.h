// The plan of native TemporalFix (tfix_native_net.cu) that depends on the card, without CUDA: the input
// slice, the output tile and the K split of a layer, chosen from its grid and the number of SMs; whether a
// block's first layer takes in its glue; the stride of the head's input. tests/unit/gpu/tfix_plan_test.cpp
// replays it for other cards than the one the parity tests run on. Header without std::expected: nvcc reads
// it in C++20.
#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string_view>

#include "gpu/nvidia/kernels/conv/sums.h"
#include "gpu/nvidia/kernels/conv/tile.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda::tfix_plan {

// The ways to launch a layer: 3 × 3 at stride 1, at stride 2, or at stride 2 from the three planes of an
// image (the encoder's first layer).
enum class Kind : std::uint8_t { kSame, kHalf, kImage };

// Rows per warp: 1 at stride 2 (input tile of 8 × 32 outputs under 48 KB), 2 at stride 1.
constexpr int rows_of(Kind kind) {
  return kind == Kind::kSame ? 2 : 1;
}
constexpr int stride_of(Kind kind) {
  return kind == Kind::kSame ? 1 : 2;
}

// The input channel slice: 64 at stride 1 when it divides, otherwise 32, otherwise 16 (the image: 16).
constexpr int slice_of(Kind kind, int cin) {
  if (kind == Kind::kImage) return 16;
  if (cin % 64 == 0 && kind == Kind::kSame) return 64;
  return cin % 32 == 0 ? 32 : 16;
}

// The pixel tiles of one image of the batch: kTW columns by kWarps · rows rows.
constexpr std::int64_t cells_of(Kind kind, int oh, int ow) {
  const int th = conv_tile::tile_rows(rows_of(kind));
  return std::int64_t{(ow + conv_tile::kTW - 1) / conv_tile::kTW} * ((oh + th - 1) / th);
}

// The widest output tile (64, or 32 outside f16 sums: the 64-column tile's f32 accumulators spill) that
// leaves enough blocks to fill the card (two waves), batch included. cout: padded to 16.
constexpr int choose_tile(Kind kind, int oh, int ow, int cout, int batch, ConvSums sums, int sms) {
  const std::int64_t cells = cells_of(kind, oh, ow) * batch;
  for (const int ct : {64, 32}) {
    if ((sums != ConvSums::kF16 && ct == 64) || cout % ct != 0) continue;
    if (cells * (cout / ct) >= 2 * std::int64_t{sms}) return ct;
  }
  return 16;
}

// The K shares of a layer whose grid (batch included) makes fewer than two waves (block 0, at 1/32 of the
// image): enough for two waves, at most one per tap and slice. Not for a layer read from the image.
constexpr int split_for(Kind kind, int oh, int ow, int tiles, int batch, int cin, int kc, int sms) {
  if (kind == Kind::kImage) return 1;
  const std::int64_t blocks = cells_of(kind, oh, ow) * tiles * batch;
  const std::int64_t want = 2 * std::int64_t{sms};
  if (blocks >= want) return 1;
  const std::int64_t units = std::int64_t{cin / kc} * 9;
  return static_cast<int>(std::min((want + blocks - 1) / blocks, units));
}

// The shape of a layer of cin input and cout output channels (both padded to 16), output oh × ow, batch
// images.
struct Shape {
  int kc = 16;
  int ct = 16;
  int tiles = 1;
  int ksplit = 1;
};

constexpr Shape shape_of(Kind kind, int cin, int cout, int oh, int ow, int batch, ConvSums sums, int sms) {
  Shape s;
  s.kc = slice_of(kind, cin);
  s.ct = choose_tile(kind, oh, ow, cout, batch, sums, sms);
  s.tiles = cout / s.ct;
  s.ksplit = split_for(kind, oh, ow, s.tiles, batch, cin, s.kc, sms);
  return s;
}

// The first layer of block 1 or 2 computes its glue (tfix_glue_conv.h) when it has that kernel's shape: 3 × 3
// at stride 2 over 32 channels in one slice, without split K or residual.
constexpr bool glue_fuses(Kind kind, int cin, const Shape& shape, bool residual) {
  return kind == Kind::kHalf && cin == 32 && shape.kc == 32 && shape.ksplit == 1 && !residual;
}

// The stride of the head's input, which conf_kernel writes and the head reads: kTfixHeadCompactLd only for
// the fused head with f16 sums (tfix_head.cu) and the fused level-2 glue, since conf_kernel's compact path
// also stores block 2's flow apart, which only that glue writes (tfix_blend_kernels.cu). Otherwise, the
// convolutions' stride of 32.
constexpr int head_in_ld(bool compact_head, bool fused_head, bool glue2, ConvSums sums) {
  return compact_head && fused_head && glue2 && sums == ConvSums::kF16
             ? kernels::kTfixHeadCompactLd
             : kernels::tfix_in_ld(kernels::kTfixConf, true);
}

// The sums of every TemporalFix convolution (encoder, blocks, head): f16 by default, the only form measured
// on a card (64.7 dB on the encoder, 56.2 dB on the window, docs/temporalfix.md); the bench trial
// KIRARI_AB_TFIX_SUMS (trial_options.h) takes "mixed" or "f32", to measure what they cost in time and gain in
// quality. Any other value keeps f16.
constexpr ConvSums sums_named(std::string_view name) {
  if (name == "mixed") return ConvSums::kMixed;
  if (name == "f32") return ConvSums::kF32;
  return ConvSums::kF16;
}

// The compact window that follows: X1 holds only its flow when block 1 takes in its glue, X2 when the head
// reads the compact stride.
constexpr kernels::TfixCompact compact_of(bool glue1, int head_ld) {
  return {.flow1 = glue1, .flow2 = head_ld == kernels::kTfixHeadCompactLd};
}

}  // namespace kirari::gpu::cuda::tfix_plan
