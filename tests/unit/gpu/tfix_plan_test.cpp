// The plan of native TemporalFix (nets/tfix/tfix_plan.h), without CUDA, for other cards than the one the
// parity tests run on: the plan depends on the SM count, and a card where block 2 does not take in its glue
// used to read the head's input at stride 24 while conf_kernel wrote it at stride 32 (audit 4, D07-01).
#include "gpu/nvidia/nets/tfix/tfix_plan.h"

#include <array>

#include <catch2/catch_test_macros.hpp>

#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda::tfix_plan {
namespace {

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}

// The first layer of block 1 or 2 as TfixNativeNet plans it: X_block (26 channels at stride 32), stride 2,
// the six supports in one batch; first_cout: the width of the model's first layer.
constexpr bool block_glue_fuses(int block, int height, int width, int first_cout, ConvSums sums, int sms) {
  const kernels::TfixDims x = kernels::tfix_block_x(block, height, width);
  const int cin = kernels::tfix_in_ld(kernels::kTfixX, true);
  const Shape shape = shape_of(Kind::kHalf, cin, pad16(first_cout), (x.height - 1) / 2 + 1,
                               (x.width - 1) / 2 + 1, kernels::kTfixSupports, sums, sms);
  return glue_fuses(Kind::kHalf, cin, shape, false);
}

// The head's stride as the net decides it (fused head, compact head asked).
constexpr int net_head_ld(int height, int width, int first_cout, ConvSums sums, int sms) {
  return head_in_ld(true, true, block_glue_fuses(2, height, width, first_cout, sums, sms), sums);
}

TEST_CASE("Native TemporalFix plan: the head's input stride follows the level 2 glue", "[gpu][tfix_plan]") {
  // The audit's two cards: an RTX 4070 Ti (60 SMs) on a 128 × 144 network, an RTX 5090 (170 SMs) on a 240 ×
  // 180 one (a 480 × 360 source at half size). Block 2's first layer splits K: its glue is not fused.
  struct Case {
    int height, width, sms;
  };
  for (const Case c : {Case{144, 128, 60}, Case{180, 240, 170}}) {
    for (const int cout : {24, 32}) {
      INFO(c.width << "x" << c.height << ", " << c.sms << " SMs, block 2 first width " << cout);
      const kernels::TfixDims x = kernels::tfix_block_x(2, c.height, c.width);
      const Shape shape = shape_of(Kind::kHalf, 32, pad16(cout), (x.height - 1) / 2 + 1,
                                   (x.width - 1) / 2 + 1, kernels::kTfixSupports, ConvSums::kF16, c.sms);
      CHECK(shape.ksplit > 1);
      REQUIRE_FALSE(block_glue_fuses(2, c.height, c.width, cout, ConvSums::kF16, c.sms));
      CHECK(net_head_ld(c.height, c.width, cout, ConvSums::kF16, c.sms) == 32);
      CHECK_FALSE(compact_of(false, net_head_ld(c.height, c.width, cout, ConvSums::kF16, c.sms)).flow2);
    }
  }
  // 1080p at half size (block 2 at 270 × 480) on the 4070 Ti, with f16 sums: the glue fuses, the head reads
  // stride 24.
  REQUIRE(block_glue_fuses(2, 270, 480, 24, ConvSums::kF16, 60));
  CHECK(net_head_ld(270, 480, 24, ConvSums::kF16, 60) == kernels::kTfixHeadCompactLd);
}

TEST_CASE("Native TemporalFix plan: stride 24 only with the fused glue, the fused head and f16 sums",
          "[gpu][tfix_plan]") {
  CHECK(head_in_ld(true, true, true, ConvSums::kF16) == 24);
  CHECK(head_in_ld(true, true, false, ConvSums::kF16) == 32);
  CHECK(head_in_ld(true, false, true, ConvSums::kF16) == 32);
  CHECK(head_in_ld(false, true, true, ConvSums::kF16) == 32);
  CHECK(head_in_ld(true, true, true, ConvSums::kMixed) == 32);
  CHECK(head_in_ld(true, true, true, ConvSums::kF32) == 32);
  // On every card and size, the compact window (X2 reduced to its flow, which only the fused level-2 glue
  // writes) never goes without that glue.
  constexpr std::array kSms{20, 24, 28, 30, 36, 46, 48, 60, 66, 76, 84, 128, 170};
  constexpr std::array<std::array<int, 2>, 8> kSizes{
      {{144, 128}, {180, 240}, {270, 480}, {360, 640}, {540, 960}, {1080, 1920}, {64, 96}, {16, 16}}};
  for (const int sms : kSms) {
    for (const auto& [h, w] : kSizes) {
      for (const ConvSums sums : {ConvSums::kF16, ConvSums::kMixed, ConvSums::kF32}) {
        for (const int cout : {24, 32}) {
          const bool glue2 = block_glue_fuses(2, h, w, cout, sums, sms);
          const kernels::TfixCompact compact =
              compact_of(block_glue_fuses(1, h, w, cout, sums, sms), head_in_ld(true, true, glue2, sums));
          INFO(w << "x" << h << ", " << sms << " SMs");
          CHECK((!compact.flow2 || glue2));
        }
      }
    }
  }
}

TEST_CASE("Native TemporalFix plan: the tile and split K fill two waves", "[gpu][tfix_plan]") {
  // Block 0 at 1/32 of a 1080p image on 60 SMs: few blocks, K split, never beyond one share per tap and
  // slice.
  const Shape coarse = shape_of(Kind::kHalf, 16, 48, 17, 30, kernels::kTfixSupports, ConvSums::kF16, 60);
  CHECK(coarse.ct == 16);
  CHECK(coarse.ksplit > 1);
  CHECK(coarse.ksplit <= (16 / coarse.kc) * 9);
  // A wide layer at full size: the widest tile, no split; 64 only with f16 sums.
  CHECK(shape_of(Kind::kSame, 64, 64, 270, 480, 6, ConvSums::kF16, 60).ct == 64);
  CHECK(shape_of(Kind::kSame, 64, 64, 270, 480, 6, ConvSums::kF32, 60).ct == 32);
  CHECK(shape_of(Kind::kSame, 64, 64, 270, 480, 6, ConvSums::kF16, 60).ksplit == 1);
  CHECK(shape_of(Kind::kImage, 16, 16, 4, 4, 1, ConvSums::kF16, 170).ksplit == 1);
}

TEST_CASE("Native TemporalFix plan: f16 sums unless the sums trial asks otherwise", "[gpu][tfix_plan]") {
  CHECK(sums_named("mixed") == ConvSums::kMixed);
  CHECK(sums_named("f16") == ConvSums::kF16);
  CHECK(sums_named("f32") == ConvSums::kF32);
  CHECK(sums_named("") == ConvSums::kF16);
  CHECK(sums_named("F32") == ConvSums::kF16);
}

}  // namespace
}  // namespace kirari::gpu::cuda::tfix_plan
