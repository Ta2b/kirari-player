// The plan of TemporalFix's convolutions (nets/tfix/tfix_plan.h), without CUDA, for other cards than the one
// the parity tests run on: it depends on the SM count.
#include "gpu/nvidia/nets/tfix/tfix_plan.h"

#include <catch2/catch_test_macros.hpp>

#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda::tfix_plan {
namespace {

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}

// The first layer of block 2 as TfixNativeNet plans it: 26 channels at stride 32, convolution of stride 2,
// the six supports in one batch; first_cout: the width of the model's first layer.
constexpr Shape first_of_block2(int height, int width, int first_cout, int sms) {
  const kernels::TfixDims x = kernels::tfix_block_x(2, height, width);
  return shape_of(Kind::kHalf, kernels::tfix_in_ld(kernels::kTfixX, true), pad16(first_cout),
                  (x.height - 1) / 2 + 1, (x.width - 1) / 2 + 1, kernels::kTfixSupports, ConvSums::kF16, sms);
}

TEST_CASE("Native TemporalFix plan: a first layer that splits K leaves its glue apart", "[gpu][tfix_plan]") {
  // An RTX 4070 Ti (60 SMs) on a 128 × 144 network, an RTX 5090 (170 SMs) on a 240 × 180 one (a 480 × 360
  // source at half size).
  struct Case {
    int height, width, sms;
  };
  for (const Case c : {Case{144, 128, 60}, Case{180, 240, 170}}) {
    for (const int cout : {24, 32}) {
      INFO(c.width << "x" << c.height << ", " << c.sms << " SMs, block 2 first width " << cout);
      const Shape shape = first_of_block2(c.height, c.width, cout, c.sms);
      CHECK(shape.ksplit > 1);
      CHECK_FALSE(glue_fuses(Kind::kHalf, 32, shape, false));
    }
  }
  // 1080p at half size on the 4070 Ti: the glue fuses, unless the layer has another shape.
  const Shape shape = first_of_block2(540, 960, 24, 60);
  CHECK(glue_fuses(Kind::kHalf, 32, shape, false));
  CHECK_FALSE(glue_fuses(Kind::kHalf, 32, shape, true));
  CHECK_FALSE(glue_fuses(Kind::kSame, 32, shape, false));
  CHECK_FALSE(glue_fuses(Kind::kHalf, 48, shape, false));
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
