// Contract of GMFSS Fortuna Union (docs/interpolation.md): the network cut into two ONNX graphs around the
// softmax splatting, which the backends run themselves (the only piece without an ONNX export). GMFSS runs
// at every instant.
//
// Taken from vsgmfss_fortuna 1.0.0 (HolyWu, MIT), GMFSS_union.py and softsplat.py:
//   reuse(): FeatureNet on both images, GMFlow in both directions at full flow, MetricNet
//            (tanh × 10);
//   forward(): six "soft" softsplats (images and features, three levels, two sides), RIFE's
//              IFNet at the instant, then GridNet;
//   softsplat_out: bilinear addition in FP32 through atomicAdd, normalization + 1e-7.
// The export: tools/gmfss/export_gmfss.py. Tests: tests/unit/kernels/gmfss_test.cpp.
#pragma once

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

// The images enter like RIFE's: RGB [0, 1] from the chain's conversion, padded to a multiple of 64 and
// centered (rife_geometry); the output is cropped the same way. vsgmfss stretches the image to the multiple
// of 64 instead of padding it: the window keeps its exact pixels here. The edge copies the image's nearest
// pixel, not RIFE's black: with the flow at half scale, the black leaked into the flow near the edge and
// darkened the first rows of each union image.
//
// The "pair" graph (once per strong pair):
//   input "frames", 1 × 6 × ph × pw: image a in RGB (planes 0-2), image b (planes 3-5);
//   outputs, for side k (0: from a, 1: from b) and level l (1, 2, 3, i.e. 1/2, 1/4 and 1/8 of
//   ph × pw):
//     "half{k}": the image downscaled by half (bilinear), 3 planes;
//     "feature{k}_1": the 64 features of level 1;
//     "source{k}_{l}", l = 2, 3: the splatted features, 128 and 192 planes;
//     "motion{k}_{l}": 3 planes, the flow fx, fy in level pixels and the metric z, all for t = 1
//                      (flow from a to b on side 0, from b to a on side 1).
// The "fusion" graph (once per intermediate image):
//   inputs "time" (1 × 1 × 1 × 1, the instant t), "half0", "half1", "warped{k}_{l}" (splatted at
//   the side's instant, gmfss_side_time): at level 1, 3 + 64 planes, the splatted image then the
//   splatted features (two splats of the same motion, each in its slice, which equals the splat
//   of the 67 planes: each plane is normalized by the weight of its own pixel); at levels 2 and 3,
//   splatted source{k}_{l};
//   output "out", 1 × 3 × ph × pw, clamped to [0, 1].
// The variable dimensions of both graphs are written "H", "W", "H/2", "W/8"…: the player sets them to the
// padded size before building the engine. Multiple of the padded size: 64, as in the reference
// (vsgmfss_fortuna). Both networks read the half images: GMFlow divides them by 8, then into two windows, or
// by 4, then into eight; the IFNet divides them by 32. 1280 × 768 and 1920 × 1088 for 720p and 1080p.
inline constexpr int kGmfssAlign = 64;
inline constexpr int kGmfssLevels = 3;
inline constexpr int kGmfssFramePlanes = 6;
inline constexpr int kGmfssImagePlanes = 3;
inline constexpr int kGmfssFeaturePlanes = 64;  // feature{k}_1

// Planes of warped{k}_{l} at level l from 1 to kGmfssLevels.
constexpr int gmfss_warped_channels(int level) {
  return level == 1 ? kGmfssImagePlanes + kGmfssFeaturePlanes : level == 2 ? 128 : 192;
}
inline constexpr int kGmfssMotionChannels = 3;

// Instant of side k: t from a, 1 − t from b.
constexpr float gmfss_side_time(int side, float t) {
  return side == 0 ? t : 1.0F - t;
}

// Softmax splatting at the side's instant s ("soft" softsplat): for each source pixel (x, y), in FP32,
//   z' = s · clamp(z, −kGmfssMetricLimit, kGmfssMetricLimit) (NaN: the lower bound);
//   X = x + s fx, Y = y + s fy (nothing if X or Y is not in ]−1, size[, NaN included);
//   x0 = ⌊X⌋, y0 = ⌊Y⌋; weights north-west (x0 + 1 − X)(y0 + 1 − Y), north-east (X − x0)(y0 + 1 − Y),
//   south-west (x0 + 1 − X)(Y − y0), south-east (X − x0)(Y − y0), each added only if its pixel is in
//   the plane;
//   accumulation of source_c × e^z' × weight in plane c and of e^z' × weight in the weight.
// Output: accumulated plane c / (accumulated weight + kGmfssNormalizeEpsilon). A pixel nothing reaches is 0.
// The order of the additions is free (atomics): the ports depart from the reference only by the roundings of
// this order.
inline constexpr float kGmfssNormalizeEpsilon = 1e-7F;

// The metric comes out of tanh × 10: e^z' stays in [e^-10, e^10], without overflow in FP32.
inline constexpr float kGmfssMetricLimit = 10.0F;

// The IFNet of the fusion (tools/gmfss/export_gmfss.py): four blocks of convolutions, which read the half
// images reduced by 8, 4, 2 then 1. Each adds what it finds to what those before found: the flows from the
// instant to both images, in pixels, and the mask that chooses between them, before its sigmoid.
//   X of block k, 1 × gmfss_ifnet_inputs(k) × H / r × W / r, r its reduction, the average of the four pixels
//   around the centre of each square of r × r: images a and b, moved by the flows past the first block, the
//   instant, then the mask and the four flows over r, past the first block too;
//   Y, 1 × 24 × H / 2r × W / 2r: six values for each pixel of X, in the order of a PixelShuffle: the four
//   flows, in pixels of X, the mask, and one that nothing reads.
// The image: a · s + b · (1 - s), both moved by the flows, s the sigmoid of the mask.
inline constexpr int kGmfssIfnetBlocks = 4;
inline constexpr int kGmfssIfnetOutputs = 24;
inline constexpr int kGmfssIfnetRead = 20;  // the first ones, of the flows and of the mask
constexpr int gmfss_ifnet_reduce(int block) {
  return 8 >> block;
}
constexpr int gmfss_ifnet_inputs(int block) {
  return block == 0 ? 7 : 12;
}

// The splats of the Vulkan fusion go through an index of each motion (kernels/glsl/gmfss_index.glsl): how
// many contributions to a pixel have a place of their own in it, then how many its sums count. A pixel that
// takes more, at least 256 sources, keeps the first ones to come: following them all could hold up the card
// for seconds.
inline constexpr int kGmfssListed = 12;
inline constexpr int kGmfssFollowed = 1024;

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
