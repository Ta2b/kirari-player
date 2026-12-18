// CPU reference, in double, of fused RIFE's full-resolution glue (spec/rife_fused.h): each operator of the
// ONNX graph (DepthToSpace, half-pixel bilinear Resize, accumulated flow, grid, GridSample with aligned
// corners and repeated edges, Concat, input Resize of the next block, sigmoid mask, blend) is applied one
// after the other, without the kernels' shortcut (which only compute the flow and the warp on the two-by-two
// pixels that the next block's input Resize reads). No fp16 rounding. Tests:
// tests/unit/kernels/rife_fused_test.cpp; the CUDA kernels are compared against it
// (tests/unit/backend_cuda/rife_fused_test.cpp).
#pragma once

#include <vector>

#include "kernels/spec/rife_fused.h"

namespace kirari::kernels::ref {

// What the glue reads: RIFE's input (11 h × w planes, of which planes 7 to 10, the base grid, are not read:
// the warps' grid comes from the position in pixels), the encoding (8 planes) and the outputs Y_k of the
// blocks already computed (52 channels at half the block's input resolution), in block order.
struct RifeFusedState {
  RifeFusedPlan plan;
  int height = 0;
  int width = 0;
  std::vector<double> input;
  std::vector<double> encode;
  std::vector<std::vector<double>> y;
};

// Input X_k of block k: y[0..k-1] must be there (k = 0: none).
std::vector<double> rife_fused_block_input(const RifeFusedState& state, int k);

// The end of the network, once y[0..blocks-1] are known.
struct RifeFusedResult {
  std::vector<double> image;  // 3 h × w planes: blend of both warped images
  std::vector<double> flow;   // 4 planes: final flow
  std::vector<double> mask;   // 1 plane: mask after sigmoid
};
// warp: the one for both images at the end (RifeWarp, spec/rife_fused.h); the flow and the mask do not depend
// on it.
RifeFusedResult rife_fused_finish(const RifeFusedState& state, RifeWarp warp = RifeWarp::Bilinear);

}  // namespace kirari::kernels::ref
