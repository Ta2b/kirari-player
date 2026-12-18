// Sections: Convex upsampling; Global correlation; Local correlation; Scale changes.
//
// End of GMFlow at a quarter: input of the mask head and ×4 convex upsampling.

#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

// --- Agrandissement convexe ---

namespace kirari::gpu::cuda {

// features: [2][height*width][128] FP16. flow: [2][height*width][2] FP32, x then y. packed:
// [2][height*width][144] FP16, the two flow planes then the 128 features and the zero padding.
cudaError_t launch_gmflow_convex_input(cudaStream_t stream, const void* features, const float* flow,
                                       int height, int width, void* packed);

// mask: [2][height*width][9][4][4] FP16, 3×3 by rows then sub-pixel (y,x). flow: as above. output:
// [2][2][4*height][4*width] FP32; directions 0→1 then 1→0, and planes x then y. The softmax is in FP32.
// Outside the frame, a neighbour's flow is zero but its weight still counts.
cudaError_t launch_gmflow_convex(cudaStream_t stream, const void* mask, const float* flow, int height,
                                 int width, float* output);

}  // namespace kirari::gpu::cuda

// --- Global correlation ---

// Global matching and propagation at an eighth for native GMFlow (docs/engines.md).

namespace kirari::gpu::cuda {

// FP16 tokens [2][height × width][128] aligned on 16 bytes, out of the transformer. Returns both directions:
// FP32 flow [2][height × width][2], x then y, in pixels of this grid.
cudaError_t launch_gmflow_global_match(cudaStream_t stream, const void* tokens, int height, int width,
                                       void* flow, bool prefetch = false);

// query and keys are the FP16 projections of the tokens of the same direction, in the same layout. flow and
// out are FP32 flows in the matching layout, in two distinct regions.
cudaError_t launch_gmflow_global_propagate(cudaStream_t stream, const void* query, const void* keys,
                                           const void* flow, int height, int width, void* out,
                                           bool prefetch = false);

}  // namespace kirari::gpu::cuda

// --- Local correlation ---

// Local matching r=4 and 3×3 propagation, at GMFlow's quarter.

namespace kirari::gpu::cuda {

// Tokens [4][height × width][128] FP16: the two sources, then the two warped targets. Initial flow and output
// [2][height × width][2] FP32 xy, in quarter pixels. out can be initial.
cudaError_t launch_gmflow_local_match(cudaStream_t stream, const void* tokens, const void* initial,
                                      int height, int width, void* out, bool reference_match = false);

// Projections query and keys [2][height × width][128] FP16. Neighbours outside the frame are zero but take
// part in the softmax. The flows have the same layout as above, distinct regions.
cudaError_t launch_gmflow_local_propagate(cudaStream_t stream, const void* query, const void* keys,
                                          const void* flow, int height, int width, void* out);

}  // namespace kirari::gpu::cuda

// --- Scale changes ---

// Inputs of the two scales of GMFlow's transformer, from the backbone features.

namespace kirari::gpu::cuda {

// FP16 table of the positions of a window: height / splits rows of 64 channels of y, followed by width /
// splits rows of 64 channels of x. Zero size if the grid does not split.
std::size_t gmflow_position_bytes(int height, int width, int splits);
cudaError_t launch_gmflow_position(cudaStream_t stream, int height, int width, int splits, void* table);

// Features and tokens [2][height × width][128] FP16. The table matches this grid. With decimate, the quarter
// features are twice as wide and high as the tokens.
cudaError_t launch_gmflow_eighth_input(cudaStream_t stream, const void* features, const void* positions,
                                       int height, int width, int splits, void* tokens, bool decimate = false,
                                       bool swapped = false);

// height × width: quarter grid (double that of the coarse flow). The two FP32 xy flows upscaled ×2 with
// align_corners are written into quarter_flow, in the order 0→1, 1→0. tokens carries 4 frames [source 0,
// source 1, warped target 1, warped target 0] FP16, positions included. The regions are distinct and the FP16
// tensors aligned on 16 bytes. If swapped is true, the two feature frames are stored in reverse order.
cudaError_t launch_gmflow_quarter_input(cudaStream_t stream, const void* features, const void* coarse_flow,
                                        const void* positions, int height, int width, int splits,
                                        void* tokens, void* quarter_flow, bool swapped = false);

}  // namespace kirari::gpu::cuda
