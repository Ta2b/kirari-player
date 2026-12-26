// The kernels of the native NeuFlow besides its convolutions (docs/cuda-kernels.md). Reference: NeuFlow v2
// (arXiv 2408.10161); its graph, tools/gmfss/neuflow_graph.py. A cell is a pixel of a scale; the tensors are
// FP16 by cells, [row][column][channel], the flows FP32, [cell][x, y]. "Both" stands for the two images, or
// the two directions, one after the other. C++20: read by nvcc too.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda::neuflow {

// height × width cells.
struct Cells {
  int height = 0, width = 0;
  constexpr int count() const { return height * width; }
};

// --- Images ---

// What the first convolutions read, of an image of three FP16 planes, eighth the cells of 8 × 8 pixels:
//   pooled: [eighth][64], the 4 × 4 pixels of the half, the 2 × 2 of the quarter (12 channels), then zeros;
//   coarse: [sixteenth][64], the 2 × 2 pixels of the eighth (12 channels), then zeros;
//   pixels: [eighth][192], the 8 × 8 of the image.
inline constexpr int kPooled = 64, kCoarsePooled = 64;
cudaError_t launch_cells(cudaStream_t stream, const void* image, Cells eighth, void* pooled, void* coarse,
                         void* pixels);
// The features of the eighth by cells of 2 × 2: [sixteenth][768].
cudaError_t launch_fold(cudaStream_t stream, const void* fine, Cells eighth, void* folded);

// --- Attention, at a sixteenth ---

// The tokens of both images from the 190 features of each, and their place: [2][cells][192].
cudaError_t launch_tokens(cudaStream_t stream, const std::array<const void*, 2>& coarse, Cells cells,
                          void* tokens);
// Each token of an image over all those of the other. projected: [2][cells][query, key, value of 192].
cudaError_t allow_attend();
cudaError_t launch_attend(cudaStream_t stream, const void* projected, Cells cells, void* out, int sms);
// joined: [2][cells][the token, its message normalised].
cudaError_t launch_join(cudaStream_t stream, const void* tokens, const void* message, const float* gain,
                        const float* offset, Cells cells, void* joined);
// tokens += update, normalised.
cudaError_t launch_add(cudaStream_t stream, const void* update, const float* gain, const float* offset,
                       Cells cells, void* tokens);
// values FP16 values, in place.
cudaError_t launch_gelu(cudaStream_t stream, void* data, std::int64_t values);
// tokens · scale + shift: context [2][cells][64], after a ReLU, and features [2][cells][128].
cudaError_t launch_leave(cudaStream_t stream, const void* tokens, const float* scale, const float* shift,
                         Cells cells, void* context, void* features);

// --- Refinements ---

// What an iteration reads, [2][cells][192]: the state, the 81 correlations around where the flow leads, the
// flow, then zeros. last: what the iteration before left for each direction, [cells][stride]: the state, to
// be clamped, then the correction, which flow receives; null before the first one. features: of each image,
// [cells][128].
inline constexpr int kMoving = 192;
struct LookUp {
  std::array<const void*, 2> features{};
  std::array<const void*, 2> last{};
  int stride = 0;
};
cudaError_t launch_look_up(cudaStream_t stream, const LookUp& from, Cells cells, float* flow, void* moving);
// From the sixteenth to the eighth: the last correction added to flow, twice the flow, and the features of
// both scales side by side, [2][eighth][128 of the eighth, 128 of the sixteenth]; the contexts likewise, [64,
// 64].
struct Descent {
  std::array<const void*, 2> fine{};  // of each image, [eighth][192]
  std::array<const void*, 2> last{};
  int stride = 0;
  const void* features = nullptr;
  const void* context = nullptr;
  const float* flow = nullptr;
};
cudaError_t launch_descend(cudaStream_t stream, const Descent& from, Cells eighth, void* features,
                           void* context, float* flow);

// --- Upsampling ---

// The last correction added to flow, and the flow for the convolutions of the mask: [2][cells][64], x and y
// then zeros.
inline constexpr int kMaskFlow = 64;
cudaError_t launch_mask_flow(cudaStream_t stream, const std::array<const void*, 2>& last, int stride,
                             Cells cells, float* flow, void* out);
// Each pixel mixes the nine flows around its cell. logits: [2][cells][nine times 64]; out: [2][x, y][8 ·
// height][8 · width] FP32.
cudaError_t launch_expand(cudaStream_t stream, const void* logits, const float* flow, Cells cells,
                          float* out);

}  // namespace kirari::gpu::cuda::neuflow
