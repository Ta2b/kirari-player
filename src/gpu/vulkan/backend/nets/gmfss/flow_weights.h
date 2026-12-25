// What the kernels of GMFlow read in buffers (kernels/glsl/gmflow_*.comp), packed on the host from the
// weights of GMFSS's pair (onnx/gmflow_*.h): float16, a matrix input by input, the weights of its 128 outputs
// side by side.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "onnx/gmflow_attention.h"
#include "onnx/gmflow_mlp_plan.h"
#include "onnx/gmflow_propagation_plan.h"

namespace kirari::gpu::vk::gmflow {

using Halves = std::vector<std::uint16_t>;
Halves halves_of(std::span<const float> values);

inline constexpr std::size_t kTokenBytes = std::size_t{onnx::kGmflowModel} * 2;

// The projections of a window attention where the tokens are their own keys and values, [output][input]: that
// of the keys goes into the queries' matrix, with scale and log2(e) (the kernels' weights are powers of two),
// that of the values into the merge's.
struct Folded {
  std::vector<float> queries;
  std::vector<float> merge;
};
Folded folded(const onnx::GmflowAttentionLayer& layer, float scale);
// Those of the propagation at an eighth, whose keys are projected from the queries: the tokens are the keys.
onnx::GmflowProjection folded(const onnx::GmflowPropagation& projections);

// What the attention of every card reads of a layer: these two matrices, then gamma and beta.
Halves attention_weights(const onnx::GmflowAttentionLayer& layer, float scale);

// The dense network: for each hidden unit, the weights of its 256 inputs (the token then the message), then
// those of the 128 outputs; then gamma and beta.
Halves mlp_weights(const onnx::GmflowMlpLayer& layer, int hidden);

// The propagation of the flow, the projection of the keys folded into that of the queries: the queries'
// matrix and their bias. At a quarter the keys are projected from the tokens and the outside of the image
// counts: what the bias of the keys adds to the scores follows, the weight of each channel of the token, then
// a float.
Halves global_weights(const onnx::GmflowPropagation& projections);
Halves local_weights(const onnx::GmflowPropagation& projections);

// The sine positions of a token in a window (GMFlow's position.py): 64 channels for each row, then 64 for
// each column.
Halves positions(int window_height, int window_width);

// The groups of 64 queries of a window attention on height × width tokens (gmflow_attention.comp, jobs).
std::vector<std::uint32_t> attention_jobs(int height, int width, int splits, bool shifted);

}  // namespace kirari::gpu::vk::gmflow
