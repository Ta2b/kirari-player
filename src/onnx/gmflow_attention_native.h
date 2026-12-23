// The attention layers of GMFlow's transformer read for the native kernels (docs/engines.md): the q, k, v
// projections and the merge by the names of their MatMuls ("/flownet/transformer/layers.<b>/<layer>/
// q_proj/MatMul", weights without a name of their own in the export), the LayerNorms by their initializers
// ("gmfss.flownet.transformer.layers.<b>.<layer>.norm1.*"), and everything that links them in the graph: the
// 1/√d factor, the Softmax, the windows (Reshape and Transpose of split_feature), Swin's shift (Concat of two
// Slices) and its mask, the cross-attention's target (the other half of the batch at the block's input), the
// residual. The graph is read at both scales (nodes suffixed "_1" at a quarter): same weights, windows read.
#pragma once

#include <cstddef>
#include <expected>
#include <span>

#include "core/types.h"
#include "onnx/gmflow_attention.h"

namespace kirari::onnx {

// The twelve layers and the plan of the six blocks. The pair can be in FP16 or in FP32. Refused:
// ModelUnreadable (unreadable ONNX), ModelMismatch (a name, a shape, an attribute or a link the kernels do
// not do, with its name).
std::expected<GmflowAttention, Refusal> gmflow_attention(std::span<const std::byte> pair);

// Does the plan hold for the kernels? Weights of 128 channels, finite and representable in FP16 (the kernels
// store them in FP16), a finite LayerNorm, a self then a cross per block, each operation reads tensors
// already written and writes a new tensor, the self keeps the residual and reads q, k, v in the same tensor,
// the cross reads k and v at the block's input in the other half of the batch, the MLP closes the block.
// ModelMismatch refusal.
std::expected<void, Refusal> gmflow_attention_check(const GmflowAttention& attention);

}  // namespace kirari::onnx
