// The MLP of the cross-attention layers of GMFlow's transformer, read for the native kernel of the CUDA
// backend (docs/engines.md). The nodes are found by their names in the ONNX pair that
// tools/gmfss/export_gmfss.py exports ("/flownet/transformer/layers.<i>/cross_attn_ffn/mlp/mlp.0/MatMul", …;
// suffix "_1" at the transformer's second call, the quarter), the LayerNorm's scale and offset by theirs
// ("gmfss.flownet.transformer.layers.<i>.cross_attn_ffn.norm2.weight"); the weights of the two MatMuls, which
// the export renames ("onnx::MatMul_…", an Identity at the second call), by their node's input. The rest of
// the path (Concat, GELU, residual) is followed edge by edge: another graph gives itself away by a name, a
// shape, an attribute, a constant or one reader too many.
#pragma once

#include <cstddef>
#include <expected>
#include <span>

#include "core/types.h"
#include "onnx/gmflow_mlp_plan.h"

namespace kirari::onnx {

// The six layers and their twelve uses (eighth then quarter). Refused: ModelUnreadable (unreadable ONNX),
// ModelMismatch (a node, a shape, an attribute or a constant the kernel does not do, with its name).
std::expected<GmflowMlp, Refusal> gmflow_mlp(std::span<const std::byte> pair);

// Does the MLP hold for the kernel? 128 channels, a hidden layer in slices of 64 (4096 at most), finite
// weights representable in FP16, LayerNorms with positive ε, each use on a layer that exists, once per
// (scale, layer). ModelMismatch refusal.
std::expected<void, Refusal> gmflow_mlp_check(const GmflowMlp& mlp);

}  // namespace kirari::onnx
