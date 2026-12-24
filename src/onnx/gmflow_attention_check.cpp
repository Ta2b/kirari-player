// The plan of native GMFlow's attention checked again against what the kernels do
// (gmflow_attention_native.h).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "onnx/gmflow_attention_native.h"

namespace kirari::onnx {
namespace {

constexpr int kD = kGmflowModel;
constexpr float kFp16Max = 65504.0F;

std::unexpected<Refusal> missing(std::string detail) {
  return std::unexpected(
      Refusal{RefusalCode::ModelMismatch, "native GMFlow: attention plan: " + std::move(detail)});
}

// Weights at their size, which the kernels store in FP16 without making them infinite, and a finite
// LayerNorm.
bool layer_fits(const GmflowAttentionLayer& l) {
  const auto fp16 = [](float v) { return std::isfinite(v) && std::abs(v) <= kFp16Max; };
  const auto finite = [](float v) { return std::isfinite(v); };
  return l.qkv.size() == static_cast<std::size_t>(kGmflowQkv) * kD &&
         l.merge.size() == static_cast<std::size_t>(kD) * kD && l.gamma.size() == kD && l.beta.size() == kD &&
         std::ranges::all_of(l.qkv, fp16) && std::ranges::all_of(l.merge, fp16) &&
         std::ranges::all_of(l.gamma, finite) && std::ranges::all_of(l.beta, finite);
}

// An attention layer: the self reads q, k and v in its input and keeps the residual; the cross reads q at the
// output of its block's self, k and v at the block's input in the other half of the batch.
const char* attention_problem(const GmflowAttention& a, std::size_t index) {
  const GmflowAttnOp& op = a.ops[index];
  const std::size_t step = index % 3;
  const bool cross = step == 1;
  const auto layer = static_cast<std::size_t>(op.layer);
  if (step == 2 || op.layer != static_cast<int>(index / 3 * 2 + step) || layer >= a.layers.size() ||
      a.layers[layer].cross != cross || !layer_fits(a.layers[layer]))
    return "layer: one self then one cross per block, 128-channel weights in FP16, finite LayerNorm";
  if (op.other_half != cross || op.residual == cross)
    return "the self keeps the residual, the cross reads the other half of the batch";
  const int block_input = cross ? a.ops[index - 1].query : op.query;
  if (op.keys != block_input || (cross && op.query != a.ops[index - 1].out))
    return "k and v are read at the block input, q of the cross at the output of the self";
  return nullptr;
}

// An operation: what it reads is written, what it writes is new; the MLP closes the block of the self and the
// cross that precede it.
const char* op_problem(const GmflowAttention& a, std::size_t index, std::vector<bool>& written) {
  const GmflowAttnOp& op = a.ops[index];
  const auto readable = [&](int t) {
    return t >= 0 && t < a.tensors && written[static_cast<std::size_t>(t)];
  };
  if (op.out < 0 || op.out >= a.tensors || written[static_cast<std::size_t>(op.out)])
    return "writes a tensor already written";
  if (op.kind == GmflowAttnOpKind::kMlp) {
    if (index % 3 != 2 || !readable(op.query) || !readable(op.message) || op.query != a.ops[index - 2].out ||
        op.message != a.ops[index - 1].out)
      return "the MLP reads the output of the self and the message of its block's cross";
  } else {
    if (!readable(op.query) || !readable(op.keys)) return "reads a tensor not yet written";
    if (const char* why = attention_problem(a, index); why != nullptr) return why;
  }
  written[static_cast<std::size_t>(op.out)] = true;
  return nullptr;
}

}  // namespace

std::expected<void, Refusal> gmflow_attention_check(const GmflowAttention& a) {
  if (!(a.scale > 0.F) || !(a.epsilon > 0.F) || !(a.mask < 0.F) || !std::isfinite(a.mask))
    return missing("factor, ε or mask");
  for (const auto& block : a.centres)
    if (!std::ranges::all_of(block, [](float v) { return std::abs(v) <= kFp16Max; }))
      return missing("centres");
  for (const int s : a.splits) {
    if (s < 1 || s > 64) return missing("windows per side");
  }
  if (a.layers.size() != static_cast<std::size_t>(kGmflowLayers) ||
      a.ops.size() != 3 * static_cast<std::size_t>(kGmflowBlocks) || a.input < 0 || a.input >= a.tensors)
    return missing("six blocks of three operations expected");
  std::vector<bool> written(static_cast<std::size_t>(a.tensors), false);
  written[static_cast<std::size_t>(a.input)] = true;
  for (std::size_t i = 0; i < a.ops.size(); ++i) {
    if (const char* why = op_problem(a, i, written); why != nullptr)
      return missing(std::format("operation {}: {}", i, why));
  }
  if (a.output != a.ops.back().out) return missing("the output is not the last block's");
  return {};
}

}  // namespace kirari::onnx
