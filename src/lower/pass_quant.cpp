// Fusion of symmetric INT8 Q/DQ patterns around convolutions (passes.h, fuse_int8_convs).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "lower/graph.h"
#include "lower/ops.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

bool scalar_positive_scale(const Graph& graph, TensorId id, float& out) {
  if (id == kNoTensor) return false;
  const Tensor& t = graph.tensors[id];
  if (t.kind != TensorKind::Constant || t.value.type == DataType::I64 || t.value.type == DataType::I8)
    return false;
  if (t.value.f.size() != 1) return false;
  const float s = t.value.f[0];
  if (!(s > 0.0F) || !std::isfinite(s)) return false;
  out = s;
  return true;
}

bool symmetric_zero_point(const Graph& graph, const Node& node) {
  if (node.inputs.size() < 3 || node.inputs[2] == kNoTensor) return true;
  const Tensor& zp = graph.tensors[node.inputs[2]];
  if (zp.kind != TensorKind::Constant || zp.value.type != DataType::I8) return false;
  return std::ranges::all_of(zp.value.i, [](std::int64_t v) { return v == 0; });
}

bool is_qdq_conv_eligible(const Graph& graph, const Node& conv, const ConvAttrs& attrs) {
  if (attrs.group != 1 || attrs.epilogue.gate || attrs.epilogue.space != 0) return false;
  if (conv.inputs.size() <= kConvW || conv.inputs[kConvW] == kNoTensor) return false;
  const Tensor& w = graph.tensors[conv.inputs[kConvW]];
  if (!w.known || w.dims.size() != 4) return false;
  return w.dims[0] >= 16 && w.dims[1] >= 16;
}

}  // namespace

int fuse_int8_convs(Graph& graph) {
  int fused = 0;

  // 1. Fold constant DequantizeLinear(W_i8, w_scale) into FP32 constant weights so existing weight/bias
  // passes continue to work and the Vulkan INT8 Conv kernel can re-quantize per output channel.
  std::vector<Node> kept;
  kept.reserve(graph.nodes.size());
  for (Node& node : graph.nodes) {
    bool folded = false;
    if (node.op == OpKind::DequantizeLinear && node.inputs.size() >= 2) {
      const Tensor& x = graph.tensors[node.inputs[0]];
      const Tensor& s = graph.tensors[node.inputs[1]];
      if (x.kind == TensorKind::Constant && s.kind == TensorKind::Constant &&
          symmetric_zero_point(graph, node)) {
        std::vector<const Value*> ops{&x.value, &s.value};
        if (node.inputs.size() > 2 && node.inputs[2] != kNoTensor)
          ops.push_back(&graph.tensors[node.inputs[2]].value);
        auto out = evaluate(node, ops);
        if (out && !out->empty()) {
          Tensor& y = graph.tensors[node.outputs[0]];
          y.kind = TensorKind::Constant;
          y.type = (*out)[0].type;
          y.dims = (*out)[0].dims;
          y.known = true;
          y.value = std::move((*out)[0]);
          ++fused;
          folded = true;
        }
      }
    }
    if (!folded) kept.push_back(std::move(node));
  }
  graph.nodes = std::move(kept);

  std::vector<std::size_t> producer(graph.tensors.size(), kNoNode);
  std::vector<std::size_t> users(graph.tensors.size(), 0);
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    const Node& node = graph.nodes[n];
    for (const TensorId id : node.outputs) producer[id] = n;
    for (const TensorId id : node.inputs) {
      if (id != kNoTensor) ++users[id];
    }
  }
  for (const TensorId id : graph.outputs) ++users[id];

  // 2. Fuse DequantizeLinear(x_i8, s_x) -> Conv -> [QuantizeLinear(y, s_y)] into native I8 Conv.
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    Node& conv = graph.nodes[n];
    if (conv.op != OpKind::Conv) continue;
    auto* attrs = std::get_if<ConvAttrs>(&conv.attrs);
    if (attrs == nullptr || attrs->in_scale > 0.0F) continue;
    if (!is_qdq_conv_eligible(graph, conv, *attrs)) continue;

    const TensorId x_id = conv.inputs[kConvX];
    if (x_id == kNoTensor) continue;
    const std::size_t dq_idx = producer[x_id];
    if (dq_idx == kNoNode) continue;
    const Node& dq = graph.nodes[dq_idx];
    if (dq.op != OpKind::DequantizeLinear || dq.inputs.size() < 2) continue;
    if (!symmetric_zero_point(graph, dq)) continue;
    float in_scale = 0.0F;
    if (!scalar_positive_scale(graph, dq.inputs[1], in_scale)) continue;
    const TensorId qx_id = dq.inputs[0];
    if (graph.tensors[qx_id].type != DataType::I8) continue;

    conv.inputs[kConvX] = qx_id;
    attrs->in_scale = in_scale;
    graph.tensors[qx_id].quant.scale = in_scale;
    ++users[qx_id];
    --users[x_id];
    ++fused;

    // 3. If the Conv's output feeds a single QuantizeLinear(y, s_y), fuse it to keep VRAM in INT8.
    const TensorId y_id = conv.outputs[0];
    if (users[y_id] != 1) continue;
    for (std::size_t m = n + 1; m < graph.nodes.size(); ++m) {
      Node& q = graph.nodes[m];
      if (q.op != OpKind::QuantizeLinear || q.inputs.size() < 2 || q.inputs[0] != y_id) continue;
      if (!symmetric_zero_point(graph, q)) break;
      float out_scale = 0.0F;
      if (!scalar_positive_scale(graph, q.inputs[1], out_scale)) break;
      const TensorId qy_id = q.outputs[0];
      attrs->out_scale = out_scale;
      Tensor& y_tensor = graph.tensors[y_id];
      y_tensor.type = DataType::I8;
      y_tensor.quant.scale = out_scale;
      // Rewrite all consumers of qy_id to read y_id directly, turning q into dead code.
      for (Node& consumer : graph.nodes) {
        for (TensorId& in_id : consumer.inputs) {
          if (in_id == qy_id) in_id = y_id;
        }
      }
      for (TensorId& out_id : graph.outputs) {
        if (out_id == qy_id) out_id = y_id;
      }
      ++fused;
      break;
    }
  }

  if (fused > 0) (void)eliminate_dead_code(graph);
  return fused;
}

}  // namespace kirari::lower
