// Operations of GMFlow's transformer (GMFSS's "pair" graph): MatMul with broadcast batches, Softmax, and
// layer and instance normalizations. Computed in FP32, like the rest of the interpreter; the gap to
// onnxruntime is measured on the exported pair (tools/gmfss/export_gmfss.py).
#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <utility>

#include "lower/graph.h"
#include "lower/op_impl.h"
#include "lower/op_util.h"

namespace kirari::lower::detail {
namespace {

// The batch axes of a MatMul (all but the last two), broadcast numpy-style.
Dims batch_of(const Dims& dims) {
  return Dims(dims.begin(), dims.end() - 2);
}

// Size of the normalized block and number of blocks: the axes [first, rank) for LayerNormalization and
// Softmax.
std::pair<std::size_t, std::size_t> blocks(const Dims& dims, std::size_t first) {
  std::size_t inner = 1;
  for (std::size_t a = first; a < dims.size(); ++a) inner *= static_cast<std::size_t>(dims[a]);
  const std::size_t count = element_count(dims);
  return {inner, inner == 0 ? 0 : count / inner};
}

// Softmax along an axis: each line of the axis, shifted by its maximum so that the exponential does not
// overflow.
void softmax(const Value& x, Value& out, std::size_t axis) {
  const std::size_t stride = row_strides(x.dims)[axis];
  const auto length = static_cast<std::size_t>(x.dims[axis]);
  const std::size_t outer = length == 0 ? 0 : element_count(x.dims) / (length * stride);
  for (std::size_t o = 0; o < outer; ++o) {
    for (std::size_t inner = 0; inner < stride; ++inner) {
      const std::size_t base = (o * length * stride) + inner;
      float top = -std::numeric_limits<float>::infinity();
      for (std::size_t k = 0; k < length; ++k) top = std::max(top, x.f[base + (k * stride)]);
      float sum = 0.0F;
      for (std::size_t k = 0; k < length; ++k) {
        const float e = std::exp(x.f[base + (k * stride)] - top);
        out.f[base + (k * stride)] = e;
        sum += e;
      }
      for (std::size_t k = 0; k < length; ++k) out.f[base + (k * stride)] /= sum;
    }
  }
}

// Mean and variance (biased, like ONNX) of n values starting at at, with stride step.
std::pair<float, float> moments(const std::vector<float>& f, std::size_t at, std::size_t n) {
  double sum = 0.0;
  for (std::size_t k = 0; k < n; ++k) sum += f[at + k];
  const double mean = sum / static_cast<double>(n);
  double var = 0.0;
  for (std::size_t k = 0; k < n; ++k) var += (f[at + k] - mean) * (f[at + k] - mean);
  return {static_cast<float>(mean), static_cast<float>(var / static_cast<double>(n))};
}

}  // namespace

// --- MatMul ---

Inferred infer_mat_mul(const Node& node, std::span<const Operand> in) {
  for (std::size_t k = 0; k < 2; ++k) {
    if (auto ok = expect_float(node, in[k], "un facteur"); !ok) return std::unexpected(ok.error());
    if (in[k].dims->size() < 2) return unsupported_error(node, "facteurs de rang 1");
  }
  if (in[0].type != in[1].type) return graph_error(node, "facteurs de types différents");
  const Dims& a = *in[0].dims;
  const Dims& b = *in[1].dims;
  if (a.back() != b[b.size() - 2])
    return shape_error(node, std::format("{} × {} incompatibles", format_dims(a), format_dims(b)));
  auto batch = broadcast_dims(node, batch_of(a), batch_of(b));
  if (!batch) return std::unexpected(batch.error());
  Dims out = std::move(*batch);
  out.push_back(a[a.size() - 2]);
  out.push_back(b.back());
  return std::vector<OutputInfo>{{.type = in[0].type, .dims = std::move(out)}};
}

Evaluated eval_mat_mul(const Node& /*node*/, std::span<const Value* const> in,
                       std::span<const OutputInfo> outs) {
  const Value& a = *in[0];
  const Value& b = *in[1];
  Value out = make_output(outs[0]);
  const auto m = static_cast<std::size_t>(a.dims[a.dims.size() - 2]);
  const auto k = static_cast<std::size_t>(a.dims.back());
  const auto n = static_cast<std::size_t>(b.dims.back());
  const Dims batch = batch_of(out.dims);
  const std::vector<std::size_t> sa = broadcast_strides(batch_of(a.dims), batch);
  const std::vector<std::size_t> sb = broadcast_strides(batch_of(b.dims), batch);
  for_each_index(batch, [&](std::span<const std::int64_t> index, std::size_t pos) {
    std::size_t ia = 0;
    std::size_t ib = 0;
    for (std::size_t d = 0; d < index.size(); ++d) {
      ia += static_cast<std::size_t>(index[d]) * sa[d];
      ib += static_cast<std::size_t>(index[d]) * sb[d];
    }
    const float* pa = a.f.data() + (ia * m * k);
    const float* pb = b.f.data() + (ib * k * n);
    float* po = out.f.data() + (pos * m * n);
    for (std::size_t r = 0; r < m; ++r) {
      for (std::size_t c = 0; c < n; ++c) {
        float sum = 0.0F;
        for (std::size_t j = 0; j < k; ++j) sum += pa[(r * k) + j] * pb[(j * n) + c];
        po[(r * n) + c] = sum;
      }
    }
  });
  return std::vector<Value>{std::move(out)};
}

// --- Softmax and normalizations ---

Inferred infer_normalize(const Node& node, std::span<const Operand> in) {
  if (auto ok = expect_float(node, in[0], "l'entrée"); !ok) return std::unexpected(ok.error());
  auto attrs = attrs_of<NormAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  const Dims& x = *in[0].dims;
  if (node.op == OpKind::InstanceNormalization) {
    if (x.size() < 3) return shape_error(node, "rang 3 au moins (N, C, …)");
    for (std::size_t k = 1; k < 3; ++k) {
      if (in[k].type != in[0].type || *in[k].dims != Dims{x[1]})
        return shape_error(node, "échelle et biais d'un élément par canal");
    }
  } else {
    auto axis = normalize_axis(node, (*attrs)->axis, x.size());
    if (!axis) return std::unexpected(axis.error());
    // Before opset 13, Softmax normalizes x[axis:] as a single block; only the case where this block is the
    // axis itself (the following ones of size 1) is computed as today.
    if ((*attrs)->flattened && std::any_of(x.begin() + static_cast<std::ptrdiff_t>(*axis) + 1, x.end(),
                                           [](std::int64_t d) { return d != 1; }))
      return shape_error(node, "Softmax d'avant l'opset 13 sur plusieurs axes : non pris en charge");
    if (node.op == OpKind::LayerNormalization) {
      // The scale and the bias broadcast over x[axis:]: another rank, size or type would make eval_normalize
      // read outside their values.
      const Dims tail(x.begin() + static_cast<std::ptrdiff_t>(*axis), x.end());
      for (std::size_t k = 1; k < 3; ++k) {
        if (!present(in, k)) continue;
        const Dims& d = *in[k].dims;
        bool spread = d.size() <= tail.size();
        for (std::size_t j = 0; spread && j < d.size(); ++j)
          spread = d[j] == 1 || d[j] == tail[tail.size() - d.size() + j];
        if (in[k].type != in[0].type || !spread)
          return shape_error(node,
                             "échelle et biais du type de l'entrée, diffusables sur les axes normalisés");
      }
    }
  }
  return std::vector<OutputInfo>{{.type = in[0].type, .dims = x}};
}

Evaluated eval_normalize(const Node& node, std::span<const Value* const> in,
                         std::span<const OutputInfo> outs) {
  const Value& x = *in[0];
  auto attrs = attrs_of<NormAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  const float epsilon = (*attrs)->epsilon;
  Value out = make_output(outs[0]);
  if (node.op == OpKind::Softmax) {
    auto axis = normalize_axis(node, (*attrs)->axis, x.dims.size());
    if (!axis) return std::unexpected(axis.error());
    softmax(x, out, *axis);
    return std::vector<Value>{std::move(out)};
  }
  if (node.op == OpKind::InstanceNormalization) {
    // Each (batch, channel) normalized over its pixels, then the channel's scale and bias.
    const auto channels = static_cast<std::size_t>(x.dims[1]);
    const auto [plane, count] = blocks(x.dims, 2);
    for (std::size_t p = 0; p < count; ++p) {
      const auto [mean, var] = moments(x.f, p * plane, plane);
      const float inv = 1.0F / std::sqrt(var + epsilon);
      const float scale = in[1]->f[p % channels];
      const float bias = in[2]->f[p % channels];
      for (std::size_t k = 0; k < plane; ++k)
        out.f[(p * plane) + k] = ((x.f[(p * plane) + k] - mean) * inv * scale) + bias;
    }
    return std::vector<Value>{std::move(out)};
  }
  // LayerNormalization: the axes [axis, rank) normalized together; scale and bias broadcast over this block.
  auto axis = normalize_axis(node, (*attrs)->axis, x.dims.size());
  if (!axis) return std::unexpected(axis.error());
  const Dims tail(x.dims.begin() + static_cast<std::ptrdiff_t>(*axis), x.dims.end());
  const std::vector<std::size_t> ss = broadcast_strides(in[1]->dims, tail);
  const bool has_bias = in.size() > 2 && in[2] != nullptr;
  const std::vector<std::size_t> sb =
      has_bias ? broadcast_strides(in[2]->dims, tail) : std::vector<std::size_t>{};
  const auto [inner, count] = blocks(x.dims, *axis);
  for (std::size_t p = 0; p < count; ++p) {
    const auto [mean, var] = moments(x.f, p * inner, inner);
    const float inv = 1.0F / std::sqrt(var + epsilon);
    for_each_index(tail, [&](std::span<const std::int64_t> index, std::size_t pos) {
      std::size_t is = 0;
      std::size_t ib = 0;
      for (std::size_t d = 0; d < index.size(); ++d) {
        is += static_cast<std::size_t>(index[d]) * ss[d];
        if (has_bias) ib += static_cast<std::size_t>(index[d]) * sb[d];
      }
      const float y = (x.f[(p * inner) + pos] - mean) * inv * in[1]->f[is];
      out.f[(p * inner) + pos] = has_bias ? y + in[2]->f[ib] : y;
    });
  }
  return std::vector<Value>{std::move(out)};
}

}  // namespace kirari::lower::detail
