// Element-wise operations: binary with broadcasting, activations, Clip, Cast.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>

#include "kernels/ref/half.h"
#include "lower/graph.h"
#include "lower/op_impl.h"
#include "lower/op_util.h"

namespace kirari::lower::detail {
namespace {

// Calls fn(output position, position in a, position in b).
template <class Fn>
void for_each_pair(const Dims& a, const Dims& b, const Dims& out, Fn&& fn) {
  const std::vector<std::size_t> sa = broadcast_strides(a, out);
  const std::vector<std::size_t> sb = broadcast_strides(b, out);
  for_each_index(out, [&](std::span<const std::int64_t> index, std::size_t pos) {
    std::size_t ia = 0;
    std::size_t ib = 0;
    for (std::size_t k = 0; k < index.size(); ++k) {
      ia += static_cast<std::size_t>(index[k]) * sa[k];
      ib += static_cast<std::size_t>(index[k]) * sb[k];
    }
    fn(pos, ia, ib);
  });
}

float apply_float(OpKind op, float a, float b) {
  switch (op) {
    case OpKind::Add:
      return a + b;
    case OpKind::Sub:
      return a - b;
    case OpKind::Mul:
      return a * b;
    case OpKind::Div:
      return a / b;
    case OpKind::Mod:
      return std::fmod(a, b);
    case OpKind::Pow:
      return std::pow(a, b);
    default:  // PRelu
      return a < 0.0F ? a * b : a;
  }
}

// Does the product overflow int64? Computed modulo 2^64 (without UB), then checked by division: outside 0 and
// -1, r / b == a exactly when nothing overflowed.
bool product_overflows(std::int64_t a, std::int64_t b) {
  constexpr std::int64_t kMin = std::numeric_limits<std::int64_t>::min();
  if (a == 0 || b == 0) return false;
  if (a == -1 || b == -1) return a == kMin || b == kMin;
  const auto r = static_cast<std::int64_t>(static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b));
  return r / b != a;
}

// Integer arithmetic of shapes: an overflow is refused, never wrapped.
std::expected<std::int64_t, Refusal> apply_int(const Node& node, std::int64_t a, std::int64_t b, bool fmod) {
  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
  constexpr std::int64_t kMin = std::numeric_limits<std::int64_t>::min();
  switch (node.op) {
    case OpKind::Add:
      if ((b > 0 && a > kMax - b) || (b < 0 && a < kMin - b))
        return graph_error(node, "integer addition that overflows");
      return a + b;
    case OpKind::Sub:
      if ((b < 0 && a > kMax + b) || (b > 0 && a < kMin + b)) {
        return graph_error(node, "integer subtraction that overflows");
      }
      return a - b;
    case OpKind::Mul:
      if (product_overflows(a, b)) return graph_error(node, "integer product that overflows");
      return a * b;
    default:
      break;
  }
  if (b == 0) return graph_error(node, "integer division by zero");
  if (a == std::numeric_limits<std::int64_t>::min() && b == -1) {
    if (node.op == OpKind::Div) return graph_error(node, "integer division that overflows");
    return 0;
  }
  if (node.op == OpKind::Div) return a / b;
  const std::int64_t r = a % b;
  // fmod = 0: the remainder takes the divisor's sign, as in Python.
  if (!fmod && r != 0 && ((r < 0) != (b < 0))) return r + b;
  return r;
}

bool fmod_of(const Node& node) {
  const auto* attrs = std::get_if<ModAttrs>(&node.attrs);
  return attrs != nullptr && attrs->fmod;
}

// NaN rule of the activations: Relu and Clip mask a NaN (to 0, to lo: x > 0 and fmax reject it), LeakyRelu,
// Sigmoid and Tanh propagate it. ONNX does not fix the behavior; this choice is the test reference's, and the
// GLSL kernels must follow it.
float activate(const Node& node, float x, float lo, float hi) {
  switch (node.op) {
    case OpKind::Relu:
      return x > 0.0F ? x : 0.0F;
    case OpKind::LeakyRelu: {
      const auto* attrs = std::get_if<LeakyReluAttrs>(&node.attrs);
      return x < 0.0F ? x * (attrs != nullptr ? attrs->alpha : 0.01F) : x;
    }
    case OpKind::Sigmoid:
      return 1.0F / (1.0F + std::exp(-x));
    case OpKind::Tanh:
      return std::tanh(x);
    case OpKind::Reciprocal:
      return 1.0F / x;
    case OpKind::Abs:
      return std::fabs(x);
    case OpKind::Neg:
      return -x;
    case OpKind::Sin:
      return std::sin(x);
    case OpKind::Cos:
      return std::cos(x);
    case OpKind::Erf:
      return std::erf(x);
    case OpKind::Clip:
      return std::fmin(std::fmax(x, lo), hi);
    default:  // Identity
      return x;
  }
}

// Clip bound: optional scalar, ±infinity if absent.
std::expected<float, Refusal> clip_bound(const Node& node, std::span<const Value* const> in,
                                         std::size_t index, float absent) {
  if (index >= in.size() || in[index] == nullptr) return absent;
  if (in[index]->f.size() != 1) return graph_error(node, "the bounds of Clip are scalars");
  return in[index]->f[0];
}

std::expected<Value, Refusal> cast(const Node& node, const Value& in, DataType to, bool boolean) {
  Value out = make_value(to, in.dims);
  if (boolean) {  // ONNX: non-zero is true
    for (std::size_t k = 0; k < out.i.size(); ++k)
      out.i[k] = in.type == DataType::I64 ? std::int64_t{in.i[k] != 0} : std::int64_t{in.f[k] != 0.0F};
    return out;
  }
  if (in.type == DataType::I64) {
    if (to == DataType::I64) return in;
    for (std::size_t k = 0; k < in.i.size(); ++k) {
      const auto value = static_cast<float>(in.i[k]);
      out.f[k] = to == DataType::F16 ? kernels::ref::round_to_half(value) : value;
    }
    return out;
  }
  if (to != DataType::I64) {
    for (std::size_t k = 0; k < in.f.size(); ++k)
      out.f[k] = to == DataType::F16 ? kernels::ref::round_to_half(in.f[k]) : in.f[k];
    return out;
  }
  // Float to integer: truncation toward zero, without a value outside int64.
  constexpr float kLimit = 9.2e18F;
  for (std::size_t k = 0; k < in.f.size(); ++k) {
    const float value = in.f[k];
    if (!std::isfinite(value) || std::fabs(value) > kLimit) {
      return graph_error(node, std::format("{} does not fit in an integer", value));
    }
    out.i[k] = static_cast<std::int64_t>(value);
  }
  return out;
}

}  // namespace

Inferred infer_binary(const Node& node, std::span<const Operand> in) {
  const Operand& a = in[0];
  const Operand& b = in[1];
  if (!present(in, 0) || !present(in, 1)) return graph_error(node, "two operands expected");
  if (a.type != b.type) {
    return graph_error(node, std::format("types {} and {} differ", name(a.type), name(b.type)));
  }
  if (a.type == DataType::I64 && (node.op == OpKind::PRelu || node.op == OpKind::Pow))
    return graph_error(node, std::format("{} on integers", name(node.op)));
  if (a.type != DataType::I64 && node.op == OpKind::Mod && !fmod_of(node)) {
    return graph_error(node, "floating Mod requires fmod = 1");
  }
  auto dims = broadcast_dims(node, *a.dims, *b.dims);
  if (!dims) return std::unexpected(dims.error());
  if (node.op == OpKind::PRelu && *dims != *a.dims) return shape_error(node, "the slope overflows the input");
  return std::vector<OutputInfo>{{.type = a.type, .dims = std::move(*dims)}};
}

Evaluated eval_binary(const Node& node, std::span<const Value* const> in, std::span<const OutputInfo> outs) {
  const Value& a = *in[0];
  const Value& b = *in[1];
  Value out = make_output(outs[0]);
  if (a.type == DataType::I64) {
    const bool fmod = fmod_of(node);
    std::expected<void, Refusal> status;
    for_each_pair(a.dims, b.dims, out.dims, [&](std::size_t pos, std::size_t ia, std::size_t ib) {
      if (!status) return;
      auto value = apply_int(node, a.i[ia], b.i[ib], fmod);
      if (!value) {
        status = std::unexpected(value.error());
        return;
      }
      out.i[pos] = *value;
    });
    if (!status) return std::unexpected(status.error());
  } else {
    for_each_pair(a.dims, b.dims, out.dims, [&](std::size_t pos, std::size_t ia, std::size_t ib) {
      out.f[pos] = apply_float(node.op, a.f[ia], b.f[ib]);
    });
  }
  return std::vector<Value>{std::move(out)};
}

Inferred infer_unary(const Node& node, std::span<const Operand> in) {
  const Operand& x = in[0];
  if (node.op == OpKind::Cast) {
    auto attrs = attrs_of<CastAttrs>(node);
    if (!attrs) return std::unexpected(attrs.error());
    return std::vector<OutputInfo>{{.type = (*attrs)->to, .dims = *x.dims}};
  }
  // Neg also applies to shape integers.
  if (node.op != OpKind::Identity && !(node.op == OpKind::Neg && x.type == DataType::I64)) {
    if (auto ok = expect_float(node, x, "the input"); !ok) return std::unexpected(ok.error());
  }
  if (node.op == OpKind::Clip) {
    for (std::size_t k = 1; k < in.size(); ++k) {
      if (!present(in, k)) continue;
      if (in[k].type != x.type || element_count(*in[k].dims) != 1) {
        return graph_error(node, "the bounds of Clip are scalars of the input type");
      }
    }
  }
  return std::vector<OutputInfo>{{.type = x.type, .dims = *x.dims}};
}

Evaluated eval_unary(const Node& node, std::span<const Value* const> in, std::span<const OutputInfo> outs) {
  const Value& x = *in[0];
  if (node.op == OpKind::Cast) {
    auto attrs = attrs_of<CastAttrs>(node);
    if (!attrs) return std::unexpected(attrs.error());
    auto out = cast(node, x, outs[0].type, (*attrs)->boolean);
    if (!out) return std::unexpected(out.error());
    return std::vector<Value>{std::move(*out)};
  }
  if (node.op == OpKind::Identity) return std::vector<Value>{x};
  if (x.type == DataType::I64) {  // Neg of integers (infer_unary leaves no other)
    Value out = make_output(outs[0]);
    for (std::size_t k = 0; k < x.i.size(); ++k) {
      if (x.i[k] == std::numeric_limits<std::int64_t>::min()) {
        return graph_error(node, "integer negation that overflows");
      }
      out.i[k] = -x.i[k];
    }
    return std::vector<Value>{std::move(out)};
  }

  auto lo = clip_bound(node, in, 1, -std::numeric_limits<float>::infinity());
  auto hi = clip_bound(node, in, 2, std::numeric_limits<float>::infinity());
  if (!lo) return std::unexpected(lo.error());
  if (!hi) return std::unexpected(hi.error());
  Value out = make_output(outs[0]);
  for (std::size_t k = 0; k < x.f.size(); ++k) out.f[k] = activate(node, x.f[k], *lo, *hi);
  return std::vector<Value>{std::move(out)};
}

Inferred infer_quantize(const Node& node, std::span<const Operand> in) {
  if (!present(in, 0) || !present(in, 1)) return graph_error(node, "input and scale expected");
  if (auto ok = expect_float(node, in[0], "the input"); !ok) return std::unexpected(ok.error());
  if (auto ok = expect_float(node, in[1], "the scale"); !ok) return std::unexpected(ok.error());
  if (element_count(*in[1].dims) != 1) return graph_error(node, "only scalar quantization scale is supported");
  if (present(in, 2) && in[2].type != DataType::I8)
    return graph_error(node, "only INT8 zero_point is supported");
  return std::vector<OutputInfo>{{.type = DataType::I8, .dims = *in[0].dims}};
}

Evaluated eval_quantize(const Node& node, std::span<const Value* const> in,
                        std::span<const OutputInfo> outs) {
  const Value& x = *in[0];
  const float scale = in[1]->f[0];
  if (!(scale > 0.0F) || !std::isfinite(scale)) return graph_error(node, "quantization scale must be > 0");
  if (in.size() > 2 && in[2] != nullptr) {
    if (std::any_of(in[2]->i.begin(), in[2]->i.end(), [](std::int64_t z) { return z != 0; }))
      return graph_error(node, "only symmetric quantization (zero_point = 0) is supported");
  }
  const float inv = 1.0F / scale;
  Value out = make_output(outs[0]);
  for (std::size_t k = 0; k < x.f.size(); ++k) {
    const float q = std::nearbyint(x.f[k] * inv);
    out.i[k] = static_cast<std::int64_t>(std::clamp(q, -127.0F, 127.0F));
  }
  return std::vector<Value>{std::move(out)};
}

Inferred infer_dequantize(const Node& node, std::span<const Operand> in) {
  if (!present(in, 0) || !present(in, 1)) return graph_error(node, "input and scale expected");
  if (in[0].type != DataType::I8) return graph_error(node, "DequantizeLinear expects an I8 input");
  if (auto ok = expect_float(node, in[1], "the scale"); !ok) return std::unexpected(ok.error());
  const std::size_t scales = element_count(*in[1].dims);
  if (scales != 1 && (in[0].dims->empty() || scales != static_cast<std::size_t>((*in[0].dims)[0])))
    return graph_error(node, "only scalar or axis-0 per-channel scale is supported");
  if (present(in, 2) && in[2].type != DataType::I8)
    return graph_error(node, "only INT8 zero_point is supported");
  return std::vector<OutputInfo>{{.type = DataType::F32, .dims = *in[0].dims}};
}

Evaluated eval_dequantize(const Node& node, std::span<const Value* const> in,
                          std::span<const OutputInfo> outs) {
  const Value& x = *in[0];
  const Value& s = *in[1];
  if (in.size() > 2 && in[2] != nullptr) {
    if (std::any_of(in[2]->i.begin(), in[2]->i.end(), [](std::int64_t z) { return z != 0; }))
      return graph_error(node, "only symmetric dequantization (zero_point = 0) is supported");
  }
  Value out = make_output(outs[0]);
  if (s.f.size() == 1) {
    const float scale = s.f[0];
    for (std::size_t k = 0; k < x.i.size(); ++k) out.f[k] = static_cast<float>(x.i[k]) * scale;
  } else {
    const std::size_t channels = s.f.size();
    const std::size_t stride = x.i.size() / channels;
    for (std::size_t c = 0; c < channels; ++c) {
      const float scale = s.f[c];
      for (std::size_t j = 0; j < stride; ++j)
        out.f[c * stride + j] = static_cast<float>(x.i[c * stride + j]) * scale;
    }
  }
  return std::vector<Value>{std::move(out)};
}

}  // namespace kirari::lower::detail
