// 2D sliding-window operations: Conv (with its fused epilogue), ConvTranspose and AveragePool. NCHW shapes,
// OIHW weights as in ONNX.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <utility>

#include "lower/graph.h"
#include "lower/op_impl.h"
#include "lower/op_util.h"

namespace kirari::lower::detail {
namespace {

struct Window {
  Pair kernel;
  Pair strides;
  Pair dilations;
  Quad pads;  // resolved (auto_pad applied)
  Pair out;
};

bool in_bounds(Pair kernel, Pair strides, Pair dilations, Quad pads) {
  for (std::size_t a = 0; a < 2; ++a) {
    for (const std::int64_t v : {kernel[a], strides[a], dilations[a]}) {
      if (v < 1 || v > kMaxDim) return false;
    }
    for (const std::int64_t v : {pads[a], pads[a + 2]}) {
      if (v < 0 || v > kMaxDim) return false;
    }
  }
  return true;
}

// SAME pads: the output is ceil(input / stride), the excess goes at the end (UPPER) or at the start (LOWER).
std::pair<std::int64_t, std::int64_t> same_pads(std::int64_t total, AutoPad auto_pad) {
  const std::int64_t small = total / 2;
  const std::int64_t begin = auto_pad == AutoPad::SameUpper ? small : total - small;
  return {begin, total - begin};
}

// Negative SAME pad, when the stride exceeds the kernel. Conv brings it back to 0, like TensorFlow and ONNX
// Runtime; for AveragePool, ONNX Runtime then shifts the window (and rounds differently from the ONNX
// reference): refused rather than guessed.
enum class NegativeSame : std::uint8_t { Zero, Refuse };

std::expected<Window, Refusal> window(const Node& node, const Dims& x, Pair kernel, Pair strides,
                                      Pair dilations, Quad pads, AutoPad auto_pad, NegativeSame negative) {
  if (!in_bounds(kernel, strides, dilations, pads)) {
    return shape_error(node, "kernel, stride, dilation or pads out of their bounds");
  }
  Window w{.kernel = kernel, .strides = strides, .dilations = dilations, .pads = pads, .out = {0, 0}};
  for (std::size_t a = 0; a < 2; ++a) {
    const std::int64_t in = x[a + 2];
    const std::int64_t span = ((kernel[a] - 1) * dilations[a]) + 1;
    if (auto_pad == AutoPad::SameUpper || auto_pad == AutoPad::SameLower) {
      const std::int64_t out = (in + strides[a] - 1) / strides[a];
      const std::int64_t needed = ((out - 1) * strides[a]) + span - in;
      if (needed < 0 && negative == NegativeSame::Refuse) {
        return unsupported_error(node, "auto_pad SAME with a stride larger than the kernel");
      }
      std::tie(w.pads[a], w.pads[a + 2]) = same_pads(std::max<std::int64_t>(0, needed), auto_pad);
    } else if (auto_pad == AutoPad::Valid) {
      w.pads[a] = 0;
      w.pads[a + 2] = 0;
    }
    const std::int64_t room = in + w.pads[a] + w.pads[a + 2] - span;
    if (room < 0) return shape_error(node, "the window goes beyond the input and its pads");
    w.out[a] = (room / strides[a]) + 1;
  }
  return w;
}

std::expected<void, Refusal> check_optional(const Node& node, std::span<const Operand> in, std::size_t index,
                                            bool wanted, const Dims& dims, std::string_view what) {
  if (!wanted) {
    if (present(in, index)) return graph_error(node, std::format("{} unexpected", what));
    return {};
  }
  if (!present(in, index)) return graph_error(node, std::format("{} missing", what));
  if (*in[index].dims != dims) {
    return shape_error(
        node, std::format("{} {} instead of {}", what, format_dims(*in[index].dims), format_dims(dims)));
  }
  return {};
}

// Input and weights of rank 4, float; bias, residual and slope, if any, of the same type.
std::expected<void, Refusal> check_weights(const Node& node, std::span<const Operand> in) {
  for (std::size_t k = 0; k < 2; ++k) {
    if (auto ok = expect_rank(node, *in[k].dims, 4, k == 0 ? "the input" : "the weights"); !ok) return ok;
  }
  if (in[0].type == DataType::I64 || in[1].type != in[0].type) {
    return graph_error(node, "floating input and weights of the same type");
  }
  for (std::size_t k = 2; k < in.size(); ++k) {
    if (auto ok = expect_type_if_present(node, in, k, in[0].type, std::format("the input {}", k)); !ok)
      return ok;
  }
  return {};
}

std::expected<Window, Refusal> conv_window(const Node& node, const ConvAttrs& attrs, const Dims& x,
                                           const Dims& w) {
  const Pair kernel{w[2], w[3]};
  if ((attrs.kernel[0] != 0 || attrs.kernel[1] != 0) && attrs.kernel != kernel) {
    return shape_error(node, "kernel_shape contradicts the shape of the weights");
  }
  return window(node, x, kernel, attrs.strides, attrs.dilations, attrs.pads, attrs.auto_pad,
                NegativeSame::Zero);
}

// Geometry of a ConvTranspose: resolved pads and output size.
std::expected<Window, Refusal> transpose_window(const Node& node, const ConvTransposeAttrs& attrs,
                                                const Dims& x, const Dims& w) {
  const Pair kernel{w[2], w[3]};
  if ((attrs.kernel[0] != 0 || attrs.kernel[1] != 0) && attrs.kernel != kernel) {
    return shape_error(node, "kernel_shape contradicts the shape of the weights");
  }
  if (!attrs.output_shape.empty() && attrs.output_shape.size() != 2) {
    return shape_error(node, "output_shape carries both spatial dimensions");
  }
  if (!in_bounds(kernel, attrs.strides, attrs.dilations, attrs.pads) ||
      std::ranges::any_of(attrs.output_padding, [](std::int64_t v) { return v < 0 || v > kMaxDim; })) {
    return shape_error(node, "kernel, stride, dilation or pads out of their bounds");
  }
  Window g{.kernel = kernel,
           .strides = attrs.strides,
           .dilations = attrs.dilations,
           .pads = attrs.pads,
           .out = {}};
  const bool explicit_out = !attrs.output_shape.empty();
  const bool same = attrs.auto_pad == AutoPad::SameUpper || attrs.auto_pad == AutoPad::SameLower;
  for (std::size_t a = 0; a < 2; ++a) {
    const std::int64_t span = ((kernel[a] - 1) * g.dilations[a]) + 1;
    const std::int64_t full = (g.strides[a] * (x[a + 2] - 1)) + attrs.output_padding[a] + span;
    if (explicit_out || same) {
      const std::int64_t out = explicit_out ? attrs.output_shape[a] : x[a + 2] * g.strides[a];
      const std::int64_t total = full - out;
      if (total < 0 || out > kMaxDim)
        return shape_error(node, "output_shape larger than the possible output");
      // ONNX: SAME_UPPER puts the excess at the end, all other cases at the start.
      std::tie(g.pads[a], g.pads[a + 2]) =
          same_pads(total, attrs.auto_pad == AutoPad::SameUpper ? AutoPad::SameUpper : AutoPad::SameLower);
    } else if (attrs.auto_pad == AutoPad::Valid) {
      g.pads[a] = 0;
      g.pads[a + 2] = 0;
    }
    g.out[a] = full - g.pads[a] - g.pads[a + 2];
    if (g.out[a] < 1) return shape_error(node, "empty output");
  }
  return g;
}

float epilogue(const Epilogue& e, float value, float slope) {
  switch (e.act) {
    case Activation::None:
      return value;
    case Activation::Relu:
      return value > 0.0F ? value : 0.0F;
    case Activation::LeakyRelu:
      return value < 0.0F ? value * e.alpha : value;
    case Activation::PRelu:
      return value < 0.0F ? value * slope : value;
    case Activation::Sigmoid:
      return 1.0F / (1.0F + std::exp(-value));
    case Activation::Tanh:
      return std::tanh(value);
    case Activation::Clip:
      return std::fmin(std::fmax(value, e.lo), e.hi);  // like Clip alone, NaN included
  }
  return value;
}

// Adds its channel's value (axis 1) to each element of out.
void add_per_channel(Value& out, const Value& bias) {
  const auto plane_size = static_cast<std::size_t>(out.dims[2] * out.dims[3]);
  const auto channels = static_cast<std::size_t>(out.dims[1]);
  for (std::size_t k = 0; k < out.f.size(); ++k) out.f[k] += bias.f[(k / plane_size) % channels];
}

// The weights of the outermost pixels, when the Conv has some: out is its image, already enlarged.
std::expected<void, Refusal> check_rim(const Node& node, std::span<const Operand> in, const ConvAttrs& attrs,
                                       const Window& win, const Dims& out) {
  if (!present(in, kConvRim)) return {};
  const Epilogue& e = attrs.epilogue;
  const Pair one{1, 1};
  if (e.space != 2 || e.residual || e.gate || e.act == Activation::PRelu || attrs.group != 1 ||
      win.strides != one || win.dilations != one)
    return graph_error(node, "weights of the outermost pixels: a plain Conv through a DepthToSpace of 2");
  const Dims& w = *in[kConvW].dims;
  const Dims want{kRimPlaces * kRimPlaces, out[1], w[1] * w[2] * w[3] + 1};
  if (*in[kConvRim].dims != want)
    return shape_error(node, std::format("weights of the outermost pixels: {}, {} expected",
                                         format_dims(*in[kConvRim].dims), format_dims(want)));
  return {};
}

// The outermost pixels of out, an image that a Conv enlarged twice, by the weights of kConvRim.
void eval_rim(const Value& x, const Value& rim, const Window& win, const ConvAttrs& attrs, Value& out) {
  const Dims& xd = x.dims;
  const Dims& od = out.dims;
  const std::int64_t taps = win.kernel[0] * win.kernel[1];
  for_each_index(od, [&](std::span<const std::int64_t> o, std::size_t pos) {
    const std::int64_t row = rim_place(o[2], od[2]), column = rim_place(o[3], od[3]);
    if (row < kRimFirst && column < kRimFirst) return;
    const std::size_t line = static_cast<std::size_t>(rim.dims[2]) *
                             static_cast<std::size_t>((row * kRimPlaces + column) * od[1] + o[1]);
    float sum = rim.f[line + static_cast<std::size_t>(xd[1] * taps)];
    for (std::int64_t c = 0; c < xd[1]; ++c) {
      for (std::int64_t tap = 0; tap < taps; ++tap) {
        const std::int64_t ih = o[2] / 2 - win.pads[0] + tap / win.kernel[1];
        const std::int64_t iw = o[3] / 2 - win.pads[1] + tap % win.kernel[1];
        if (ih < 0 || ih >= xd[2] || iw < 0 || iw >= xd[3]) continue;
        const float v = x.f[at4(xd, o[0], c, ih, iw)];
        sum += rim.f[line + static_cast<std::size_t>(c * taps + tap)] * (v < 0.0F ? v * attrs.in_slope : v);
      }
    }
    out.f[pos] = epilogue(attrs.epilogue, sum, 0.0F);
  });
}

}  // namespace

Inferred infer_conv(const Node& node, std::span<const Operand> in) {
  auto attrs = attrs_of<ConvAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  const bool quant_in = (*attrs)->in_scale > 0.0F;
  const bool quant_out = (*attrs)->out_scale > 0.0F;
  if (quant_in) {
    for (std::size_t k = 0; k < 2; ++k) {
      if (auto ok = expect_rank(node, *in[k].dims, 4, k == 0 ? "the input" : "the weights"); !ok)
        return std::unexpected(ok.error());
    }
    if (in[kConvX].type != DataType::I8) return graph_error(node, "quantized Conv expects an I8 input");
    if (auto ok = expect_float(node, in[kConvW], "the weights"); !ok) return std::unexpected(ok.error());
  } else {
    if (auto ok = check_weights(node, in); !ok) return std::unexpected(ok.error());
  }
  if (quant_out && !quant_in) return graph_error(node, "out_scale requires in_scale");
  const Dims& x = *in[kConvX].dims;
  const Dims& w = *in[kConvW].dims;
  const std::int64_t group = (*attrs)->group;
  const std::int64_t m = w[0];
  if (group < 1 || x[1] % group != 0 || m % group != 0 || w[1] * group != x[1]) {
    return shape_error(node, std::format("groups {}: input {} and weights {} incompatible", group,
                                         format_dims(x), format_dims(w)));
  }
  auto win = conv_window(node, **attrs, x, w);
  if (!win) return std::unexpected(win.error());
  Dims out{x[0], m, win->out[0], win->out[1]};

  const Epilogue& e = (*attrs)->epilogue;
  if (present(in, kConvB) && *in[kConvB].dims != Dims{m}) {
    return shape_error(node, "bias of a size other than the output channels");
  }
  if (auto ok = check_optional(node, in, kConvResidual, e.residual || e.gate, out, "residual"); !ok) {
    return std::unexpected(ok.error());
  }
  if (e.residual && e.gate) return graph_error(node, "gate and residual at once");
  if (e.gate && x != out) {
    return shape_error(node, std::format("gate: input {} and output {} of different shapes", format_dims(x),
                                         format_dims(out)));
  }
  if (auto ok = check_optional(node, in, kConvSlope, e.act == Activation::PRelu, Dims{m}, "PRelu slope");
      !ok) {
    return std::unexpected(ok.error());
  }
  if (e.space != 0) {
    const std::int64_t b = e.space;
    if (b < 2 || b > 64 || m % (b * b) != 0)
      return shape_error(node, std::format("fused DepthToSpace: blocks of {} over {} channels", b, m));
    out = {out[0], m / (b * b), out[2] * b, out[3] * b};
  }
  if (auto ok = check_rim(node, in, **attrs, *win, out); !ok) return std::unexpected(ok.error());
  const DataType out_type = quant_out ? DataType::I8 : (quant_in ? in[kConvW].type : in[kConvX].type);
  return std::vector<OutputInfo>{{.type = out_type, .dims = std::move(out)}};
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
Evaluated eval_conv(const Node& node, std::span<const Value* const> in, std::span<const OutputInfo> outs) {
  auto attrs = attrs_of<ConvAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  const Value& x = *in[kConvX];
  const Value& w = *in[kConvW];
  auto win = conv_window(node, **attrs, x.dims, w.dims);
  if (!win) return std::unexpected(win.error());

  const Epilogue& e = (*attrs)->epilogue;
  const float in_slope = (*attrs)->in_slope;
  const float in_scale = (*attrs)->in_scale;
  const float out_scale = (*attrs)->out_scale;
  const bool quant_in = in_scale > 0.0F;
  const bool quant_out = out_scale > 0.0F;
  const Dims out_dims = conv_result_dims(outs[0].dims, e);
  Value acc = make_value(DataType::F32, out_dims);
  const auto load_x = [&](std::size_t pos) {
    return quant_in ? static_cast<float>(x.i[pos]) * in_scale : x.f[pos];
  };
  const Dims& od = acc.dims;
  const std::int64_t c_group = x.dims[1] / (*attrs)->group;
  const std::int64_t m_group = od[1] / (*attrs)->group;
  for (std::int64_t n = 0; n < od[0]; ++n) {
    for (std::int64_t m = 0; m < od[1]; ++m) {
      const std::int64_t first_c = (m / m_group) * c_group;
      for (std::int64_t c = 0; c < c_group; ++c) {
        for (std::int64_t kh = 0; kh < win->kernel[0]; ++kh) {
          for (std::int64_t kw = 0; kw < win->kernel[1]; ++kw) {
            const float weight = w.f[at4(w.dims, m, c, kh, kw)];
            for (std::int64_t oh = 0; oh < od[2]; ++oh) {
              const std::int64_t ih = (oh * win->strides[0]) - win->pads[0] + (kh * win->dilations[0]);
              if (ih < 0 || ih >= x.dims[2]) continue;
              for (std::int64_t ow = 0; ow < od[3]; ++ow) {
                const std::int64_t iw = (ow * win->strides[1]) - win->pads[1] + (kw * win->dilations[1]);
                if (iw < 0 || iw >= x.dims[3]) continue;
                const float v = load_x(at4(x.dims, n, first_c + c, ih, iw));
                acc.f[at4(od, n, m, oh, ow)] += weight * (v < 0.0F ? v * in_slope : v);
              }
            }
          }
        }
      }
    }
  }
  if (in.size() > kConvB && in[kConvB] != nullptr) add_per_channel(acc, *in[kConvB]);

  // Epilogue: residual, then activation, then gate, element by element (the gate keeps x's shape: same
  // index), then the fused DepthToSpace.
  const auto plane_size = static_cast<std::size_t>(od[2] * od[3]);
  for (std::size_t k = 0; k < acc.f.size(); ++k) {
    float value = acc.f[k];
    if (e.residual) value += in[kConvResidual]->f[k];
    const std::size_t channel = (k / plane_size) % static_cast<std::size_t>(od[1]);
    const float slope = e.act == Activation::PRelu ? in[kConvSlope]->f[channel] : 0.0F;
    acc.f[k] = epilogue(e, value, slope);
    if (e.gate) acc.f[k] *= load_x(k) + in[kConvResidual]->f[k];
  }
  if (quant_out) {
    const float inv = 1.0F / out_scale;
    Value out = make_output(outs[0]);
    for (std::size_t k = 0; k < acc.f.size(); ++k) {
      const float q = std::nearbyint(acc.f[k] * inv);
      out.i[k] = static_cast<std::int64_t>(std::clamp(q, -127.0F, 127.0F));
    }
    return std::vector<Value>{std::move(out)};
  }
  Value out = make_value(outs[0].type, od);
  out.f = std::move(acc.f);
  if (e.space != 0) {
    Value image =
        gather_elements(out, outs[0], depth_to_space_source(od, outs[0].dims, e.space, e.space_mode));
    if (in.size() > kConvRim && in[kConvRim] != nullptr) eval_rim(x, *in[kConvRim], *win, **attrs, image);
    return std::vector<Value>{std::move(image)};
  }
  return std::vector<Value>{std::move(out)};
}

Inferred infer_conv_transpose(const Node& node, std::span<const Operand> in) {
  auto attrs = attrs_of<ConvTransposeAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  if (auto ok = check_weights(node, in); !ok) return std::unexpected(ok.error());
  const Dims& x = *in[0].dims;
  const Dims& w = *in[1].dims;
  const std::int64_t group = (*attrs)->group;
  if (group < 1 || x[1] % group != 0 || w[0] != x[1]) {
    return shape_error(node, std::format("groups {}: input {} and weights {} incompatible", group,
                                         format_dims(x), format_dims(w)));
  }
  auto win = transpose_window(node, **attrs, x, w);
  if (!win) return std::unexpected(win.error());
  const std::int64_t m = w[1] * group;
  if (present(in, 2) && *in[2].dims != Dims{m})
    return shape_error(node, "bias of a size other than the channels");
  return std::vector<OutputInfo>{{.type = in[0].type, .dims = Dims{x[0], m, win->out[0], win->out[1]}}};
}

Evaluated eval_conv_transpose(const Node& node, std::span<const Value* const> in,
                              std::span<const OutputInfo> outs) {
  auto attrs = attrs_of<ConvTransposeAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  const Value& x = *in[0];
  const Value& w = *in[1];
  auto win = transpose_window(node, **attrs, x.dims, w.dims);
  if (!win) return std::unexpected(win.error());

  // Each input pixel spreads its kernel over the output.
  Value out = make_output(outs[0]);
  const Dims& od = out.dims;
  const std::int64_t c_group = x.dims[1] / (*attrs)->group;
  const std::int64_t m_group = w.dims[1];
  for_each_index(x.dims, [&](std::span<const std::int64_t> i, std::size_t pos) {
    const float value = x.f[pos];
    const std::int64_t first_m = (i[1] / c_group) * m_group;
    for (std::int64_t mo = 0; mo < m_group; ++mo) {
      for (std::int64_t kh = 0; kh < win->kernel[0]; ++kh) {
        const std::int64_t oh = (i[2] * win->strides[0]) - win->pads[0] + (kh * win->dilations[0]);
        if (oh < 0 || oh >= od[2]) continue;
        for (std::int64_t kw = 0; kw < win->kernel[1]; ++kw) {
          const std::int64_t ow = (i[3] * win->strides[1]) - win->pads[1] + (kw * win->dilations[1]);
          if (ow < 0 || ow >= od[3]) continue;
          out.f[at4(od, i[0], first_m + mo, oh, ow)] += value * w.f[at4(w.dims, i[1], mo, kh, kw)];
        }
      }
    }
  });
  if (in.size() > 2 && in[2] != nullptr) add_per_channel(out, *in[2]);
  return std::vector<Value>{std::move(out)};
}

Inferred infer_average_pool(const Node& node, std::span<const Operand> in) {
  auto attrs = attrs_of<PoolAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  const Dims& x = *in[0].dims;
  if (auto ok = expect_rank(node, x, 4, "the input"); !ok) return std::unexpected(ok.error());
  if (auto ok = expect_float(node, in[0], "the input"); !ok) return std::unexpected(ok.error());
  const PoolAttrs& a = **attrs;
  auto win = window(node, x, a.kernel, a.strides, Pair{1, 1}, a.pads, a.auto_pad, NegativeSame::Refuse);
  if (!win) return std::unexpected(win.error());
  return std::vector<OutputInfo>{{.type = in[0].type, .dims = Dims{x[0], x[1], win->out[0], win->out[1]}}};
}

Evaluated eval_average_pool(const Node& node, std::span<const Value* const> in,
                            std::span<const OutputInfo> outs) {
  auto attrs = attrs_of<PoolAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  const PoolAttrs& a = **attrs;
  const Value& x = *in[0];
  auto win = window(node, x.dims, a.kernel, a.strides, Pair{1, 1}, a.pads, a.auto_pad, NegativeSame::Refuse);
  if (!win) return std::unexpected(win.error());

  Value out = make_output(outs[0]);
  for_each_index(out.dims, [&](std::span<const std::int64_t> o, std::size_t pos) {
    // Only the part of the kernel inside the input: a model may pad it with millions of zeros.
    const std::int64_t top = (o[2] * a.strides[0]) - win->pads[0];
    const std::int64_t left = (o[3] * a.strides[1]) - win->pads[1];
    const std::int64_t ih_end = std::min(top + a.kernel[0], x.dims[2]);
    const std::int64_t iw_end = std::min(left + a.kernel[1], x.dims[3]);
    float sum = 0.0F;
    std::int64_t count = 0;
    for (std::int64_t ih = std::max<std::int64_t>(top, 0); ih < ih_end; ++ih) {
      for (std::int64_t iw = std::max<std::int64_t>(left, 0); iw < iw_end; ++iw) {
        sum += x.f[at4(x.dims, o[0], o[1], ih, iw)];
        ++count;
      }
    }
    // Without ceil_mode, the window stays within the input and its pads: the whole kernel counts.
    const std::int64_t divisor = a.count_include_pad ? a.kernel[0] * a.kernel[1] : count;
    out.f[pos] = divisor > 0 ? sum / static_cast<float>(divisor) : 0.0F;
  });
  return std::vector<Value>{std::move(out)};
}

}  // namespace kirari::lower::detail
