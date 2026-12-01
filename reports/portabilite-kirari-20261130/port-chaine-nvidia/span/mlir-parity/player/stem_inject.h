// Injection privée du seul stem Balanced 1080p après abaissement du programme RC11.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>

#include "gpu/ir/graph.h"
#include "gpu/vulkan/backend/net_program.h"
#include "kernels/ref/half.h"
#include "mlir_span_stem_words.inc"

namespace kirari::gpu::vk::net::private_mlir {

inline constexpr std::string_view kShader = "diag_mlir_span_stem_nhwc16";
inline constexpr std::string_view kNode = "/conv_1/conv_1.1/eval_conv/Conv";

inline bool exact_constant(const ir::Tensor& tensor, std::span<const std::uint16_t> half) {
  if (tensor.kind != ir::TensorKind::Constant || tensor.type != ir::DataType::F16 ||
      tensor.value.f.size() != half.size())
    return false;
  return std::ranges::equal(tensor.value.f, half, [](float value, std::uint16_t code) {
    return std::bit_cast<std::uint32_t>(value) ==
           std::bit_cast<std::uint32_t>(kernels::ref::half_to_float(code));
  });
}

inline bool flat_view(const Program& p, ir::TensorId id) {
  return p.aliases.empty() || (id < p.aliases.size() && p.aliases[id].parent == ir::kNoTensor &&
                               p.aliases[id].offset == 0 && !p.aliases[id].channel_slab);
}

inline bool stem_concat_view(const ir::Graph& g, const Program& p, ir::TensorId id) {
  if (id >= p.aliases.size()) return false;
  const auto& alias = p.aliases[id];
  if (!alias.channel_slab || alias.offset != 0 || alias.parent >= g.tensors.size() ||
      !flat_view(p, alias.parent))
    return false;
  const auto& parent = g.tensors[alias.parent];
  return parent.name == "/Concat_3_output_0" && parent.dims == ir::Dims{1, 256, 540, 960} && parent.known &&
         parent.type == ir::DataType::F16 && parent.layout == ir::Layout::Nhwc16;
}

inline std::expected<bool, std::string> inject(const ir::Graph& g, Program& p) {
  static_assert(std::endian::native == std::endian::little);
  constexpr auto supported = [](const ir::Tensor& t, std::string_view name, const ir::Dims& dims) {
    return t.name == name && t.dims == dims && t.known && t.type == ir::DataType::F16 &&
           t.layout == ir::Layout::Nhwc16;
  };
  const auto node = std::ranges::find_if(g.nodes, [](const auto& n) { return n.name == kNode; });
  if (node == g.nodes.end() || node->inputs.size() < 3 || node->outputs.size() != 1) return false;
  const auto xi = node->inputs[ir::kConvX];
  const auto wi = node->inputs[ir::kConvW];
  const auto bi = node->inputs[ir::kConvB];
  const auto yi = node->outputs.front();
  if (std::max({xi, wi, bi, yi}) >= g.tensors.size() || !exact_constant(g.tensors[wi], kStemWeights) ||
      !exact_constant(g.tensors[bi], kStemBias))
    return false;
  const auto& x = g.tensors[xi];
  const auto& y = g.tensors[yi];
  if (x.dims != ir::Dims{1, 12, 540, 960} || y.dims != ir::Dims{1, 64, 540, 960}) return false;
  const auto refuse = [](std::string note) -> std::expected<bool, std::string> {
    return std::unexpected("SPAN MLIR privé : " + std::move(note));
  };
  if (g.inputs.size() != 1 || g.outputs.size() != 1 || g.inputs[0] >= g.tensors.size() ||
      g.outputs[0] >= g.tensors.size() || g.tensors[g.inputs[0]].dims != ir::Dims{1, 3, 1080, 1920} ||
      g.tensors[g.outputs[0]].dims != ir::Dims{1, 3, 2160, 3840} || g.nodes.size() != 37 ||
      !supported(x, "/conv_1/conv_1.0/Reshape_1_output_0", {1, 12, 540, 960}) ||
      !supported(y, "/conv_1/conv_1.1/eval_conv/Conv_output_0", {1, 64, 540, 960}) || !flat_view(p, xi) ||
      !stem_concat_view(g, p, yi))
    return refuse("graphe, disposition Nhwc16 ou alias inattendu");
  const auto* attrs = std::get_if<ir::ConvAttrs>(&node->attrs);
  if (node->op != ir::OpKind::Conv || !attrs || attrs->group != 1 || attrs->strides != ir::Pair{1, 1} ||
      attrs->dilations != ir::Pair{1, 1} || attrs->pads != ir::Quad{1, 1, 1, 1} ||
      attrs->auto_pad != ir::AutoPad::NotSet || attrs->epilogue.act != ir::Activation::None ||
      attrs->epilogue.residual || attrs->epilogue.gate || attrs->epilogue.space != 0 ||
      attrs->in_quant != 0 || attrs->out_quant != 0 || g.tensors[wi].dims != ir::Dims{64, 12, 3, 3} ||
      g.tensors[bi].dims != ir::Dims{64})
    return refuse("convolution ou épilogue inattendu");
  const auto id = static_cast<std::uint32_t>(node - g.nodes.begin());
  const auto match = [id](const Dispatch& d) { return d.node == id; };
  auto dispatch = std::ranges::find_if(p.dispatches, match);
  if (dispatch == p.dispatches.end() || std::ranges::count_if(p.dispatches, match) != 1 ||
      dispatch->shader != "net_conv_coopmat_f16" || dispatch->bindings.size() != 6 ||
      dispatch->constants.size() <= 7 || dispatch->constants[6] != 16 || dispatch->constants[7] != 256 ||
      dispatch->bindings[0] != Binding{BindingKind::Tensor, xi} ||
      dispatch->bindings[5] != Binding{BindingKind::Tensor, yi})
    return refuse("dispatch plein FP32 avec les vues attendues requis");
  const auto blob = [&p](std::span<const std::uint16_t> half) {
    const auto bytes = std::as_bytes(half);
    const auto index = static_cast<std::uint32_t>(p.blobs.size());
    p.blobs.emplace_back(bytes.begin(), bytes.end());
    return Binding{BindingKind::Blob, index};
  };
  const auto weights = blob(kStemWeights);
  const auto bias = blob(kStemBias);
  *dispatch = {.node = id,
               .shader = std::string(kShader),
               .bindings = {{BindingKind::Tensor, xi}, weights, bias, {BindingKind::Tensor, yi}},
               .groups = kStemGroups};
  return true;
}

}  // namespace kirari::gpu::vk::net::private_mlir
