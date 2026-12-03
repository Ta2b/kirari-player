#include "gpu/vulkan/backend/net/conv_dot4.h"

#include <bit>
#include <string>
#include <variant>

#include "gpu/vulkan/backend/net/conv_low_bit.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/fp8_weights.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kMaxGroups = 65535;

const lower::Tensor* constant_input(const lower::Graph& graph, const lower::Node& node, std::size_t k) {
  if (!has_input(node, k)) return nullptr;
  const lower::Tensor& t = graph.tensors[node.inputs[k]];
  return t.kind == lower::TensorKind::Constant ? &t : nullptr;
}

std::uint32_t div_up(std::uint64_t a, std::uint64_t b) {
  return static_cast<std::uint32_t>((a + b - 1) / b);
}

// Le réglage tient-il dans l'appareil ? Groupes du dispatch en x et en z, invocations du groupe.
bool tuning_fits(const Target& target, std::uint64_t width, std::uint32_t z, std::uint32_t pix,
                 std::uint32_t wg) {
  return pix >= 1 && pix <= 4 && wg >= 1 && wg <= target.max_workgroup_invocations &&
         div_up(width, static_cast<std::uint64_t>(wg) * pix) <= target.max_workgroup_count_x &&
         z <= kMaxGroups;
}

}  // namespace

bool dot4_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || !target.int_dot4 ||
      attrs->quant_grid != lower::QuantGrid::Int8 || !(attrs->in_quant > 0.0F) || attrs->group != 1)
    return false;
  if (spirv::words(kDot4Int8Shader).empty()) return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  const lower::Tensor* w = constant_input(graph, node, lower::kConvW);
  return x.known && y.known && y.dims.size() == 4 && w != nullptr && x.type == lower::DataType::F16 &&
         x.layout == lower::Layout::Nhwc16 && lower::recover_int8_weights(w->value).has_value();
}

void add_dot4_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                         std::vector<KernelChoice>& out) {
  if (!dot4_eligible(graph, node, target)) return;
  const auto& attrs = std::get<lower::ConvAttrs>(node.attrs);
  const lower::Dims result = lower::conv_result_dims(graph.tensors[node.outputs[0]].dims, attrs.epilogue);
  const auto z = static_cast<std::uint32_t>(result[0] * ((result[1] + 15) / 16));
  for (const std::uint32_t pix : {2U, 1U, 4U}) {
    for (const std::uint32_t wg : {64U, 128U}) {
      if (tuning_fits(target, static_cast<std::uint64_t>(result[3]), z, pix, wg))
        out.push_back({.variant = std::string(kDot4Int8), .tuning = {pix, wg}});
    }
  }
}

std::vector<std::byte> dot4_weights(const std::vector<std::byte>& matrix, std::uint32_t taps,
                                    std::uint32_t cin_padded, std::uint32_t cout_padded) {
  std::vector<std::byte> out(matrix.size());
  for (std::uint32_t t = 0; t < taps; ++t) {
    for (std::uint32_t ci = 0; ci < cin_padded; ++ci) {
      for (std::uint32_t co = 0; co < cout_padded; ++co) {
        const std::size_t from = ((static_cast<std::size_t>(t) * cin_padded) + ci) * cout_padded + co;
        const std::size_t to =
            ((((static_cast<std::size_t>(t) * (cin_padded / 16)) + (ci / 16)) * cout_padded + co) * 16) +
            (ci % 16);
        out[to] = matrix[from];
      }
    }
  }
  return out;
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_dot4(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  if (choice.variant != detail::kDot4Int8 || choice.tuning.size() != 2)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "réglage dot4_int8 incomplet");
  if (!detail::dot4_eligible(graph_, n, target_))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n,
                               "produits dot4 indisponibles pour ce nœud");
  const std::uint32_t pix = choice.tuning[0];
  const std::uint32_t wg = choice.tuning[1];
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc = detail::result_desc(y->desc, attrs.epilogue);  // avant le DepthToSpace fondu
  const std::uint32_t tiles = (yc.c + 15) / 16;
  if (!detail::tuning_fits(target_, yc.w, x->desc.n * tiles, pix, wg) || yc.h > detail::kMaxGroups)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "réglage dot4_int8 hors de ses bornes");
  auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());

  detail::ConvConstants e{.act = static_cast<std::uint32_t>(attrs.epilogue.act),
                          .alpha = attrs.epilogue.alpha,
                          .lo = attrs.epilogue.lo,
                          .hi = attrs.epilogue.hi};
  Binding residual{};
  if (attrs.epilogue.residual || attrs.epilogue.gate) {
    auto r = bind(n.inputs[lower::kConvResidual]);
    if (!r) return std::unexpected(r.error());
    e.tr = r->type;
    e.lr = r->desc.order;
    e.crp = r->desc.cp;
    e.residual = attrs.epilogue.gate ? 2U : 1U;
    residual = r->binding;
  }
  Binding slope{};
  if (attrs.epilogue.act == lower::Activation::PRelu) {
    const lower::Tensor* s = detail::constant_input(graph_, n, lower::kConvSlope);
    if (s == nullptr) return detail::refuse_node(RefusalCode::ShapeInvalid, n, "pente PRelu non constante");
    slope = {.kind = BindingKind::Blob, .index = add_blob(channel_floats(s, yc.c))};
  }
  // Octets INT8 et échelles retrouvés des poids, comme coopmat_int8 ; l'entrée arrondie vaut q × in_quant.
  auto blobs = detail::low_bit_blobs(graph_.tensors[n.inputs[lower::kConvW]],
                                     detail::constant_input(graph_, n, lower::kConvB), lower::QuantGrid::Int8,
                                     attrs.in_quant, ckp(x->desc), tiles * 16);
  if (!blobs) return detail::refuse_node(RefusalCode::ShapeInvalid, n, "poids INT8 non retrouvés");
  // Constantes 30 à 35 de net_conv_dot4_int8_f16 : PIX, WG, SPACE, SPACE_CRD, IN_Q, OUT_Q.
  std::vector<std::uint32_t> constants = detail::conv_constants(x->desc, x->type, yc, y->type, *win, 1, e);
  constants.push_back(pix);
  constants.push_back(wg);
  for (const std::uint32_t c : detail::space_constants(attrs.epilogue)) constants.push_back(c);
  constants.push_back(std::bit_cast<std::uint32_t>(attrs.in_quant));
  constants.push_back(std::bit_cast<std::uint32_t>(attrs.out_quant));
  const Binding w{
      .kind = BindingKind::Blob,
      .index = add_blob(detail::dot4_weights(blobs->weights, win->kh * win->kw, ckp(x->desc), tiles * 16))};
  const Binding b{.kind = BindingKind::Blob, .index = add_blob(std::move(blobs->bias))};
  emit(index, std::string(detail::kDot4Int8Shader), std::move(constants),
       {x->binding, w, b, slope, residual, y->binding}, {},
       {detail::div_up(yc.w, static_cast<std::uint64_t>(wg) * pix), yc.h, x->desc.n * tiles});
  return {};
}

}  // namespace kirari::gpu::vk::net
