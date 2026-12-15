#include "gpu/vulkan/backend/net/conv_cn_wino.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstring>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <variant>

#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "kernels/ref/half.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kSubgroup = 32;
constexpr std::uint32_t kTileWidth = 32;
constexpr std::uint32_t kMaxGroups = 65535;

std::uint32_t div_up(std::uint32_t a, std::uint32_t b) {
  return (a + b - 1) / b;
}

const lower::Tensor* constant_input(const lower::Graph& graph, const lower::Node& node, std::size_t k) {
  if (!has_input(node, k)) return nullptr;
  const lower::Tensor& t = graph.tensors[node.inputs[k]];
  return t.kind == lower::TensorKind::Constant ? &t : nullptr;
}

bool subgroup_ok(const Target& target) {
  return target.subgroup_size == kSubgroup ||
         (target.subgroup_min != 0 && target.subgroup_min <= kSubgroup && target.subgroup_max >= kSubgroup);
}

// Tuiles de sortie par sous-groupe au plus en sommes float (huit registres par voie chacune sur une
// GeForce) : au-delà, les quatre plans de deux lignes dépassent 128 registres de sommes.
constexpr std::uint32_t kFloatSumsTiles = 2;

// Les parts divisent les C / 16 tuiles de canaux de sortie : 1, 2 ou 4 à 64 canaux, 1 ou 3 à 48, 3 ou 6 à 96.
bool tuning_fits(const Target& target, std::uint32_t channels, std::uint32_t pairs, std::uint32_t parts,
                 bool float_sums = false) {
  constexpr std::uint32_t kWideSumsTiles = 2;  // tuiles de sortie par sous-groupe sans déversement (RDNA 3)
  return (pairs == 1 || pairs == 2) && parts != 0 && (channels / 16) % parts == 0 &&
         (!target.matrix_f16_sums_wide || channels / 16 / parts <= kWideSumsTiles) &&
         (!float_sums || channels / 16 / parts <= kFloatSumsTiles) &&
         pairs * parts * kSubgroup <= target.max_workgroup_invocations &&
         cn_wino_shared_bytes(channels, pairs, float_sums) <= target.max_shared_memory;
}

using Tunings = std::span<const std::array<std::uint32_t, 2>>;

// Les réglages proposés, dans l'ordre : à 64 canaux, ceux d'avant la généralisation ; ailleurs, le plus de
// sous-groupes d'abord (trois parts à 48 canaux, comme les trois warps de nets/span/wino.cuh).
Tunings tunings(std::uint32_t channels) {
  static constexpr std::array<std::array<std::uint32_t, 2>, 4> k96{{{2, 3}, {1, 3}, {2, 6}, {1, 6}}};
  static constexpr std::array<std::array<std::uint32_t, 2>, 5> k64{{{2, 2}, {2, 4}, {1, 4}, {2, 1}, {1, 2}}};
  static constexpr std::array<std::array<std::uint32_t, 2>, 4> k48{{{2, 3}, {1, 3}, {2, 1}, {1, 1}}};
  static constexpr std::array<std::array<std::uint32_t, 2>, 4> k32{{{2, 2}, {1, 2}, {2, 1}, {1, 1}}};
  static constexpr std::array<std::array<std::uint32_t, 2>, 2> k16{{{2, 1}, {1, 1}}};
  switch (channels) {
    case 96:
      return k96;
    case 64:
      return k64;
    case 48:
      return k48;
    case 32:
      return k32;
    case 16:
      return k16;
    default:
      return {};
  }
}

// En sommes float : deux tuiles de sortie par sous-groupe au plus ; dès 64 canaux, les plans de sommes de
// deux paires de lignes dépassent 48 Kio (tuning_fits les écarte d'après la carte). À 96 canaux, six parts
// d'abord : DistilDRBA bloc 2, 96 → 96 en 68 × 120, 0,035 ms contre 0,042 à trois parts et 0,039 en
// coopmat_tb (profil par dispatch, RTX 4070 Ti).
Tunings float_tunings(std::uint32_t channels) {
  static constexpr std::array<std::array<std::uint32_t, 2>, 2> k96{{{1, 6}, {1, 3}}};
  static constexpr std::array<std::array<std::uint32_t, 2>, 3> k64{{{2, 4}, {1, 4}, {1, 2}}};
  static constexpr std::array<std::array<std::uint32_t, 2>, 2> k48{{{2, 3}, {1, 3}}};
  switch (channels) {
    case 96:
      return k96;
    case 64:
      return k64;
    case 48:
      return k48;
    default:
      return tunings(channels);  // 32 et 16 : deux tuiles au plus à chaque réglage
  }
}

// Les largeurs permises d'une forme : celles du défaut, plus celles de Target::wino_cn.
bool width_allowed(std::int64_t c, const Target& target, bool float_sums) {
  if (float_sums) return target.wino_cn && std::ranges::contains(kWinoFloatChannels, c);
  return std::ranges::contains(kWinoChannels, c) ||
         (target.wino_cn && std::ranges::contains(kWinoTrialChannels, c));
}

// --- Conditions de la Conv 3 × 3 et de la porte qui la suit ---

// Une Conv float16 sans grille de quantification ni groupes, sur des unités matricielles qui somment en
// float16 (en float pour la forme à sommes float).
bool plain_f16_conv(const lower::Node& node, const Target& target, bool float_sums) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  return node.op == lower::OpKind::Conv && attrs != nullptr && target.matrix_units &&
         (float_sums || target.matrix_f16_acc) && subgroup_ok(target) && attrs->group == 1 &&
         !(attrs->in_quant > 0.0F) && !(attrs->out_quant > 0.0F);
}

// Fenêtre 3 × 3 de pas et dilatation 1, marge 1 : la sortie a la taille de l'entrée.
template <typename Window>
bool same_size_3x3(const Window& win) {
  return win && win->kh == 3 && win->kw == 3 && win->sh == 1 && win->sw == 1 && win->dh == 1 &&
         win->dw == 1 && win->pt == 1 && win->pl == 1;
}

// Fenêtre 1 × 1 de pas 1, sans marge.
template <typename Window>
bool pointwise(const Window& win) {
  return win && win->kh == 1 && win->kw == 1 && win->sh == 1 && win->sw == 1 && win->pt == 0 && win->pl == 0;
}

// v, la sortie de la 3 × 3, peut-elle rester en mémoire partagée : pas de fin fondue qui l'écrit autrement,
// ni sortie du graphe, ni alias.
bool private_result(const lower::Graph& graph, const lower::ConvAttrs& attrs, lower::TensorId v,
                    std::span<const lower::Alias> aliases) {
  if (attrs.epilogue.residual || attrs.epilogue.gate || attrs.epilogue.space > 1 ||
      std::ranges::contains(graph.outputs, v))
    return false;
  if (!aliases.empty() && aliases[v].parent != lower::kNoTensor) return false;
  return std::ranges::none_of(aliases, [&](const lower::Alias& a) { return a.parent == v; });
}

// Le seul nœud qui lit v après node ; rien s'il y en a plusieurs (v doit alors exister) ou aucun.
std::optional<std::size_t> sole_reader(const lower::Graph& graph, std::size_t node, lower::TensorId v) {
  std::optional<std::size_t> reader;
  for (std::size_t k = node + 1; k < graph.nodes.size(); ++k) {
    if (!std::ranges::contains(graph.nodes[k].inputs, v)) continue;
    if (reader) return std::nullopt;
    reader = k;
  }
  return reader;
}

// La porte de SPAN : une Conv 1 × 1 à porte fondue, lue sur v, avec un résiduel distinct de v.
bool gate_attrs_ok(const lower::Node& g, lower::TensorId v) {
  const auto* ga = std::get_if<lower::ConvAttrs>(&g.attrs);
  if (g.op != lower::OpKind::Conv || ga == nullptr || !ga->epilogue.gate || ga->epilogue.residual ||
      ga->epilogue.space > 1 || ga->epilogue.act == lower::Activation::PRelu || ga->group != 1)
    return false;
  if (ga->in_quant > 0.0F || ga->out_quant > 0.0F) return false;
  return g.inputs[lower::kConvX] == v && has_input(g, lower::kConvResidual) &&
         g.inputs[lower::kConvResidual] != v;
}

}  // namespace

std::string cn_wino_variant(std::uint32_t channels, bool float_sums) {
  return "c" + std::to_string(channels) + (float_sums ? "_wino_f32" : "_wino");
}

std::string cn_wino_shader(std::uint32_t channels, bool float_sums) {
  return "net_conv_c" + std::to_string(channels) + (float_sums ? "_wino_f32" : "_wino_f16");
}

std::optional<WinoForm> cn_wino_form(std::string_view variant) {
  const bool float_sums = variant.ends_with("_wino_f32");
  const std::string_view suffix = float_sums ? "_wino_f32" : "_wino";
  if (!variant.starts_with('c') || !variant.ends_with(suffix)) return std::nullopt;
  const std::string_view digits = variant.substr(1, variant.size() - 1 - suffix.size());
  std::uint32_t channels = 0;
  const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), channels);
  const bool known = float_sums ? std::ranges::contains(kWinoFloatChannels, channels)
                                : std::ranges::contains(kWinoChannels, channels) ||
                                      std::ranges::contains(kWinoTrialChannels, channels);
  if (error != std::errc{} || end != digits.data() + digits.size() || !known ||
      variant != cn_wino_variant(channels, float_sums))
    return std::nullopt;
  return WinoForm{.channels = channels, .float_sums = float_sums};
}

std::optional<std::uint32_t> cn_wino_channels(std::string_view variant) {
  const std::optional<WinoForm> form = cn_wino_form(variant);
  return form ? std::optional<std::uint32_t>(form->channels) : std::nullopt;
}

std::uint32_t cn_wino_tile_width(std::uint32_t channels, bool float_sums) {
  return channels == 96 && !float_sums ? 16 : kTileWidth;
}

std::uint32_t cn_wino_shared_bytes(std::uint32_t channels, std::uint32_t pairs, bool float_sums) {
  const std::uint32_t width = cn_wino_tile_width(channels, float_sums);
  const std::uint32_t halo = (2 * pairs + 2) * (width + 2) * ((channels / 8) + 1);
  const std::uint32_t sums = pairs * width * channels / (float_sums ? 1 : 2);
  return std::max(halo, sums) * 16;
}

std::optional<std::uint32_t> cn_wino_eligible(const lower::Graph& graph, const lower::Node& node,
                                              const Target& target, bool float_sums) {
  if (!plain_f16_conv(node, target, float_sums)) return std::nullopt;
  const auto& attrs = std::get<lower::ConvAttrs>(node.attrs);
  const lower::Tensor* w = constant_input(graph, node, lower::kConvW);
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (w == nullptr || w->dims.size() != 4 || !x.known || !y.known || y.dims.size() != 4 || x.dims.size() != 4)
    return std::nullopt;
  const lower::Dims result = lower::conv_result_dims(y.dims, attrs.epilogue);
  const bool layout = x.type == lower::DataType::F16 && x.layout == lower::Layout::Nhwc16;
  const std::int64_t c = x.dims[1];
  const bool channels =
      width_allowed(c, target, float_sums) && result[1] == c && w->dims[0] == c && w->dims[1] == c;
  if (!layout || !channels || !same_size_3x3(conv_window(graph, node)) || result[2] != x.dims[2] ||
      result[3] != x.dims[3])
    return std::nullopt;
  return static_cast<std::uint32_t>(c);
}

void add_cn_wino_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                            std::vector<KernelChoice>& out) {
  for (const bool float_sums : {false, true}) {
    const std::optional<std::uint32_t> channels = cn_wino_eligible(graph, node, target, float_sums);
    if (!channels) continue;
    for (const auto& [pairs, parts] : float_sums ? float_tunings(*channels) : tunings(*channels)) {
      if (tuning_fits(target, *channels, pairs, parts, float_sums))
        out.push_back({.variant = cn_wino_variant(*channels, float_sums), .tuning = {pairs, parts}});
    }
  }
}

std::optional<std::size_t> cn_wino_gate(const lower::Graph& graph, std::size_t node,
                                        std::span<const lower::Alias> aliases) {
  const lower::Node& n = graph.nodes[node];
  const lower::TensorId v = n.outputs[0];
  if (!private_result(graph, std::get<lower::ConvAttrs>(n.attrs), v, aliases)) return std::nullopt;
  const std::optional<std::size_t> reader = sole_reader(graph, node, v);
  if (!reader) return std::nullopt;
  const lower::Node& g = graph.nodes[*reader];
  if (!gate_attrs_ok(g, v)) return std::nullopt;
  const lower::Tensor* w = constant_input(graph, g, lower::kConvW);
  const lower::Tensor& out = graph.tensors[g.outputs[0]];
  const std::int64_t c = graph.tensors[v].dims.size() == 4 ? graph.tensors[v].dims[1] : 0;
  if (w == nullptr || w->dims != lower::Dims{c, c, 1, 1} || !pointwise(conv_window(graph, g)) || !out.known ||
      out.dims != graph.tensors[v].dims)
    return std::nullopt;
  return reader;
}

std::vector<std::byte> cn_wino_weights(const lower::Tensor& w, bool columns) {
  const lower::Dims& d = w.dims;  // [cout][cin][3][3]
  const auto channels = static_cast<std::uint32_t>(d[0]);
  const std::uint32_t tiles = channels / 16;
  std::vector<std::byte> out(static_cast<std::size_t>(12) * channels * channels * 2);
  const auto g = [&](std::uint32_t o, std::uint32_t i, std::uint32_t ky, std::uint32_t kx) {
    return w.value.f[static_cast<std::size_t>((((o * d[1]) + i) * 3 + ky) * 3 + kx)];
  };
  for (std::uint32_t dx = 0; dx < 3; ++dx) {
    for (std::uint32_t o = 0; o < channels; ++o) {
      for (std::uint32_t i = 0; i < channels; ++i) {
        const float g0 = g(o, i, 0, dx);
        const float g1 = g(o, i, 1, dx);
        const float g2 = g(o, i, 2, dx);
        const std::array<float, 4> u{g0, (g0 + g1 + g2) * 0.5F, (g0 - g1 + g2) * 0.5F, g2};
        for (std::uint32_t p = 0; p < 4; ++p) {
          const std::size_t tile = ((((dx * 4) + p) * tiles + (i / 16)) * tiles) + (o / 16);
          const std::size_t at =
              (tile * 256) + (columns ? (static_cast<std::size_t>(o % 16) * 16) + (i % 16)
                                      : (static_cast<std::size_t>(i % 16) * 16) + (o % 16));
          const std::uint16_t bits = kernels::ref::float_to_half(u[p]);
          std::memcpy(out.data() + (at * 2), &bits, 2);
        }
      }
    }
  }
  return out;
}

namespace {

// La forme d'un choix cN_wino si elle convient au nœud, réglages dans leurs bornes ; refus sinon.
std::expected<WinoForm, Refusal> checked_form(const lower::Graph& graph, const lower::Node& n,
                                              const KernelChoice& choice, const Target& target) {
  const std::optional<WinoForm> wanted = cn_wino_form(choice.variant);
  if (!wanted || choice.tuning.size() != 2)
    return refuse_node(RefusalCode::InputMismatch, n, "réglage cN_wino incomplet");
  if (cn_wino_eligible(graph, n, target, wanted->float_sums) != wanted->channels)
    return refuse_node(RefusalCode::FeatureUnavailable, n,
                       std::format("Winograd {} canaux indisponible pour ce nœud", wanted->channels));
  if (!tuning_fits(target, wanted->channels, choice.tuning[0], choice.tuning[1], wanted->float_sums))
    return refuse_node(RefusalCode::InputMismatch, n, "réglage cN_wino hors de ses bornes");
  return *wanted;
}

}  // namespace

}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_cn_wino(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const auto form = detail::checked_form(graph_, n, choice, target_);
  if (!form) return std::unexpected(form.error());
  const bool float_sums = form->float_sums;
  const std::optional<std::uint32_t> channels = form->channels;
  const std::uint32_t pairs = choice.tuning[0];
  const std::uint32_t parts = choice.tuning[1];
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  // La porte de fin de bloc qui suit, fondue (lower() seulement, sommes float16 seulement) : la sortie est la
  // sienne.
  const std::optional<std::size_t> gate =
      fuse_ && !float_sums ? detail::cn_wino_gate(graph_, index, aliases_) : std::optional<std::size_t>{};
  const lower::Node* g = gate ? &graph_.nodes[*gate] : nullptr;
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(g != nullptr ? g->outputs[0] : n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc =
      detail::result_desc(y->desc, attrs.epilogue);  // forme calculée, avant le DepthToSpace fondu
  auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  if (x->desc.n > detail::kMaxGroups || detail::div_up(yc.h, 2 * pairs) > detail::kMaxGroups ||
      detail::div_up(yc.w, detail::kTileWidth) > target_.max_workgroup_count_x)
    return detail::refuse_node(RefusalCode::ShapeInvalid, n, "image trop grande pour cN_wino");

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
  Binding gate_w{};
  Binding gate_b{};
  std::array<std::uint32_t, 5> gate_constants{};  // GATE, G_ACT, G_ALPHA, G_LO, G_HI
  if (g != nullptr) {
    const auto& ga = std::get<lower::ConvAttrs>(g->attrs);
    auto r = bind(g->inputs[lower::kConvResidual]);
    if (!r) return std::unexpected(r.error());
    e.tr = r->type;
    e.lr = r->desc.order;
    e.crp = r->desc.cp;
    residual = r->binding;
    gate_constants = {
        1, static_cast<std::uint32_t>(ga.epilogue.act), std::bit_cast<std::uint32_t>(ga.epilogue.alpha),
        std::bit_cast<std::uint32_t>(ga.epilogue.lo), std::bit_cast<std::uint32_t>(ga.epilogue.hi)};
    gate_w = {.kind = BindingKind::Blob,
              .index = add_blob(detail::matrix_b_blob(*detail::constant_input(graph_, *g, lower::kConvW),
                                                      *channels, *channels, false, target_))};
    gate_b = {
        .kind = BindingKind::Blob,
        .index = add_blob(channel_floats(detail::constant_input(graph_, *g, lower::kConvB), *channels))};
  }
  Binding slope{};
  if (attrs.epilogue.act == lower::Activation::PRelu) {
    const lower::Tensor* s = detail::constant_input(graph_, n, lower::kConvSlope);
    if (s == nullptr) return detail::refuse_node(RefusalCode::ShapeInvalid, n, "pente PRelu non constante");
    slope = {.kind = BindingKind::Blob, .index = add_blob(channel_floats(s, yc.c))};
  }
  // Constantes 30 à 39 du noyau : PAIRS, WG, CG, SPACE, SPACE_CRD, puis GATE et l'activation de la porte ;
  // 40, B_COLS, seulement sur essai (le programme d'avant reste le même).
  std::vector<std::uint32_t> constants = detail::conv_constants(x->desc, x->type, yc, y->type, *win, 1, e);
  constants.push_back(pairs);
  constants.push_back(pairs * parts * detail::kSubgroup);
  constants.push_back(parts);
  for (const std::uint32_t c : detail::space_constants(attrs.epilogue)) constants.push_back(c);
  constants.insert(constants.end(), gate_constants.begin(), gate_constants.end());
  detail::add_b_columns(constants, target_);
  // 41, TW, seulement à 16 colonnes : B_COLS (40) est alors posée, à 0 si l'essai ne l'a pas mise.
  const std::uint32_t tile_width = detail::cn_wino_tile_width(*channels, float_sums);
  if (tile_width != detail::kTileWidth) {
    constants.resize(41, 0);
    constants.push_back(tile_width);
  }
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(detail::cn_wino_weights(*detail::constant_input(graph_, n, lower::kConvW),
                                                            target_.weights_columns))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(detail::constant_input(graph_, n, lower::kConvB), yc.c))};
  emit(index, detail::cn_wino_shader(*channels, float_sums), std::move(constants),
       {x->binding, w, b, slope, residual, y->binding, gate_w, gate_b}, {},
       {detail::div_up(yc.w, tile_width), detail::div_up(yc.h, 2 * pairs), x->desc.n});
  // Un sous-groupe par paire de lignes et part de canaux : 32 invocations exigées.
  if (target_.subgroup_size != detail::kSubgroup) program_.dispatches.back().subgroup = detail::kSubgroup;
  if (g != nullptr) {
    // La porte n'émet plus rien. La sortie de la 3 × 3, jamais écrite, se range dans celle de la porte : sa
    // vie commence ainsi dès ce nœud, et le plan mémoire ne lui donne pas la place d'un tenseur que ce
    // dispatch lit encore.
    absorbed_.resize(graph_.nodes.size(), false);
    absorbed_[static_cast<std::size_t>(g - graph_.nodes.data())] = true;  // la porte, sans relire gate
    aliases_.resize(graph_.tensors.size());
    aliases_[n.outputs[0]] = {.parent = g->outputs[0]};
  }
  return {};
}

}  // namespace kirari::gpu::vk::net
