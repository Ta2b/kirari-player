// The cN_wino variant (vertical Winograd F(2,3) on cooperative matrices); the contract is in conv_cn_wino.h.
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

bool subgroup_ok(const Target& target) {
  return target.subgroup_size == kSubgroup ||
         (target.subgroup_min != 0 && target.subgroup_min <= kSubgroup && target.subgroup_max >= kSubgroup);
}

// Output tiles per subgroup at most in float sums (eight registers per lane each on a GeForce): beyond that,
// the four planes of two rows exceed 128 sum registers.
constexpr std::uint32_t kFloatSumsTiles = 2;

// The parts divide the C / 16 output channel tiles: 1, 2 or 4 at 64 channels, 1 or 3 at 48, 3 or 6 at 96.
bool tuning_fits(const Target& target, std::uint32_t channels, std::uint32_t pairs, std::uint32_t parts,
                 bool float_sums = false) {
  constexpr std::uint32_t kWideSumsTiles = 2;  // output tiles per subgroup without spilling (RDNA 3)
  return (pairs == 1 || pairs == 2) && parts != 0 && (channels / 16) % parts == 0 &&
         (!target.matrix_f16_sums_wide || channels / 16 / parts <= kWideSumsTiles) &&
         (!float_sums || channels / 16 / parts <= kFloatSumsTiles) &&
         pairs * parts * kSubgroup <= target.max_workgroup_invocations &&
         cn_wino_shared_bytes(channels, pairs, float_sums) <= target.max_shared_memory;
}

using Tunings = std::span<const std::array<std::uint32_t, 2>>;

// The settings offered, in order: at 64 channels, those from before the generalization; elsewhere, the most
// subgroups first (three parts at 48 channels, like the three warps of nets/span/wino.cuh).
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

// In float sums: two output tiles per subgroup at most; from 64 channels on, the sum planes of two row pairs
// exceed 48 KiB (tuning_fits sets them aside according to the card). At 96 channels, six parts first:
// DistilDRBA block 2, 96 → 96 at 68 × 120, 0.035 ms against 0.042 with three parts and 0.039 in coopmat_tb
// (per-dispatch profile, RTX 4070 Ti).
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
      return tunings(channels);  // 32 and 16: two tiles at most at each setting
  }
}

// The allowed widths of a form: the default ones, plus those of Target::wino_cn.
bool width_allowed(std::int64_t c, const Target& target, bool float_sums) {
  if (float_sums) return target.wino_cn && std::ranges::contains(kWinoFloatChannels, c);
  return std::ranges::contains(kWinoChannels, c) ||
         (target.wino_cn && std::ranges::contains(kWinoRecipeChannels, c));
}

// --- Conditions on the 3 × 3 Conv and the gate that follows it ---

// A float16 Conv without quantization grid or groups, on matrix units that sum in float16 (in float for the
// float-sum form).
bool plain_f16_conv(const lower::Node& node, const Target& target, bool float_sums) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  return node.op == lower::OpKind::Conv && attrs != nullptr && target.matrix_units &&
         (float_sums || target.matrix_f16_acc) && subgroup_ok(target) && attrs->group == 1 &&
         !(attrs->in_quant > 0.0F) && !(attrs->out_quant > 0.0F);
}

// 3 × 3 window with stride and dilation 1, padding 1: the output has the input's size.
template <typename Window>
bool same_size_3x3(const Window& win) {
  return win && win->kh == 3 && win->kw == 3 && win->sh == 1 && win->sw == 1 && win->dh == 1 &&
         win->dw == 1 && win->pt == 1 && win->pl == 1;
}

// 1 × 1 window with stride 1, without padding.
template <typename Window>
bool pointwise(const Window& win) {
  return win && win->kh == 1 && win->kw == 1 && win->sh == 1 && win->sw == 1 && win->pt == 0 && win->pl == 0;
}

// Can v, the output of the 3 × 3, stay in shared memory: no fused end that writes it otherwise, neither a
// graph output nor an alias.
bool private_result(const lower::Graph& graph, const lower::ConvAttrs& attrs, lower::TensorId v,
                    std::span<const lower::Alias> aliases) {
  if (attrs.epilogue.residual || attrs.epilogue.gate || attrs.epilogue.space > 1 ||
      std::ranges::contains(graph.outputs, v))
    return false;
  if (!aliases.empty() && aliases[v].parent != lower::kNoTensor) return false;
  return std::ranges::none_of(aliases, [&](const lower::Alias& a) { return a.parent == v; });
}

// The only node that reads v after node; nothing if there are several (v must then exist) or none.
std::optional<std::size_t> sole_reader(const lower::Graph& graph, std::size_t node, lower::TensorId v) {
  std::optional<std::size_t> reader;
  for (std::size_t k = node + 1; k < graph.nodes.size(); ++k) {
    if (!std::ranges::contains(graph.nodes[k].inputs, v)) continue;
    if (reader) return std::nullopt;
    reader = k;
  }
  return reader;
}

// SPAN's gate: a 1 × 1 Conv with a fused gate, read on v, with a residual distinct from v.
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
                                      std::ranges::contains(kWinoRecipeChannels, channels);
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
  // The fused dispatch runs at the 3 × 3's rank and reads the gate's residual there: a residual written
  // between the two would be read before its producer.
  const lower::TensorId r = g.inputs[lower::kConvResidual];
  for (std::size_t k = node + 1; k < *reader; ++k) {
    if (std::ranges::count(graph.nodes[k].outputs, r) != 0) return std::nullopt;
  }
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

// The form of a cN_wino choice if it suits the node, settings within their bounds; refusal otherwise.
std::expected<WinoForm, Refusal> checked_form(const lower::Graph& graph, const lower::Node& n,
                                              const KernelChoice& choice, const Target& target) {
  const std::optional<WinoForm> wanted = cn_wino_form(choice.variant);
  if (!wanted || choice.tuning.size() != 2)
    return refuse_node(RefusalCode::InputMismatch, n, "incomplete cN_wino tuning");
  if (cn_wino_eligible(graph, n, target, wanted->float_sums) != wanted->channels)
    return refuse_node(RefusalCode::FeatureUnavailable, n,
                       std::format("Winograd {} channels unavailable for this node", wanted->channels));
  if (!tuning_fits(target, wanted->channels, choice.tuning[0], choice.tuning[1], wanted->float_sums))
    return refuse_node(RefusalCode::InputMismatch, n, "cN_wino tuning out of bounds");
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
  // The end-of-block gate that follows, fused (lower() only, float16 sums only): the output is its own.
  const std::optional<std::size_t> gate =
      fuse_ && !float_sums ? detail::cn_wino_gate(graph_, index, aliases_) : std::optional<std::size_t>{};
  const lower::Node* g = gate ? &graph_.nodes[*gate] : nullptr;
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(g != nullptr ? g->outputs[0] : n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc =
      detail::result_desc(y->desc, attrs.epilogue);  // computed shape, before the fused DepthToSpace
  auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  // The width the dispatch uses (16 at 96 channels in float16 sums), not the default one.
  if (x->desc.n > detail::kMaxGroups || detail::div_up(yc.h, 2 * pairs) > detail::kMaxGroups ||
      detail::div_up(yc.w, detail::cn_wino_tile_width(*channels, float_sums)) > target_.max_workgroup_count_x)
    return detail::refuse_node(RefusalCode::ShapeInvalid, n, "frame too large for cN_wino");

  detail::ConvConstants e;
  auto bound_residual = conv_residual(n, attrs.epilogue, e);
  if (!bound_residual) return std::unexpected(bound_residual.error());
  Binding residual = *bound_residual;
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
              .index = add_blob(detail::matrix_b_blob(*constant_input(graph_, *g, lower::kConvW), *channels,
                                                      *channels, false, target_))};
    gate_b = {.kind = BindingKind::Blob,
              .index = add_blob(channel_floats(constant_input(graph_, *g, lower::kConvB), *channels))};
  }
  const auto slope = prelu_slope(n, attrs.epilogue, yc.c);
  if (!slope) return std::unexpected(slope.error());
  // Constants 30 to 39 of the kernel: PAIRS, WG, CG, SPACE, SPACE_CRD, then GATE and the gate's activation;
  // 40, B_COLS, only on trial (the earlier program stays the same).
  std::vector<std::uint32_t> constants = detail::conv_constants(x->desc, x->type, yc, y->type, *win, 1, e);
  constants.push_back(pairs);
  constants.push_back(pairs * parts * detail::kSubgroup);
  constants.push_back(parts);
  for (const std::uint32_t c : detail::space_constants(attrs.epilogue)) constants.push_back(c);
  constants.insert(constants.end(), gate_constants.begin(), gate_constants.end());
  detail::add_b_columns(constants, target_);
  // 41, TW, only at 16 columns: B_COLS (40) is then set, to 0 if the trial did not set it.
  const std::uint32_t tile_width = detail::cn_wino_tile_width(*channels, float_sums);
  if (tile_width != detail::kTileWidth) {
    constants.resize(41, 0);
    constants.push_back(tile_width);
  }
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(detail::cn_wino_weights(*constant_input(graph_, n, lower::kConvW),
                                                            target_.weights_columns))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), yc.c))};
  emit(index, detail::cn_wino_shader(*channels, float_sums), std::move(constants),
       {x->binding, w, b, *slope, residual, y->binding, gate_w, gate_b}, {},
       {detail::div_up(yc.w, tile_width), detail::div_up(yc.h, 2 * pairs), x->desc.n});
  // One subgroup per row pair and channel part: 32 invocations required.
  if (target_.subgroup_size != detail::kSubgroup) program_.dispatches.back().subgroup = detail::kSubgroup;
  if (g != nullptr) {
    // The gate no longer emits anything. The output of the 3 × 3, never written, is stored in the gate's: its
    // life thus starts at this node, and the memory plan does not give it the place of a tensor that this
    // dispatch still reads.
    absorbed_.resize(graph_.nodes.size(), false);
    absorbed_[static_cast<std::size_t>(g - graph_.nodes.data())] = true;  // the gate, without reading gate
                                                                          // again
    aliases_.resize(graph_.tensors.size());
    aliases_[n.outputs[0]] = {.parent = g->outputs[0]};
  }
  return {};
}

}  // namespace kirari::gpu::vk::net
