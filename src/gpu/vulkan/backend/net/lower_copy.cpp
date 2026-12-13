// Abaissement des copies à pas (Concat, Split, Slice, Transpose, Expand : net_copy.comp) et des
// réarrangements de pixels (DepthToSpace, SpaceToDepth, Pad). Le reste est dans net/lower.cpp.
#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <variant>

#include "gpu/vulkan/backend/net/alias.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "lower/graph.h"
#include "lower/ops.h"

namespace kirari::gpu::vk::net {
namespace {
constexpr std::size_t kConcatInputs = 8;  // entrées de net_concat.comp
}  // namespace

using detail::copy_push;
using detail::CopyPush;
using detail::count_of;
using detail::dims_of;
using detail::put;
using detail::put_f;
using detail::refuse_node;

namespace {

// Le seul lecteur du tenseur joint, si le motif y est : Concat de quatre phases sur l'axe des canaux,
// tenseur ni sorti, ni rangé ailleurs, ni hôte d'un autre, lu une fois par un DepthToSpace DCR 2 × 2 placé
// après lui.
std::optional<std::size_t> phase_space_reader(const lower::Graph& graph,
                                              const std::vector<lower::Alias>& aliases, std::size_t index) {
  const lower::Node& n = graph.nodes[index];
  const auto* attrs = std::get_if<lower::AxisAttrs>(&n.attrs);
  if (attrs == nullptr || n.inputs.size() != 4 || n.outputs.size() != 1) return std::nullopt;
  const lower::TensorId joined = n.outputs[0];
  if (graph.tensors[joined].dims.size() != 4 || (attrs->axis != 1 && attrs->axis != -3) ||
      std::ranges::count(graph.outputs, joined) != 0)
    return std::nullopt;
  if (joined < aliases.size() && aliases[joined].parent != lower::kNoTensor) return std::nullopt;
  if (std::ranges::any_of(aliases, [&](const lower::Alias& a) { return a.parent == joined; }))
    return std::nullopt;
  std::size_t reader = lower::kNoNode;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto uses = std::ranges::count(graph.nodes[k].inputs, joined);
    if (uses == 0) continue;
    if (reader != lower::kNoNode || uses != 1) return std::nullopt;
    reader = k;
  }
  if (reader == lower::kNoNode || reader <= index) return std::nullopt;
  const lower::Node& space = graph.nodes[reader];
  const auto* block = std::get_if<lower::BlockAttrs>(&space.attrs);
  if (space.op != lower::OpKind::DepthToSpace || block == nullptr || block->blocksize != 2 ||
      block->mode != lower::BlockMode::Dcr || space.inputs[0] != joined)
    return std::nullopt;
  return reader;
}

// La mémoire partagée de net_phase_space.comp au plus : 4 phases × 32 pixels × 64 canaux en float (moitié
// jusqu'à 32 canaux). Au-delà du minimum de Vulkan (16 Kio) : un appareil qui en offre moins garde le Concat
// et le DepthToSpace.
constexpr std::uint32_t kPhaseSpaceShared = 4 * 32 * 64 * 4;

// Quatre phases de même forme, sortie deux fois plus grande, au plus 64 canaux (net_phase_space.comp).
bool phase_space_shapes(std::span<const Desc4> phases, const Desc4& y) {
  const Desc4& x = phases.front();
  const auto same = [&](const Desc4& b) {
    return b.n == x.n && b.c == x.c && b.h == x.h && b.w == x.w && b.order == x.order && b.cp == x.cp;
  };
  return std::ranges::all_of(phases, same) && x.c <= 64 && y.n == x.n && y.c == x.c && y.h == 2 * x.h &&
         y.w == 2 * x.w;
}

}  // namespace

std::optional<std::expected<void, Refusal>> Lowerer::phase_space(std::size_t index) {
  if (target_.max_shared_memory < kPhaseSpaceShared) return std::nullopt;
  const std::optional<std::size_t> found = phase_space_reader(graph_, aliases_, index);
  if (!found) return std::nullopt;
  const std::size_t reader = *found;
  const lower::Node& n = graph_.nodes[index];
  const lower::TensorId joined = n.outputs[0];
  const lower::Tensor& whole = graph_.tensors[joined];
  const lower::Node& space = graph_.nodes[reader];
  // La sortie rangée à la place du tenseur concaténé (sa vie commence à ce nœud, net/alias.h) : elle doit le
  // contenir.
  const lower::TensorId out = space.outputs[0];
  if (lower::storage_bytes(whole) > lower::storage_bytes(graph_.tensors[out])) return std::nullopt;
  std::vector<Bound> tensors;
  for (const lower::TensorId id : n.inputs) {
    auto x = bind(id);
    if (!x) return std::unexpected(x.error());
    tensors.push_back(*x);
  }
  auto y = bind(out);
  if (!y) return std::unexpected(y.error());
  const Desc4 x = tensors[0].desc;  // une copie : tensors grandit plus bas
  const std::array<Desc4, 4> phases{tensors[0].desc, tensors[1].desc, tensors[2].desc, tensors[3].desc};
  if (!phase_space_shapes(phases, y->desc)) return std::nullopt;
  std::vector<std::uint32_t> constants;
  std::vector<Binding> bindings;
  for (const Bound& b : tensors) {
    constants.push_back(b.type);
    bindings.push_back(b.binding);
  }
  constants.push_back(y->type);
  bindings.push_back(y->binding);
  // CH (5) : 32 canaux de mémoire partagée suffisent jusqu'à 32 canaux. VEC (6) : phases float16 en Nhwc16,
  // lues par huit canaux.
  constants.push_back(x.c <= 32 ? 32 : 64);
  const bool vec = x.order == 1 && x.cp % 8 == 0 &&
                   std::ranges::all_of(tensors, [](const Bound& b) { return b.type == 1; });
  constants.push_back(vec ? 1 : 0);
  // STORE8 (7) : huit pixels de sortie par écriture de 16 octets ; largeur multiple de 8 (chaque rangée
  // commence sur un uvec4 de la vue), conversions exactes (phases float16).
  const bool store8 = y->type == 1 && y->desc.order == 0 && y->desc.w % 8 == 0 &&
                      std::ranges::all_of(tensors, [](const Bound& b) { return b.type == 1; });
  constants.push_back(store8 ? 1 : 0);
  tensors.push_back(*y);
  auto name = shader("net_phase_space", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, x);
  put(push, y->desc);
  emit(index, *name, std::move(constants), std::move(bindings), std::move(push),
       {(x.w + 31) / 32, x.h * x.n, 1});
  absorbed_.resize(graph_.nodes.size(), false);
  absorbed_[reader] = true;
  aliases_.resize(graph_.tensors.size());
  aliases_[joined] = {.parent = out};
  return std::expected<void, Refusal>{};
}

std::expected<void, Refusal> Lowerer::concat(std::size_t index) {
  if (auto fused = phase_space(index)) return *fused;
  const lower::Node& n = graph_.nodes[index];
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto* attrs = std::get_if<lower::AxisAttrs>(&n.attrs);
  if (attrs == nullptr) return refuse_node(RefusalCode::GraphInvalid, n, "attributs absents");
  auto axis = axis4(n, attrs->axis, y->tensor->dims.size());
  if (!axis) return std::unexpected(axis.error());
  const auto rank = static_cast<std::int64_t>(y->tensor->dims.size());
  const auto logical = static_cast<std::size_t>(attrs->axis < 0 ? attrs->axis + rank : attrs->axis);
  struct Part {
    Bound x;
    CopyPush c;
    bool in_place = false;  // déjà écrite par son producteur dans sa tranche
  };
  std::vector<Part> parts;
  std::uint32_t offset = 0;
  std::int64_t start = 0;
  for (const lower::TensorId id : n.inputs) {
    auto x = bind(id);
    if (!x) return std::unexpected(x.error());
    CopyPush c{.iter = dims_of(x->desc)};
    c.out_offset[*axis] = offset;
    offset += c.iter[*axis];
    // Entrée déjà écrite en place par son producteur.
    const auto bytes = slab_offset(*y->tensor, logical, start);
    start += x->tensor->dims[logical];
    // Ou entrée Nhwc16 écrite en place par sa Conv, dans sa tranche de canaux.
    const bool in_place = (bytes && aliased(aliases_, id, n.outputs[0], *bytes)) ||
                          (*axis == 1 && channel_slab_of(aliases_, id, n.outputs[0],
                                                         static_cast<std::uint64_t>(c.out_offset[1]) *
                                                             lower::element_size(x->tensor->type)));
    parts.push_back({.x = *x, .c = c, .in_place = in_place});
  }
  const auto copied = std::ranges::count(parts, false, &Part::in_place);
  // Sur les canaux, deux entrées ou plus à copier : une passe sur la sortie par paquet de 8 entrées
  // (net_concat.comp).
  if (*axis == 1 && copied >= 2) {
    for (std::size_t from = 0; from < parts.size(); from += kConcatInputs) {
      const std::size_t count = std::min(kConcatInputs, parts.size() - from);
      if (std::ranges::all_of(parts.begin() + static_cast<std::ptrdiff_t>(from),
                              parts.begin() + static_cast<std::ptrdiff_t>(from + count),
                              [](const Part& p) { return p.in_place; }))
        continue;
      std::vector<Bound> tensors{*y};
      std::vector<std::uint32_t> constants{y->type, static_cast<std::uint32_t>(count)};
      std::vector<Binding> bindings;
      std::vector<std::uint32_t> views;
      std::uint32_t skip = 0;
      for (std::size_t k = 0; k < kConcatInputs; ++k) {
        if (k >= count) {
          constants.push_back(0);
          bindings.push_back(Binding{});
          continue;
        }
        const Part& part = parts[from + k];
        tensors.push_back(part.x);
        constants.push_back(part.x.type);
        bindings.push_back(part.x.binding);
        if (part.in_place) skip |= 1U << k;
        put(views, part.x.desc);
        views.push_back(part.c.out_offset[1]);
        views.push_back(part.c.iter[1]);
      }
      constants.push_back(skip);
      // Une invocation par pixel quand la sortie est en float16 Nhwc16 d'au plus 64 canaux rangés (PIXELS).
      const bool pixels = y->type == 1 && y->desc.order == 1 && y->desc.cp <= 64;
      constants.push_back(pixels ? 1 : 0);
      bindings.push_back(y->binding);
      std::vector<std::byte> blob(views.size() * sizeof(std::uint32_t));
      std::memcpy(blob.data(), views.data(), blob.size());
      bindings.push_back({.kind = BindingKind::Blob, .index = add_blob(std::move(blob))});
      auto name = shader("net_concat", tensors);
      if (!name) return std::unexpected(name.error());
      std::vector<std::uint32_t> push;
      put(push, y->desc);
      emit_linear(index, *name, std::move(constants), std::move(bindings), std::move(push),
                  count_of(y->desc));
    }
    return {};
  }
  for (const Part& part : parts) {
    if (part.in_place) continue;
    const std::array tensors{part.x, *y};
    auto name = shader("net_copy", tensors);
    if (!name) return std::unexpected(name.error());
    emit_linear(index, *name, {part.x.type, y->type}, {part.x.binding, y->binding},
                copy_push(part.x.desc, y->desc, part.c), count_of(part.x.desc));
  }
  return {};
}

std::expected<void, Refusal> Lowerer::split(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  const auto* attrs = std::get_if<lower::SplitAttrs>(&n.attrs);
  if (attrs == nullptr) return refuse_node(RefusalCode::GraphInvalid, n, "attributs absents");
  auto axis = axis4(n, attrs->axis, x->tensor->dims.size());
  if (!axis) return std::unexpected(axis.error());
  std::int32_t offset = 0;
  for (const lower::TensorId id : n.outputs) {
    auto y = bind(id);
    if (!y) return std::unexpected(y.error());
    CopyPush c{.iter = dims_of(y->desc)};
    c.start[*axis] = offset;
    offset += static_cast<std::int32_t>(c.iter[*axis]);
    if (id < aliases_.size() && aliases_[id].parent == n.inputs[0]) continue;  // lue dans sa source
    const std::array tensors{*x, *y};
    auto name = shader("net_copy", tensors);
    if (!name) return std::unexpected(name.error());
    emit_linear(index, *name, {x->type, y->type}, {x->binding, y->binding}, copy_push(x->desc, y->desc, c),
                count_of(y->desc));
  }
  return {};
}

std::expected<void, Refusal> Lowerer::slice(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  if (viewed(n)) return {};
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto plan = slice_plan(graph_, n);
  if (!plan) return std::unexpected(plan.error());
  const std::size_t skip = 4 - plan->size();
  CopyPush c{.iter = dims_of(y->desc)};
  for (std::size_t k = 0; k < plan->size(); ++k) {
    c.start[skip + k] = static_cast<std::int32_t>((*plan)[k].start);
    c.step[skip + k] = static_cast<std::int32_t>((*plan)[k].step);
  }
  const std::array tensors{*x, *y};
  auto name = shader("net_copy", tensors);
  if (!name) return std::unexpected(name.error());
  emit_linear(index, *name, {x->type, y->type}, {x->binding, y->binding}, copy_push(x->desc, y->desc, c),
              count_of(y->desc));
  return {};
}

// Expand : une copie dont les axes diffusés gardent la même coordonnée d'entrée (pas nul).
std::expected<void, Refusal> Lowerer::expand(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const std::array<std::uint32_t, 4> from = dims_of(x->desc);
  CopyPush c{.iter = dims_of(y->desc)};
  for (std::size_t k = 0; k < 4; ++k) {
    if (from[k] == c.iter[k]) continue;
    if (from[k] != 1) return refuse_node(RefusalCode::ShapeInvalid, n, "diffusion hors des quatre axes");
    c.step[k] = 0;
  }
  const std::array tensors{*x, *y};
  auto name = shader("net_copy", tensors);
  if (!name) return std::unexpected(name.error());
  emit_linear(index, *name, {x->type, y->type}, {x->binding, y->binding}, copy_push(x->desc, y->desc, c),
              count_of(y->desc));
  return {};
}

std::expected<void, Refusal> Lowerer::transpose(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const std::size_t rank = x->tensor->dims.size();
  lower::Dims perm;
  if (const auto* attrs = std::get_if<lower::TransposeAttrs>(&n.attrs)) perm = attrs->perm;
  if (perm.empty()) {
    for (std::size_t k = rank; k-- > 0;) perm.push_back(static_cast<std::int64_t>(k));
  }
  if (perm.size() != rank) return refuse_node(RefusalCode::ShapeInvalid, n, "permutation d'un autre rang");
  const std::size_t skip = 4 - rank;
  CopyPush c{.iter = dims_of(y->desc), .perm = 0};
  for (std::size_t k = 0; k < 4; ++k) {
    const auto axis = k < skip
                          ? static_cast<std::uint32_t>(k)
                          : static_cast<std::uint32_t>(perm[k - skip]) + static_cast<std::uint32_t>(skip);
    c.perm |= axis << (2 * k);
  }
  const std::array tensors{*x, *y};
  auto name = shader("net_copy", tensors);
  if (!name) return std::unexpected(name.error());
  emit_linear(index, *name, {x->type, y->type}, {x->binding, y->binding}, copy_push(x->desc, y->desc, c),
              count_of(y->desc));
  return {};
}

std::expected<void, Refusal> Lowerer::depth_space(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto* attrs = std::get_if<lower::BlockAttrs>(&n.attrs);
  if (attrs == nullptr || attrs->blocksize < 1)
    return refuse_node(RefusalCode::GraphInvalid, n, "blocksize absent");
  const std::uint32_t crd = attrs->mode == lower::BlockMode::Crd ? 1 : 0;
  const std::uint32_t mode = (n.op == lower::OpKind::SpaceToDepth ? 2U : 0U) + crd;
  const std::array tensors{*x, *y};
  auto name = shader("net_depth_space", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, x->desc);
  put(push, y->desc);
  push.push_back(static_cast<std::uint32_t>(attrs->blocksize));
  emit_linear(index, *name, {x->type, y->type, mode}, {x->binding, y->binding}, push, count_of(y->desc));
  return {};
}

std::expected<void, Refusal> Lowerer::pad(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto begins = pad_begins(graph_, n);
  if (!begins) return std::unexpected(begins.error());
  auto fill = pad_value(graph_, n);
  if (!fill) return std::unexpected(fill.error());
  std::uint32_t mode = 0;
  if (const auto* attrs = std::get_if<lower::PadAttrs>(&n.attrs)) {
    mode = attrs->mode == lower::PadMode::Reflect ? 1U : (attrs->mode == lower::PadMode::Edge ? 2U : 0U);
  }
  const std::array tensors{*x, *y};
  auto name = shader("net_pad", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, x->desc);
  put(push, y->desc);
  std::array<std::int32_t, 4> begin4{};
  const std::size_t skip = 4 - begins->size();
  for (std::size_t k = 0; k < begins->size(); ++k) begin4[skip + k] = static_cast<std::int32_t>((*begins)[k]);
  for (const std::int32_t v : begin4) push.push_back(std::bit_cast<std::uint32_t>(v));
  put_f(push, *fill);
  emit_linear(index, *name, {x->type, y->type, mode}, {x->binding, y->binding}, push, count_of(y->desc));
  return {};
}

}  // namespace kirari::gpu::vk::net
