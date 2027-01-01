// Lowering of the operations without settings: element by element, sampling, windowed mean. The strided
// copies and the pixels are in net/lower_copy.cpp, the reductions in net/lower_reduce.cpp, the convolutions
// in net/lower_conv.cpp, the GMFlow operations in net/lower_matrix.cpp.
#include "gpu/vulkan/backend/net/lower.h"

#include <algorithm>
#include <bit>
#include <format>
#include <limits>
#include <variant>

#include "gpu/vulkan/backend/net/alias.h"
#include "gpu/vulkan/backend/net/conv_cn_wino.h"
#include "gpu/vulkan/backend/net/conv_depthwise.h"
#include "gpu/vulkan/backend/net/conv_ends.h"
#include "gpu/vulkan/backend/net/conv_held_stride.h"
#include "gpu/vulkan/backend/net/conv_held_sums.h"
#include "gpu/vulkan/backend/net/conv_held_wino.h"
#include "gpu/vulkan/backend/net/conv_lane_wino.h"
#include "gpu/vulkan/backend/net/conv_m8.h"
#include "gpu/vulkan/backend/net/conv_matrix_wino.h"
#include "gpu/vulkan/backend/net/conv_planes.h"
#include "gpu/vulkan/backend/net/conv_relay.h"
#include "gpu/vulkan/backend/net/conv_resident.h"
#include "gpu/vulkan/backend/net/conv_resident_matrix.h"
#include "gpu/vulkan/backend/net/conv_resident_wino.h"
#include "gpu/vulkan/backend/net/conv_window.h"
#include "gpu/vulkan/backend/net/conv_window_i8.h"
#include "gpu/vulkan/backend/net/conv_wino_tiles.h"
#include "gpu/vulkan/backend/net/in_place.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/mat_mul_matrix.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/relay_end.h"
#include "gpu/vulkan/backend/net/wave_program.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "lower/graph.h"
#include "lower/ops.h"

namespace kirari::gpu::vk::net {

using detail::count_of;
using detail::put;
using detail::put_f;
using detail::refuse_node;

namespace {

bool broadcastable(const Desc4& in, const Desc4& out) {
  const auto fits = [](std::uint32_t a, std::uint32_t y) { return a == y || a == 1; };
  return fits(in.n, out.n) && fits(in.c, out.c) && fits(in.h, out.h) && fits(in.w, out.w);
}

std::uint32_t activation_code(lower::OpKind op) {
  switch (op) {
    case lower::OpKind::Relu:
      return 1;
    case lower::OpKind::LeakyRelu:
      return 2;
    case lower::OpKind::Sigmoid:
      return 4;
    case lower::OpKind::Tanh:
      return 5;
    case lower::OpKind::Clip:
      return 6;
    case lower::OpKind::Reciprocal:
      return 7;
    case lower::OpKind::Abs:
      return 10;
    case lower::OpKind::Neg:
      return 11;
    case lower::OpKind::Erf:
      return 12;
    case lower::OpKind::Sin:
      return 13;
    case lower::OpKind::Cos:
      return 14;
    default:
      return 0;
  }
}

// The operations of the net_unary kernel (one input, value by value, or a plain view).
bool unary_kernel(lower::OpKind op) {
  switch (op) {
    case lower::OpKind::Relu:
    case lower::OpKind::LeakyRelu:
    case lower::OpKind::Sigmoid:
    case lower::OpKind::Tanh:
    case lower::OpKind::Clip:
    case lower::OpKind::Reciprocal:
    case lower::OpKind::Abs:
    case lower::OpKind::Neg:
    case lower::OpKind::Erf:
    case lower::OpKind::Sin:
    case lower::OpKind::Cos:
    case lower::OpKind::Cast:
    case lower::OpKind::Identity:
    case lower::OpKind::Reshape:
    case lower::OpKind::Unsqueeze:
    case lower::OpKind::Squeeze:
      return true;
    default:
      return false;
  }
}

// The operations of net/lower_reduce.cpp.
bool reduction_kernel(lower::OpKind op) {
  return op == lower::OpKind::ReduceMean || op == lower::OpKind::ReduceSum || op == lower::OpKind::ReduceL2 ||
         op == lower::OpKind::CumSum;
}

}  // namespace

// --- Shared helpers ---

namespace detail {

std::unexpected<Refusal> refuse_node(RefusalCode code, const lower::Node& node, std::string_view detail) {
  return std::unexpected(
      Refusal{.code = code, .detail = std::format("{} {}: {}", lower::name(node.op), node.name, detail)});
}

std::optional<std::size_t> sole_reader(const lower::Graph& graph, std::size_t node, lower::TensorId v) {
  std::optional<std::size_t> reader;
  for (std::size_t k = node + 1; k < graph.nodes.size(); ++k) {
    if (!std::ranges::contains(graph.nodes[k].inputs, v)) continue;
    if (reader) return std::nullopt;
    reader = k;
  }
  return reader;
}

bool unseen(const lower::Graph& graph, lower::TensorId v, std::span<const lower::Alias> aliases) {
  if (std::ranges::contains(graph.outputs, v)) return false;
  if (v < aliases.size() && aliases[v].parent != lower::kNoTensor) return false;
  return std::ranges::none_of(aliases, [&](const lower::Alias& a) { return a.parent == v; });
}

std::uint32_t count_of(const Desc4& d) {
  return d.n * d.c * d.h * d.w;
}

std::array<std::uint32_t, 4> dims_of(const Desc4& d) {
  return {d.n, d.c, d.h, d.w};
}

std::vector<std::uint32_t> copy_push(const Desc4& x, const Desc4& y, const CopyPush& c) {
  std::vector<std::uint32_t> p;
  put(p, x);
  put(p, y);
  p.insert(p.end(), c.iter.begin(), c.iter.end());
  p.insert(p.end(), c.out_offset.begin(), c.out_offset.end());
  for (const std::int32_t v : c.start) p.push_back(std::bit_cast<std::uint32_t>(v));
  for (const std::int32_t v : c.step) p.push_back(std::bit_cast<std::uint32_t>(v));
  p.push_back(c.perm);
  return p;
}

void put(std::vector<std::uint32_t>& push, const Desc4& d) {
  push.insert(push.end(), {d.n, d.c, d.h, d.w, d.order, d.cp});
}

void put_f(std::vector<std::uint32_t>& push, float value) {
  push.push_back(std::bit_cast<std::uint32_t>(value));
}

}  // namespace detail

// --- Binding and emitting the passes ---

std::expected<Lowerer::Bound, Refusal> Lowerer::bind(lower::TensorId id, bool any_rank) {
  if (id == lower::kNoTensor || id >= graph_.tensors.size()) {
    return std::unexpected(Refusal{RefusalCode::GraphInvalid, "tensor missing"});
  }
  auto desc = any_rank && graph_.tensors[id].dims.size() > 4 ? flat_desc(graph_, id) : desc_of(graph_, id);
  if (!desc) return std::unexpected(desc.error());
  const lower::Tensor& t = graph_.tensors[id];
  // The shaders count elements in 32 bits (count_of): a tensor beyond them is refused here, not covered in
  // part.
  if (lower::element_count(t.dims) > std::numeric_limits<std::uint32_t>::max()) {
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid, std::format("{}: more than 2^32 - 1 elements", t.name)});
  }
  Binding binding{.kind = BindingKind::Tensor, .index = id};
  if (t.kind == lower::TensorKind::Constant) {
    auto found = constants_.find(id);
    if (found == constants_.end()) found = constants_.emplace(id, add_blob(constant_blob(t))).first;
    binding = {.kind = BindingKind::Blob, .index = found->second};
  }
  // A channel slice of its parent (net/alias.h): stored at the parent's pixel stride.
  if (id < aliases_.size() && aliases_[id].channel_slab) {
    auto parent = desc_of(graph_, aliases_[id].parent);
    if (!parent) return std::unexpected(parent.error());
    desc->cp = parent->cp;
  }
  return Bound{.binding = binding, .desc = *desc, .type = type_code(graph_, id), .tensor = &t};
}

std::uint32_t Lowerer::add_blob(std::vector<std::byte> bytes) {
  program_.blobs.push_back(std::move(bytes));
  return static_cast<std::uint32_t>(program_.blobs.size() - 1);
}

std::expected<std::string, Refusal> Lowerer::shader(std::string_view base,
                                                    std::span<const Bound> tensors) const {
  const bool half = std::ranges::any_of(tensors, [](const Bound& b) { return b.type == 1; });
  if (!half) return std::string(base);
  if (!target_.f16_storage) {
    return std::unexpected(Refusal{RefusalCode::FeatureUnavailable,
                                   std::format("{}: float16 tensor without 16-bit storage", base)});
  }
  return std::format("{}_f16", base);
}

void Lowerer::emit(std::size_t node, std::string shader, std::vector<std::uint32_t> constants,
                   std::vector<Binding> bindings, std::vector<std::uint32_t> push,
                   std::array<std::uint32_t, 3> groups) {
  if (const auto* conv = std::get_if<lower::ConvAttrs>(&graph_.nodes[node].attrs);
      conv != nullptr && conv->in_slope != 1.0F) {
    constants.resize(detail::kInSlopeConstant, 0U);
    constants.push_back(std::bit_cast<std::uint32_t>(conv->in_slope));
  }
  program_.dispatches.push_back(Dispatch{.node = static_cast<std::uint32_t>(node),
                                         .shader = std::move(shader),
                                         .constants = std::move(constants),
                                         .bindings = std::move(bindings),
                                         .push = std::move(push),
                                         .groups = groups});
}

void Lowerer::emit_band(std::size_t node, std::string shader, std::vector<std::uint32_t> constants,
                        std::vector<Binding> bindings, BandDispatch band, std::uint32_t groups) {
  band.dispatch = program_.dispatches.size();
  band.last_node = static_cast<std::uint32_t>(node);
  emit(node, std::move(shader), std::move(constants), std::move(bindings), band.push.words(),
       {groups == 0 ? target_.compute_units : groups, 1, 1});
  bands_.push_back(band);
}

void Lowerer::emit_linear(std::size_t node, std::string shader, std::vector<std::uint32_t> constants,
                          std::vector<Binding> bindings, std::vector<std::uint32_t> push,
                          std::uint64_t count) {
  // Groups of 256 invocations on a 2D grid (linear_invocation of net_tensor.glsl).
  const std::uint64_t groups = std::max<std::uint64_t>(1, (count + 255) / 256);
  const std::uint64_t x = std::min<std::uint64_t>(groups, 32768);
  const std::uint64_t y = (groups + x - 1) / x;
  emit(node, std::move(shader), std::move(constants), std::move(bindings), std::move(push),
       {static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y), 1});
}

void Lowerer::absorb(std::size_t node, std::span<const std::size_t> nodes) {
  if (nodes.empty()) return;
  absorbed_.resize(graph_.nodes.size(), false);
  aliases_.resize(graph_.tensors.size());
  // What is never written is stored in the output: the life of the output thus starts at this node, and the
  // memory plan does not give it the place of a tensor that this dispatch still reads.
  const lower::TensorId output = graph_.nodes[nodes.back()].outputs[0];
  aliases_[graph_.nodes[node].outputs[0]] = {.parent = output};
  for (const std::size_t n : nodes) {
    absorbed_[n] = true;
    if (const lower::TensorId v = graph_.nodes[n].outputs[0]; v != output) aliases_[v] = {.parent = output};
  }
}

// --- Dispatching a node ---

std::expected<void, Refusal> Lowerer::conv_variant(std::size_t index, const KernelChoice& choice) {
  if (choice.variant.starts_with(detail::kMatrixResident)) return conv_resident_matrix(index, choice);
  if (choice.variant.starts_with(detail::kResidentWino)) return conv_resident_wino(index, choice);
  if (choice.variant == detail::kHeldSums) return conv_held_sums(index, choice);
  if (choice.variant == detail::kMatrixM8) return conv_matrix_m8(index, choice);
  if (choice.variant == detail::kPlanes) return conv_planes(index, choice);
  if (detail::cn_wino_channels(choice.variant)) return conv_cn_wino(index, choice);
  if (detail::wino_tiles_base(choice.variant)) return conv_wino_tiles(index, choice);
  if (choice.variant.starts_with(detail::kResident)) return conv_resident(index, choice);
  if (choice.variant == detail::kHeldWino || choice.variant == detail::kHeldWinoFloats)
    return conv_held_wino(index, choice);
  if (choice.variant == detail::kHeldStride) return conv_held_stride(index, choice);
  if (choice.variant == detail::kDepthwiseRun) return conv_depthwise(index, choice);
  if (choice.variant.starts_with(detail::kMatrixWino)) return conv_matrix_wino(index, choice);
  if (choice.variant == detail::kWindowI8) return conv_window_i8(index);
  if (choice.variant == detail::kWindowI8F16) return conv_window_i8_f16(index);
  if (choice.variant == detail::kDot4I8F16) return conv_dot4_i8_f16(index);
  if (choice.variant.starts_with(detail::kWindow) || choice.variant.starts_with(detail::kEnlarge))
    return conv_window_matrix(index, choice);
  if (choice.variant.starts_with(detail::kLaneWino)) return conv_lane_wino(index, choice);
  if (choice.variant == detail::kRelay) return conv_relay(index);
  if (choice.variant == detail::kBlockEnd) return conv_block_end(index);
  if (choice.variant == detail::kRelayEnd) return conv_relay_end(index);
  if (detail::ends_kernel(choice)) return conv_ends(index);
  return choice.variant.starts_with("coopmat") ? conv_matrix(index, choice) : conv(index, choice);
}

std::expected<void, Refusal> Lowerer::node(std::size_t index, const KernelChoice& choice) {
  if (index < absorbed_.size() && absorbed_[index]) return {};
  const lower::Node& n = graph_.nodes[index];
  const bool plain = choice.variant == "default";
  switch (n.op) {
    case lower::OpKind::Conv:
      if (auto done = conv_variant(index, choice); !done) return done;
      return conv_rim(index);
    case lower::OpKind::ConvTranspose:
      return conv_transpose(index, choice);
    default:
      break;
  }
  if (n.op == lower::OpKind::MatMul && choice.variant == detail::kMatrixProduct) return mat_mul_matrix(index);
  if (!plain && (n.op != lower::OpKind::MatMul || choice.variant != "direct"))
    return refuse_node(RefusalCode::InputMismatch, n, std::format("unknown variant {}", choice.variant));
  return plain_node(index);
}

std::expected<void, Refusal> Lowerer::plain_node(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  if (takes_strided(n)) return strided(index);
  if (unary_kernel(n.op)) return unary(index);
  if (reduction_kernel(n.op)) return reduce(index);
  switch (n.op) {
    case lower::OpKind::Add:
    case lower::OpKind::Sub:
    case lower::OpKind::Mul:
    case lower::OpKind::Div:
    case lower::OpKind::Mod:
    case lower::OpKind::PRelu:
      return binary(index);
    case lower::OpKind::Concat:
      return concat(index);
    case lower::OpKind::Split:
      return split(index);
    case lower::OpKind::Slice:
      return slice(index);
    case lower::OpKind::Transpose:
      return transpose(index);
    case lower::OpKind::DepthToSpace:
    case lower::OpKind::SpaceToDepth:
      return depth_space(index);
    case lower::OpKind::Pad:
      return pad(index);
    case lower::OpKind::Resize:
      return resize(index);
    case lower::OpKind::LumaChroma:
      return luma_chroma(index);
    case lower::OpKind::GridSample:
      return grid_sample(index);
    case lower::OpKind::Expand:
      return expand(index);
    case lower::OpKind::AveragePool:
      return average_pool(index);
    case lower::OpKind::QuantizeLinear:
      return quantize(index);
    case lower::OpKind::DequantizeLinear:
      return dequantize(index);
    default:
      return transformer(index);
  }
}

bool Lowerer::viewed(const lower::Node& node) const {
  switch (node.op) {
    case lower::OpKind::Reshape:
    case lower::OpKind::Squeeze:
    case lower::OpKind::Unsqueeze:
    case lower::OpKind::Identity:
    case lower::OpKind::Slice:
      break;
    default:
      return false;
  }
  const lower::TensorId out = node.outputs[0];
  return out < aliases_.size() && aliases_[out].parent == node.inputs[0];
}

// --- Element-wise operations ---

namespace {

// Slope (LeakyRelu) and bounds (Clip) of an element-wise operation.
struct UnaryParams {
  float alpha = 0.0F;
  float lo = -std::numeric_limits<float>::infinity();
  float hi = std::numeric_limits<float>::infinity();
};

std::expected<UnaryParams, Refusal> unary_params(const lower::Graph& graph, const lower::Node& n) {
  UnaryParams p;
  if (const auto* leaky = std::get_if<lower::LeakyReluAttrs>(&n.attrs)) p.alpha = leaky->alpha;
  if (n.op == lower::OpKind::Clip) {
    for (const std::size_t k : {std::size_t{1}, std::size_t{2}}) {
      if (!has_input(n, k)) continue;
      auto bound = const_floats(graph, n, k);
      if (!bound || bound->size() != 1)
        return refuse_node(RefusalCode::ShapeInvalid, n, "non-constant bounds");
      (k == 1 ? p.lo : p.hi) = (*bound)[0];
    }
  }
  return p;
}

}  // namespace

std::expected<void, Refusal> Lowerer::unary(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  if (viewed(n)) return {};  // Reshape and its kind, seen in their input
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const bool flat = x->desc.order == 0 && y->desc.order == 0;
  if (count_of(x->desc) != count_of(y->desc) ||
      (!flat && (x->desc.n != y->desc.n || x->desc.c != y->desc.c || x->desc.h != y->desc.h ||
                 x->desc.w != y->desc.w))) {
    return refuse_node(RefusalCode::ShapeInvalid, n, "incompatible input and output shapes");
  }
  const auto params = unary_params(graph_, n);
  if (!params) return std::unexpected(params.error());
  const auto [alpha, lo, hi] = *params;
  const std::array tensors{*x, *y};
  auto name = shader("net_unary", tensors);
  if (!name) return std::unexpected(name.error());
  // float16 from Nchw to an Nhwc16 of its own (not a slice of a Concat, whose padding would be overwritten):
  // eight channels per invocation, padding at 0 (the input copy of pass_layout.cpp).
  const bool pack8 = x->type == 1 && y->type == 1 && x->desc.order == 0 && y->desc.order == 1 &&
                     y->desc.cp == (y->desc.c + 15) / 16 * 16;
  std::vector<std::uint32_t> push;
  put(push, x->desc);
  put(push, y->desc);
  put_f(push, alpha);
  put_f(push, lo);
  put_f(push, hi);
  push.push_back(pack8 ? 2 : (flat ? 1 : 0));
  const std::uint64_t count =
      pack8 ? static_cast<std::uint64_t>(y->desc.n) * (y->desc.cp / 8) * y->desc.h * y->desc.w
            : count_of(y->desc);
  emit_linear(index, *name, {x->type, y->type, activation_code(n.op)}, {x->binding, y->binding}, push, count);
  return {};
}

std::expected<void, Refusal> Lowerer::binary(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto a = bind(n.inputs[0]);
  if (!a) return std::unexpected(a.error());
  auto b = bind(n.inputs[1]);
  if (!b) return std::unexpected(b.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  if (!broadcastable(a->desc, y->desc) || !broadcastable(b->desc, y->desc)) {
    return refuse_node(RefusalCode::ShapeInvalid, n, "broadcast outside the four axes");
  }
  std::uint32_t op = 0;
  switch (n.op) {
    case lower::OpKind::Sub:
      op = 1;
      break;
    case lower::OpKind::Mul:
      op = 2;
      break;
    case lower::OpKind::Div:
      op = 3;
      break;
    case lower::OpKind::Mod: {
      const auto* attrs = std::get_if<lower::ModAttrs>(&n.attrs);
      if (attrs == nullptr || !attrs->fmod)
        return refuse_node(RefusalCode::ShapeInvalid, n, "float Mod without fmod");
      op = 4;
      break;
    }
    case lower::OpKind::PRelu:
      op = 5;
      break;
    default:
      break;
  }
  const std::array tensors{*a, *b, *y};
  auto name = shader("net_binary", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, a->desc);
  put(push, b->desc);
  put(push, y->desc);
  emit_linear(index, *name, {a->type, b->type, y->type, op}, {a->binding, b->binding, y->binding}, push,
              count_of(y->desc));
  return {};
}

// --- Sampling and reductions ---

std::expected<void, Refusal> Lowerer::resize(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto* attrs = std::get_if<lower::ResizeAttrs>(&n.attrs);
  if (attrs == nullptr) return refuse_node(RefusalCode::GraphInvalid, n, "attributes missing");
  auto scales = resize_scales(graph_, n);
  if (!scales) return std::unexpected(scales.error());
  const std::array tensors{*x, *y};
  auto name = shader("net_resize", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, x->desc);
  put(push, y->desc);
  put_f(push, (*scales)[0]);
  put_f(push, (*scales)[1]);
  const std::uint32_t linear = attrs->mode == lower::ResizeMode::Linear ? 1 : 0;
  emit_linear(index, *name,
              {x->type, y->type, linear, static_cast<std::uint32_t>(attrs->coord),
               static_cast<std::uint32_t>(attrs->nearest)},
              {x->binding, y->binding}, push, count_of(y->desc));
  return {};
}

// One invocation per R'G'B' pixel: its 2 × 2 output pixels in each plane, the colour of its 3 × 3 neighbours
// read again from cache. All in planes: the luma has only one channel, R'G'B' and the output are the
// network's input and output.
std::expected<void, Refusal> Lowerer::luma_chroma(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  const auto* attrs = std::get_if<lower::LumaChromaAttrs>(&n.attrs);
  if (attrs == nullptr) return refuse_node(RefusalCode::GraphInvalid, n, "attributes missing");
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto luma = bind(n.inputs[1]);
  if (!luma) return std::unexpected(luma.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4& d = x->desc;
  if (d.order != 0 || luma->desc.order != 0 || y->desc.order != 0 || d.c != 3 || luma->desc.c != 1 ||
      y->desc.c != 3 || luma->desc.h != 2 * d.h || luma->desc.w != 2 * d.w || y->desc.h != 2 * d.h ||
      y->desc.w != 2 * d.w || luma->desc.n != d.n || y->desc.n != d.n) {
    return refuse_node(RefusalCode::ShapeInvalid, n, "R'G'B', luma and output in planes, ×2 expected");
  }
  const std::array tensors{*x, *luma, *y};
  auto name = shader("net_luma_chroma", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, d);
  for (const float w : attrs->luma) put_f(push, w);
  for (const float bound : {attrs->lo, attrs->hi, attrs->out_lo, attrs->out_hi}) put_f(push, bound);
  emit_linear(index, *name, {x->type, luma->type, y->type}, {x->binding, luma->binding, y->binding}, push,
              static_cast<std::uint64_t>(d.n) * d.h * d.w);
  return {};
}

std::expected<void, Refusal> Lowerer::grid_sample(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto g = bind(n.inputs[1]);
  if (!g) return std::unexpected(g.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto* attrs = std::get_if<lower::GridSampleAttrs>(&n.attrs);
  if (attrs == nullptr) return refuse_node(RefusalCode::GraphInvalid, n, "attributes missing");
  const std::array tensors{*x, *g, *y};
  auto name = shader("net_grid_sample", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, x->desc);
  put(push, g->desc);
  put(push, y->desc);
  emit_linear(index, *name,
              {x->type, g->type, y->type, attrs->mode == lower::GridMode::Nearest ? 1U : 0U,
               attrs->padding == lower::GridPadding::Border ? 1U : 0U, attrs->align_corners ? 1U : 0U,
               attrs->grid_nchw ? 1U : 0U},
              {x->binding, g->binding, y->binding}, push, count_of(y->desc));
  return {};
}

std::expected<void, Refusal> Lowerer::average_pool(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto win = pool_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const auto* attrs = std::get_if<lower::PoolAttrs>(&n.attrs);
  const std::array tensors{*x, *y};
  auto name = shader("net_avg_pool", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, x->desc);
  put(push, y->desc);
  push.insert(push.end(), {win->kh, win->kw, win->sh, win->sw, win->pt, win->pl,
                           attrs != nullptr && attrs->count_include_pad ? 1U : 0U});
  emit_linear(index, *name, {x->type, y->type}, {x->binding, y->binding}, push, count_of(y->desc));
  return {};
}

std::expected<void, Refusal> Lowerer::quantize(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto s = const_floats(graph_, n, 1);
  if (!s || s->size() != 1 || !((*s)[0] > 0.0F))
    return refuse_node(RefusalCode::ShapeInvalid, n, "scalar positive quantization scale expected");
  if (x->desc.order != 1 || y->desc.order != 1 || x->desc.cp % 16 != 0)
    return refuse_node(RefusalCode::ShapeInvalid, n, "QuantizeLinear requires Nhwc16 aligned to 16");
  const std::uint32_t packs = x->desc.n * x->desc.h * x->desc.w * (x->desc.cp / 16U);
  std::vector<std::uint32_t> push{packs};
  put_f(push, 1.0F / (*s)[0]);
  emit_linear(index, "net_quantize_i8", {x->type}, {x->binding, y->binding}, push, packs);
  return {};
}

std::expected<void, Refusal> Lowerer::dequantize(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto s = const_floats(graph_, n, 1);
  if (!s || s->size() != 1 || !((*s)[0] > 0.0F))
    return refuse_node(RefusalCode::ShapeInvalid, n, "scalar positive dequantization scale expected");
  if (x->desc.order != 1 || y->desc.order != 1 || x->desc.cp % 16 != 0)
    return refuse_node(RefusalCode::ShapeInvalid, n, "DequantizeLinear requires Nhwc16 aligned to 16");
  const std::uint32_t packs = x->desc.n * x->desc.h * x->desc.w * (x->desc.cp / 16U);
  std::vector<std::uint32_t> push{packs};
  put_f(push, (*s)[0]);
  emit_linear(index, "net_dequantize_i8", {y->type}, {x->binding, y->binding}, push, packs);
  return {};
}

// --- Entry points ---

std::expected<Program, Refusal> lower(const lower::Graph& graph, std::span<const KernelChoice> choices,
                                      const Target& target, std::uint32_t waves) {
  if (choices.size() != graph.nodes.size()) {
    return std::unexpected(
        Refusal{RefusalCode::InputMismatch,
                std::format("{} choices for {} nodes", choices.size(), graph.nodes.size())});
  }
  Lowerer lowerer(graph, target,
                  plan_aliases(graph, target.storage_alignment, target.concat_in_place, target.split_views));
  lowerer.fuse_across_nodes(choices);
  if (auto ok = lowerer.take_two_nodes(choices); !ok) return std::unexpected(ok.error());
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    if (auto ok = lowerer.node(k, choices[k]); !ok) return std::unexpected(ok.error());
  }
  const std::vector<BandDispatch> bands(lowerer.bands().begin(), lowerer.bands().end());
  Program program = lowerer.take();
  // Without a buffer in common, no barrier separates them (compute/recording.h).
  for (lower::Together& group : lower::convs_side_by_side(graph))
    add_together(program.together, std::move(group));
  if (waves == 1) {
    write_in_place(graph, program);
    return program;
  }
  if (!run_in_waves(graph, bands, waves, program))
    return std::unexpected(
        Refusal{RefusalCode::InputMismatch, std::format("program without {} waves", waves)});
  return program;
}

std::expected<std::vector<KernelChoice>, Refusal> default_choices(const lower::Graph& graph,
                                                                  const Target& target) {
  std::vector<KernelChoice> choices;
  choices.reserve(graph.nodes.size());
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    auto options = candidates(graph, k, target);
    if (!options) return std::unexpected(options.error());
    choices.push_back(options->front());
  }
  return choices;
}

}  // namespace kirari::gpu::vk::net
