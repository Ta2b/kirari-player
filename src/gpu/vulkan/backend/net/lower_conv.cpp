// Lowering of the convolutions and choice of the candidates of each node: direct Conv (float or packed fp16),
// 3 × 3 Conv through Winograd, Conv on cooperative matrices, direct ConvTranspose.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <optional>
#include <variant>

#include "gpu/vulkan/backend/net/conv_cn_wino.h"
#include "gpu/vulkan/backend/net/conv_depthwise.h"
#include "gpu/vulkan/backend/net/conv_float_twins.h"
#include "gpu/vulkan/backend/net/conv_held_stride.h"
#include "gpu/vulkan/backend/net/conv_held_sums.h"
#include "gpu/vulkan/backend/net/conv_held_wino.h"
#include "gpu/vulkan/backend/net/conv_lane_wino.h"
#include "gpu/vulkan/backend/net/conv_m8.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/conv_matrix_wino.h"
#include "gpu/vulkan/backend/net/conv_planes.h"
#include "gpu/vulkan/backend/net/conv_relay.h"
#include "gpu/vulkan/backend/net/conv_resident.h"
#include "gpu/vulkan/backend/net/conv_resident_matrix.h"
#include "gpu/vulkan/backend/net/conv_window.h"
#include "gpu/vulkan/backend/net/conv_window_i8.h"
#include "gpu/vulkan/backend/net/conv_wino_tiles.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/mat_mul_matrix.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "lower/graph.h"
#include "lower/ops.h"

namespace kirari::gpu::vk::net {

// --- Sizes and shared constants of the kernels ---

std::uint32_t detail::matrix_shared_bytes(std::uint32_t subgroups, std::uint32_t tm, std::uint32_t kc,
                                          std::uint32_t np) {
  const std::uint32_t row = (kc / 8) + ((kc / 32) + 1) / 2;
  const std::uint32_t b_quads = np == 0 ? 1 : kc * np / 8;  // BBUF: one uvec4 without shared B
  return (2 * subgroups * tm * 16 * row * 16) + (subgroups * 256 * 4) + (2 * b_quads * 16);
}

std::uint32_t detail::matrix_halo_shared_bytes(std::uint32_t subgroups, std::uint32_t kc, std::uint32_t hpix,
                                               std::uint32_t windows) {
  const std::uint32_t row = (kc / 8) + ((kc / 32) + 1) / 2;
  return (windows * hpix * row * 16) + (subgroups * 256 * 4) + (2 * 16);
}

std::uint32_t detail::matrix_halo_pixels(std::uint32_t rows, std::uint32_t kh, std::uint32_t kw,
                                         std::uint32_t dh, std::uint32_t dw, std::uint32_t sh,
                                         std::uint32_t sw) {
  return (((rows - 1) * sh) + ((kh - 1) * dh) + 1) * ((15 * sw) + ((kw - 1) * dw) + 1);
}

Desc4 detail::result_desc(const Desc4& y, const lower::Epilogue& e) {
  if (e.space < 2) return y;
  const auto b = static_cast<std::uint32_t>(e.space);
  Desc4 r = y;
  r.c = y.c * b * b;
  r.h = y.h / b;
  r.w = y.w / b;
  return r;
}

std::array<std::uint32_t, 2> detail::space_constants(const lower::Epilogue& e) {
  return {static_cast<std::uint32_t>(e.space), e.space_mode == lower::BlockMode::Crd ? 1U : 0U};
}

std::vector<std::uint32_t> detail::conv_constants(const Desc4& x, std::uint32_t tx, const Desc4& y,
                                                  std::uint32_t ty, const Window& w, std::uint32_t groups,
                                                  const ConvConstants& e) {
  return {tx,
          ty,
          e.tr,
          x.order,
          y.order,
          e.lr,
          x.cp,
          y.cp,
          e.crp,
          x.n,
          x.c,
          x.h,
          x.w,
          y.c,
          y.h,
          y.w,
          w.kh,
          w.kw,
          w.sh,
          w.sw,
          w.dh,
          w.dw,
          w.pt,
          w.pl,
          groups,
          e.act,
          std::bit_cast<std::uint32_t>(e.alpha),
          std::bit_cast<std::uint32_t>(e.lo),
          std::bit_cast<std::uint32_t>(e.hi),
          e.residual};
}

// --- Shape eligibility ---

namespace {

using detail::conv_constants;
using detail::ConvConstants;
using detail::kMatrix;
using detail::kMatrixAcc16;
using detail::matrix_b_blob;
using detail::matrix_halo_step_channels;
using detail::matrix_step_channels;
using detail::matrix_subgroup;
using detail::matrix_tiles;
using detail::MatrixTuning;
using detail::result_desc;
using detail::space_constants;

constexpr std::string_view kDirect = "direct";
constexpr std::string_view kPacked = "direct_f16p";
constexpr std::string_view kWinograd = "winograd";  // F(2×2, 3×3)
// K slices at most, and the K split offered up to this many output pixels: the bounds of the matrix kernels.
constexpr std::uint32_t kMaxSplit = detail::kMatrixMaxSplit;
constexpr std::uint64_t kSplitMaxPixels = detail::kMatrixSplitMaxPixels;
constexpr std::string_view kWinogradPacked = "winograd_f16p";  // F(2×2, 3×3) in packed fp16
constexpr std::string_view kTiled = "tiled";  // tiles in shared memory (net_conv.glsl, KIRARI_CONV_TILED)
constexpr std::string_view kDepthwise = "depthwise";  // one quad of channels per invocation (KIRARI_CONV_DW)

using detail::div_up;
using detail::kMaxGroups;
using detail::refuse_node;

// Default quads: 16 output channels per invocation when there are enough.
std::uint32_t default_quads(std::uint32_t cout_g) {
  return cout_g >= 16 ? 4 : (cout_g >= 8 ? 2 : 1);
}

std::uint32_t groups_of(const lower::Node& node) {
  if (const auto* a = std::get_if<lower::ConvAttrs>(&node.attrs)) return static_cast<std::uint32_t>(a->group);
  if (const auto* a = std::get_if<lower::ConvTransposeAttrs>(&node.attrs))
    return static_cast<std::uint32_t>(a->group);
  return 1;
}

// Shape computed by a Conv before its fused DepthToSpace (dims otherwise).
lower::Dims result_dims(const lower::Node& node, const lower::Dims& dims) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  return attrs != nullptr ? lower::conv_result_dims(dims, attrs->epilogue) : dims;
}

// Does the coopmat variant suit this node? float16 input in Nhwc16, single group.
constexpr std::uint32_t kMatrixFirstMinChannels = 4;

bool matrix_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  if (!target.matrix_units || target.subgroup_size == 0 || groups_of(node) != 1) return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || y.dims.size() != 4) return false;
  const lower::Dims result = result_dims(node, y.dims);
  return x.type == lower::DataType::F16 && x.layout == lower::Layout::Nhwc16 &&
         matrix_tiles(static_cast<std::uint32_t>(result[1])) <= 16 &&
         constant_input(graph, node, lower::kConvW) != nullptr;
}

// Does the register epilogue of the coopmat variant (DIRECT_EPI) suit? float16 output in Nhwc16 without fused
// DepthToSpace or gate, float16 residual in Nhwc16, no PRelu (per-channel slope), output channels a multiple
// of 16 (no padding written).
bool direct_epilogue_eligible(const lower::Graph& graph, const lower::Node& node) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (attrs == nullptr || attrs->epilogue.gate || attrs->epilogue.space > 1 ||
      attrs->epilogue.act == lower::Activation::PRelu) {
    return false;
  }
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (y.type != lower::DataType::F16 || y.layout != lower::Layout::Nhwc16 || y.dims.size() != 4 ||
      y.dims[1] % 16 != 0)
    return false;
  if (attrs->epilogue.residual) {
    const lower::Tensor& r = graph.tensors[node.inputs[lower::kConvResidual]];
    if (r.type != lower::DataType::F16 || r.layout != lower::Layout::Nhwc16) return false;
  }
  return true;
}

// Bias of the register epilogue: 16 identical rows of np floats (loaded as a tile), then the 16 × 16 identity
// in float16, which adds the residual through a product.
std::vector<std::byte> replicated_bias(const std::vector<std::byte>& row, std::uint32_t np) {
  const std::size_t line = static_cast<std::size_t>(np) * sizeof(float);
  std::vector<std::byte> out((16 * line) + (256 * sizeof(std::uint16_t)));
  for (std::size_t r = 0; r < 16; ++r)
    std::memcpy(out.data() + (r * line), row.data(), std::min(row.size(), line));
  constexpr std::uint16_t kOne = 0x3C00;  // 1.0 in float16
  for (std::size_t i = 0; i < 16; ++i) std::memcpy(out.data() + (16 * line) + ((i * 17) * 2), &kOne, 2);
  return out;
}

// The constants of net_conv_reduce (those of the direct Conv up to SPLIT), returned; then FLUSH, constant 38
// of the direct kernel in packed fp16, added to those of the Conv alone and only on trial
// (Target::f16p_flush): without it, the earlier program stays the same.
std::vector<std::uint32_t> reduce_then_flush(std::vector<std::uint32_t>& constants, const Target& target,
                                             bool packed) {
  std::vector<std::uint32_t> reduce = constants;
  if (packed && target.f16p_flush != 0) constants.push_back(target.f16p_flush);
  return reduce;
}

// Constants 37 to 40 of coopmat (DIRECT_EPI, HALO, NTG, SPLIT), then B_COLS on trial; then STORE16 (42) under
// Target::store16, B_COLS set to 0 before it without weights in columns. Without it, the earlier program.
void add_matrix_tail(std::vector<std::uint32_t>& constants, std::initializer_list<std::uint32_t> tail,
                     const Target& target) {
  constants.insert(constants.end(), tail);
  detail::add_b_columns(constants, target);
  if (!target.store16) return;
  if (!target.weights_columns) constants.push_back(0);
  constants.push_back(1);
}

// What a coopmat setting has that is impossible in itself, empty if it holds: bounds of tm and of the
// subgroups, flags at 0 or 1, register epilogue where it suits (no_direct: float16 sums or a node that does
// not allow it), halo without shared B, weights by tiles in float16 or float sums only.
std::string_view matrix_tuning_problem(const MatrixTuning& t, bool no_direct) {
  if (t.tm < 1 || t.subgroups < 1 || t.shared_b > 1 || t.tiled_b > 1) return "coopmat tuning out of bounds";
  if (t.direct > 1 || (t.direct == 1 && no_direct)) return "register epilogue impossible for this node";
  if (t.halo > 1 || (t.halo == 1 && t.shared_b != 0)) return "halo tiles out of bounds";
  return {};
}

// Winograd F(2×2, 3×3) (net_conv_wino.glsl): 3 × 3 Conv with stride 1 without dilation or groups, float16
// input in Nhwc16 (read two channels per uint), constant weights.
bool winograd_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  if (node.op != lower::OpKind::Conv || !target.f16_storage || groups_of(node) != 1 ||
      constant_input(graph, node, lower::kConvW) == nullptr) {
    return false;
  }
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  if (!x.known || x.type != lower::DataType::F16 || x.layout != lower::Layout::Nhwc16) return false;
  const auto win = conv_window(graph, node);
  if (!win || win->kh != 3 || win->kw != 3 || win->sh != 1 || win->sw != 1 || win->dh != 1 || win->dw != 1)
    return false;
  // All 2 × 2 tiles in a row on x: at most 65535 groups of 64, the limit Vulkan guarantees.
  const lower::Dims& y = graph.tensors[node.outputs[0]].dims;
  return y.size() == 4 && ((y[2] + 1) / 2) * ((y[3] + 1) / 2) <= std::int64_t{65535} * 64;
}

// Conv by tiles in shared memory (without groups, float16 input in Nhwc16, float sums): {quads, invocations,
// quads per invocation, 0, K slices}, then the packs of 4 pixels per invocation when there are two.
bool tiled_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  if (node.op != lower::OpKind::Conv || !target.f16_storage || groups_of(node) != 1 ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  return x.known && x.type == lower::DataType::F16 && x.layout == lower::Layout::Nhwc16;
}

// Depthwise Conv (one input channel per output channel, float16 input in Nhwc16, float sums): {1,
// invocations}.
bool depthwise_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  if (node.op != lower::OpKind::Conv || !target.f16_storage ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || x.dims.size() != 4 || y.dims.size() != 4) return false;
  const lower::Dims result = result_dims(node, y.dims);
  const std::int64_t groups = groups_of(node);
  return groups > 1 && x.dims[1] == groups && result[1] == groups && x.type == lower::DataType::F16 &&
         x.layout == lower::Layout::Nhwc16;
}

void add_depthwise_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out) {
  if (!depthwise_eligible(graph, node, target)) return;
  detail::add_depthwise_run_candidates(graph, node, target, out);
  for (const std::uint32_t wg : {64U, 128U, 256U})
    if (wg <= target.max_workgroup_invocations)
      out.push_back({.variant = std::string(kDepthwise), .tuning = {1, wg}});
}

void add_tiled_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                          std::vector<KernelChoice>& out) {
  if (!tiled_eligible(graph, node, target)) return;
  const lower::Dims& y = graph.tensors[node.outputs[0]].dims;
  const std::uint64_t pixels = y.size() == 4 ? static_cast<std::uint64_t>(y[2] * y[3]) : 0;
  // {quads, invocations, quads per invocation}: TM = 4 × invocations × (quads per invocation) / quads.
  for (const auto& [quads, wg, per] :
       {std::array{4U, 64U, 1U}, std::array{8U, 64U, 1U}, std::array{8U, 64U, 2U}, std::array{8U, 128U, 1U},
        std::array{8U, 128U, 2U}, std::array{16U, 128U, 2U}, std::array{16U, 256U, 1U},
        std::array{16U, 64U, 4U}, std::array{16U, 128U, 4U}, std::array{8U, 32U, 2U}}) {
    if (wg > target.max_workgroup_invocations) continue;
    for (const std::uint32_t split : {1U, 2U, 4U, 8U}) {
      if (split > 1 && pixels > kSplitMaxPixels) break;
      out.push_back({.variant = std::string(kTiled), .tuning = {quads, wg, per, 0, split}});
    }
  }
  // Two packs of 4 pixels per invocation (net_conv.glsl, TPG), behind the others. Bytes read from shared
  // memory per product (x in float16, weights in float): 1.5 with one pack and one quad, 1.25 with one pack
  // and two quads, 1 with two packs and one quad (32 sums too), 0.75 with two and two (64 sums).
  for (const auto& [quads, wg, per] :
       {std::array{8U, 64U, 1U}, std::array{8U, 128U, 1U}, std::array{16U, 256U, 1U}, std::array{8U, 64U, 2U},
        std::array{8U, 128U, 2U}, std::array{16U, 128U, 2U}}) {
    if (wg > target.max_workgroup_invocations) continue;
    for (const std::uint32_t split : {1U, 2U, 4U, 8U}) {
      if (split > 1 && pixels > kSplitMaxPixels) break;
      out.push_back({.variant = std::string(kTiled), .tuning = {quads, wg, per, 0, split, 2}});
    }
  }
  // Without matrices, blocks of 12 quads (48 channels) where they cover the output channels without waste and
  // where those of 16 would waste some: 96 channels in two blocks of 48 instead of 128 computed (blocks 2 of
  // DistilDRBA, TemporalFix). navi21 machine code (ACO, Mesa 26.3.1), paired products: 0.76 product per
  // vector instruction of the loop with 12 quads, 72 VGPRs and 14 waves, against 0.82, 96 and 10 with 16
  // quads. With matrices, the cooperative tiles take these layers: the list does not change there
  // (candidate_set).
  const std::int64_t cout = y.size() == 4 ? result_dims(node, y)[1] : 0;
  if (target.matrix_units || cout % 48 != 0 || cout % 64 == 0) return;
  for (const auto& [quads, wg, per] : {std::array{12U, 64U, 3U}, std::array{12U, 96U, 4U}}) {
    if (wg > target.max_workgroup_invocations) continue;
    for (const std::uint32_t split : {1U, 2U, 4U, 8U}) {
      if (split > 1 && pixels > kSplitMaxPixels) break;
      out.push_back({.variant = std::string(kTiled), .tuning = {quads, wg, per, 0, split}});
    }
  }
}

// The variants behind the direct kernel, which stays their reference. First that of an input stored in planes
// (net/conv_planes.h), alone for such an input and taken before any other (tune/deduced.h, recipe_choice),
// like the one that enlarges an image in one dispatch (net/conv_window.h). Then those that only the
// autotuner picks: tiles in shared memory (KIRARI_CONV_TILED; tune/deduced.cpp takes them on small grids),
// products of eight rows (net/conv_m8.h), Winograd of the 3 × 3 from 16 to 64 channels (net/conv_cn_wino.h),
// Winograd with several tiles per invocation (net/conv_wino_tiles.h), float-sum twins
// (net/conv_float_twins.h), weights kept in the registers of a subgroup (net/conv_resident.h; on matrices,
// net/conv_resident_matrix.h, net/conv_held_sums.h) or of a group (net/conv_held_wino.h), Winograd F(4×4),
// one tile per lane (net/conv_lane_wino.h) or on matrices (net/conv_matrix_wino.h), and the kernels of SPAN's
// blocks with their weights in the registers of a unit (net/conv_relay.h), only taken by a duel
// (tune/autotune.h).
void add_trailing_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                             std::vector<KernelChoice>& out) {
  detail::add_planes_candidates(graph, node, target, out);
  detail::add_window_candidates(graph, node, target, out);
  add_tiled_candidates(graph, node, target, out);  // just behind the direct kernel and Winograd
  detail::add_wino_tiles_candidates(out);          // just behind the winograd ones, before any matrix variant
  detail::add_float_twins(target, out);            // behind them: the earlier candidates keep their order
  detail::add_matrix_m8_candidates(graph, node, target, out);
  detail::add_cn_wino_candidates(graph, node, target, out);
  detail::add_lane_wino_candidates(graph, node, target, out);
  detail::add_resident_candidates(graph, node, target, out);
  detail::add_held_wino_candidates(graph, node, target, out);
  detail::add_held_stride_candidates(graph, node, target, out);
  detail::add_matrix_wino_candidates(graph, node, target, out);
  detail::add_matrix_resident_candidates(graph, node, target, out);
  detail::add_held_sums_candidates(graph, node, target, out);
  detail::add_relay_candidates(graph, node, target, out);
}

// Shape and Gather: integers computed at run time, except the Gather of constant indices on floats
// (net_strided.comp, net/lower_strided.cpp).
std::expected<std::vector<KernelChoice>, Refusal> index_candidates(const lower::Graph& graph,
                                                                   const lower::Node& node) {
  if (node.op == lower::OpKind::Gather && lower::constant_operand(graph, node, 1) != nullptr &&
      graph.tensors[node.inputs[0]].type != lower::DataType::I64)
    return std::vector<KernelChoice>{{.variant = "default"}};
  return refuse_node(RefusalCode::OperatorUnknown, node, "no Vulkan kernel (integers computed at run time)");
}

}  // namespace

// --- Candidates of a layer ---

namespace {

// Conv: K split (fifth setting) for small outputs with many input channels, where the grid does not fill the
// device: each slice of at least 8 channels in its workgroup, then a pass that sums the slices. At the end of
// the list: only the autotuner picks it.
void add_split_candidates(const lower::Graph& graph, const lower::Node& node, const lower::Dims& result,
                          std::uint32_t groups, std::uint32_t quads, bool packed,
                          std::vector<KernelChoice>& out) {
  const std::uint64_t out_pixels =
      static_cast<std::uint64_t>(result[2]) * static_cast<std::uint64_t>(result[3]);
  const auto cin_g = static_cast<std::uint32_t>(
      graph.tensors[node.inputs[0]].dims.size() == 4 ? graph.tensors[node.inputs[0]].dims[1] / groups : 0);
  if (out_pixels > kSplitMaxPixels) return;
  for (const std::uint32_t split : {2U, 4U, 8U}) {
    if (split > kMaxSplit || cin_g / split < 8) continue;
    out.push_back({.variant = std::string(packed ? kPacked : kDirect), .tuning = {quads, 64, 1, 0, split}});
  }
}

// 3 × 3 Conv: Winograd, 2.25 times fewer products, for GPUs without matrix units (integrated Arc, RDNA2,
// UHD); also at the subgroup sizes that the device lets us choose (Intel: SIMD8, SIMD16 or SIMD32). Where the
// coopmat variant suits, it wins: no Winograd to measure.
void add_winograd_candidates(const Target& target, std::uint32_t cout_g, bool packed,
                             std::vector<KernelChoice>& out) {
  for (const std::uint32_t q : {1U, 2U}) {
    if (q == 2 && cout_g < 8) continue;
    for (const std::uint32_t wg : {64U, 128U}) {
      if (wg > target.max_workgroup_invocations) continue;
      out.push_back({.variant = std::string(kWinograd), .tuning = {q, wg}});
      if (packed) out.push_back({.variant = std::string(kWinogradPacked), .tuning = {q, wg}});
    }
  }
  for (std::uint32_t sg = target.subgroup_min; sg != 0 && sg <= target.subgroup_max; sg *= 2) {
    if (sg == target.subgroup_size || sg < 8) continue;
    for (const std::uint32_t wg : {64U, 128U}) {
      if (wg <= target.max_workgroup_invocations && wg % sg == 0)
        out.push_back(
            {.variant = std::string(packed ? kWinogradPacked : kWinograd), .tuning = {1, wg, 1, sg}});
    }
  }
}

// Conv: a subgroup size other than the driver's, when the device lets us choose (AMD RDNA: 32 or 64; Intel: 8
// to 32).
void add_subgroup_candidates(const Target& target, std::uint32_t width, std::uint32_t quads, bool packed,
                             std::vector<KernelChoice>& out) {
  for (std::uint32_t sg = target.subgroup_min; sg != 0 && sg <= target.subgroup_max; sg *= 2) {
    if (sg == target.subgroup_size || sg < 8) continue;
    for (const std::uint32_t pix : {1U, 2U}) {
      if (width < pix * 2) continue;
      for (const std::uint32_t wg : {64U, 128U}) {
        if (wg > target.max_workgroup_invocations || wg % sg != 0) continue;
        out.push_back({.variant = std::string(packed ? kPacked : kDirect), .tuning = {quads, wg, pix, sg}});
      }
    }
  }
}

// The direct kernel and its packed fp16 variant: quads, pixels per invocation, subgroup sizes.
void add_direct_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                           const lower::Dims& result, std::uint32_t cout_g, std::uint32_t quads, bool packed,
                           std::vector<KernelChoice>& out) {
  const bool conv = node.op == lower::OpKind::Conv;
  for (const std::uint32_t q : {quads, 1U, 2U, 4U}) {
    if (q > quads) continue;
    for (const std::uint32_t wg : {64U, 128U}) {
      if (wg > target.max_workgroup_invocations) continue;
      KernelChoice choice{.variant = std::string(kDirect), .tuning = {q, wg}};
      if (std::ranges::find(out, choice) == out.end()) out.push_back(choice);
      if (packed) {
        KernelChoice half{.variant = std::string(kPacked), .tuning = {q, wg}};
        if (std::ranges::find(out, half) == out.end()) out.push_back(half);
      }
    }
  }
  // 1 × 1 Conv: eight quads (32 output channels per invocation), the input read half as often; on a 3 × 3,
  // the registers suffer (tune/deduced.cpp).
  const lower::Tensor* w = constant_input(graph, node, lower::kConvW);
  const bool pointwise = w != nullptr && w->dims.size() == 4 && w->dims[2] * w->dims[3] == 1;
  if (conv && pointwise && cout_g >= 32) {
    for (const std::uint32_t wg : {64U, 128U}) {
      if (wg > target.max_workgroup_invocations) continue;
      out.push_back({.variant = std::string(kDirect), .tuning = {8, wg}});
      if (packed) out.push_back({.variant = std::string(kPacked), .tuning = {8, wg}});
    }
  }
  // Conv: several pixels per invocation (net_conv.glsl, PIX), at the default quads, in the usually fastest
  // variant (packed fp16 if the device has it).
  const auto width = static_cast<std::uint32_t>(result[3]);
  for (const std::uint32_t pix : {2U, 4U}) {
    if (!conv || width < pix * 2) continue;
    for (const std::uint32_t wg : {64U, 128U}) {
      if (wg > target.max_workgroup_invocations) continue;
      out.push_back({.variant = std::string(packed ? kPacked : kDirect), .tuning = {quads, wg, pix}});
    }
  }
  if (conv) add_subgroup_candidates(target, width, quads, packed, out);
}

// The candidates of a node that is no convolution.
std::expected<std::vector<KernelChoice>, Refusal> other_candidates(const lower::Graph& graph,
                                                                   const lower::Node& node,
                                                                   const Target& target) {
  switch (node.op) {
    case lower::OpKind::Shape:
    case lower::OpKind::Gather:
      return index_candidates(graph, node);
    case lower::OpKind::MatMul:
      return detail::mat_mul_candidates(graph, node, target);
    default:
      return std::vector<KernelChoice>{{.variant = "default"}};
  }
}

}  // namespace

std::expected<std::vector<KernelChoice>, Refusal> candidates(const lower::Graph& graph, std::size_t index,
                                                             const Target& target) {
  const lower::Node& node = graph.nodes[index];
  if (node.op != lower::OpKind::Conv && node.op != lower::OpKind::ConvTranspose)
    return other_candidates(graph, node, target);
  if (node.op == lower::OpKind::Conv && detail::window_i8_eligible(graph, node, target))
    return std::vector<KernelChoice>{{.variant = std::string(detail::kWindowI8)}};
  // Depthwise Conv: the per-channel variant alone. The direct kernel, one channel per workgroup, reads 2
  // bytes per pixel there and computes a quad for one channel: TemporalFix at 1080p, RTX 4070 Ti, 64 channels
  // at 6 × 120 × 68 at 257 µs, 48 at 6 × 240 × 135 at 578.
  if (depthwise_eligible(graph, node, target)) {
    std::vector<KernelChoice> out;
    add_depthwise_candidates(graph, node, target, out);
    if (!out.empty()) return out;
  }
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!y.known || y.dims.size() != 4)
    return refuse_node(RefusalCode::ShapeInvalid, node, "rank-4 output expected");
  const lower::Dims result = result_dims(node, y.dims);
  const std::uint32_t groups = std::max<std::uint32_t>(1, groups_of(node));
  const std::uint32_t cout_g = static_cast<std::uint32_t>(result[1]) / groups;
  const std::uint32_t quads = default_quads(cout_g);
  std::vector<KernelChoice> out;
  // The coopmat variants, first for an identified family, after the others otherwise
  // (Target::matrix_first): without the autotuner, a device of an unknown family keeps the direct kernel.
  std::vector<KernelChoice> matrix;
  const bool conv = node.op == lower::OpKind::Conv;
  if (conv && matrix_eligible(graph, node, target)) {
    const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
    const auto win = conv_window(graph, node);
    detail::add_matrix_candidates(
        target,
        {.result = result,
         .cinp = x.dims.size() == 4 ? static_cast<std::uint32_t>((x.dims[1] + 15) / 16 * 16) : 16U,
         .window = win ? std::optional<Window>(*win) : std::nullopt,
         .direct_epilogue = direct_epilogue_eligible(graph, node)},
        matrix);
    if (node.inputs.size() > lower::kConvRim) detail::keep_float_sums(matrix);
  }
  // Fewer than 4 output channels: a tile of 16 only keeps one in 16 at 4, and the direct kernel, which reads
  // the input once, goes first (TemporalFix, last Conv 32 → 1 at 540 × 960 × 6: 2.30 ms in coopmat_tb,
  // per-dispatch profile, RTX 4070 Ti).
  const bool matrix_first = target.matrix_first && cout_g >= kMatrixFirstMinChannels;
  if (matrix_first) std::swap(out, matrix);
  const bool packed = conv && target.f16_math && target.f16_storage &&
                      graph.tensors[node.inputs[0]].type == lower::DataType::F16 &&
                      y.type == lower::DataType::F16;
  add_direct_candidates(graph, node, target, result, cout_g, quads, packed, out);
  if (conv) add_split_candidates(graph, node, result, groups, quads, packed, out);
  if (!matrix_eligible(graph, node, target) && winograd_eligible(graph, node, target))
    add_winograd_candidates(target, cout_g, packed, out);
  if (!matrix_first) out.insert(out.end(), matrix.begin(), matrix.end());
  if (conv) add_trailing_candidates(graph, node, target, out);
  if (conv && detail::window_i8_f16_eligible(graph, node, target))
    out.push_back({.variant = std::string(detail::kWindowI8F16)});
  if (conv && !target.matrix_i8_columns && detail::dot4_i8_f16_eligible(graph, node, target))
    out.push_back({.variant = std::string(detail::kDot4I8F16)});
  return out;
}

// --- Common epilogue of the Convs ---

std::expected<Binding, Refusal> Lowerer::conv_residual(const lower::Node& n, const lower::Epilogue& e,
                                                       ConvConstants& constants,
                                                       std::vector<Bound>* tensors) {
  constants = {.act = static_cast<std::uint32_t>(e.act), .alpha = e.alpha, .lo = e.lo, .hi = e.hi};
  if (!e.residual && !e.gate) return Binding{};
  auto r = bind(n.inputs[lower::kConvResidual]);
  if (!r) return std::unexpected(r.error());
  constants.tr = r->type;
  constants.lr = r->desc.order;
  constants.crp = r->desc.cp;
  constants.residual = e.gate ? 2U : 1U;
  if (tensors != nullptr) tensors->push_back(*r);
  return r->binding;
}

std::expected<Binding, Refusal> Lowerer::prelu_slope(const lower::Node& n, const lower::Epilogue& e,
                                                     std::uint32_t channels) {
  if (e.act != lower::Activation::PRelu) return Binding{};
  const lower::Tensor* s = constant_input(graph_, n, lower::kConvSlope);
  if (s == nullptr) return refuse_node(RefusalCode::ShapeInvalid, n, "non-constant PRelu slope");
  return Binding{.kind = BindingKind::Blob, .index = add_blob(channel_floats(s, channels))};
}

// --- Direct convolution and Winograd ---

namespace {

// The setting of a direct, Winograd, tiled or per-channel Conv (KernelChoice::tuning).
struct ConvTuning {
  bool winograd = false;
  bool packed = false;
  bool tiled = false;
  bool depthwise = false;
  std::uint32_t quads = 0;
  std::uint32_t wg = 0;
  std::uint32_t pix = 1;      // pixels per invocation
  std::uint32_t sg = 0;       // required subgroup
  std::uint32_t split = 1;    // K slices
  std::uint32_t groups4 = 1;  // tiles: packs of 4 pixels per invocation
};

// nullopt: unknown variant or setting of another length.
std::optional<ConvTuning> read_conv_tuning(const KernelChoice& choice) {
  ConvTuning t{.winograd = choice.variant == kWinograd || choice.variant == kWinogradPacked,
               .packed = choice.variant == kPacked || choice.variant == kWinogradPacked,
               .tiled = choice.variant == kTiled,
               .depthwise = choice.variant == kDepthwise};
  const std::vector<std::uint32_t>& v = choice.tuning;
  if ((!t.packed && !t.winograd && !t.tiled && !t.depthwise && choice.variant != kDirect) || v.size() < 2 ||
      v.size() > (t.tiled ? 6U : 5U))
    return std::nullopt;
  t.quads = v[0];
  t.wg = v[1];
  if (v.size() >= 3) t.pix = v[2];
  if (v.size() >= 4) t.sg = v[3];
  if (v.size() >= 5) t.split = v[4];
  if (v.size() == 6) t.groups4 = v[5];
  return t;
}

// The bounds of the setting, whatever the node.
bool conv_tuning_in_bounds(const ConvTuning& t, const Target& target) {
  if (t.quads < 1 || t.quads > (t.tiled ? 16U : 8U) || t.wg < 1 || t.wg > target.max_workgroup_invocations ||
      t.pix < 1 || t.pix > 4 || t.split < 1 || t.split > kMaxSplit || (t.split > 1 && t.winograd))
    return false;
  return !t.tiled || (t.sg == 0 && t.quads % t.pix == 0 && t.wg % (t.quads / t.pix) == 0 && t.groups4 >= 1 &&
                      t.groups4 <= 2);
}

// What the node or the target refuse in the setting, empty if it holds.
std::string_view conv_feature_problem(const lower::Graph& graph, const lower::Node& n, const Target& target,
                                      const ConvTuning& t) {
  if (t.depthwise &&
      (t.quads != 1 || t.pix != 1 || t.sg != 0 || t.split != 1 || !depthwise_eligible(graph, n, target)))
    return "per channel: depthwise Conv on float16 in Nhwc16, tuning {1, invocations}";
  if (t.tiled && !tiled_eligible(graph, n, target)) return "tiles: Conv without groups on float16 in Nhwc16";
  if (t.sg != 0 && (t.sg < target.subgroup_min || t.sg > target.subgroup_max || t.wg % t.sg != 0))
    return "subgroup size outside the device";
  if (t.packed && !(target.f16_math && target.f16_storage)) return "compute fp16 missing";
  if (t.winograd && (t.pix != 1 || !winograd_eligible(graph, n, target)))
    return "Winograd: 3 × 3 Conv of stride 1 in float16 only";
  return {};
}

// The module of a setting, and the layout of its weights: in float, in float16 (packed fp16), in float16 by
// channel pairs (paired products).
enum class ConvWeights : std::uint8_t { F32, F16, F16Pairs };
struct ConvModule {
  std::string name;
  ConvWeights weights = ConvWeights::F32;
};

// A variant apart from the direct one, or `direct` (net_conv according to the tensors). Under
// Target::f16_dot2, the tiles and the direct kernel reading x in float16 take their variant with
// paired float16 products (KIRARI_CONV_DOT2), through Valve's extension or in ordinary GLSL
// (Target::f16_dot2_glsl).
ConvModule conv_module(const ConvTuning& t, const Target& target, std::string direct, bool half_pairs) {
  const std::string_view pairs = target.f16_dot2_glsl ? "dot2g" : "dot2";
  const ConvWeights packed = t.packed ? ConvWeights::F16 : ConvWeights::F32;
  if (t.winograd) return {t.packed ? "net_conv_wino_f16p" : "net_conv_wino_f16", packed};
  if (t.packed) return {"net_conv_f16p", ConvWeights::F16};
  if (t.tiled && target.f16_dot2) return {std::format("net_conv_tiled_{}_f16", pairs), ConvWeights::F16Pairs};
  if (t.tiled) return {"net_conv_tiled_f16"};
  if (t.depthwise) return {"net_conv_dw_f16"};
  if (target.f16_dot2 && half_pairs && direct == "net_conv_f16")
    return {std::format("net_conv_{}_f16", pairs), ConvWeights::F16Pairs};
  return {std::move(direct)};
}

// The weights of a Conv stored for its module.
std::vector<std::byte> conv_blob(const lower::Tensor& w, ConvWeights order, bool winograd,
                                 std::uint32_t groups, std::uint32_t lanes) {
  const BlobType type = order == ConvWeights::F32 ? BlobType::F32 : BlobType::F16;
  if (winograd) return winograd_weights(w, lanes, type);
  if (order == ConvWeights::F16Pairs) return conv_weights_pairs(w, groups, lanes);
  return conv_weights(w, groups, lanes, type);
}

}  // namespace

std::expected<void, Refusal> Lowerer::conv(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const std::optional<ConvTuning> tuning = read_conv_tuning(choice);
  if (!tuning)
    return refuse_node(RefusalCode::InputMismatch, n, std::format("unknown variant {}", choice.variant));
  if (!conv_tuning_in_bounds(*tuning, target_))
    return refuse_node(RefusalCode::InputMismatch, n, "tuning out of bounds");
  if (const std::string_view problem = conv_feature_problem(graph_, n, target_, *tuning); !problem.empty())
    return refuse_node(RefusalCode::FeatureUnavailable, n, problem);
  const auto [winograd, packed, tiled, depthwise, quads, wg, pix, sg, split, groups4] = *tuning;
  const auto* attrs = std::get_if<lower::ConvAttrs>(&n.attrs);
  const lower::Tensor* weights = constant_input(graph_, n, lower::kConvW);
  if (attrs == nullptr || weights == nullptr)
    return refuse_node(RefusalCode::ShapeInvalid, n, "non-constant weights");
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc = result_desc(y->desc, attrs->epilogue);  // computed shape, before the fused DepthToSpace
  auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const auto groups = static_cast<std::uint32_t>(attrs->group);
  const std::uint32_t cout_g = yc.c / groups;
  const std::uint32_t blocks = div_up(cout_g, 4 * quads);

  ConvConstants e;
  std::vector<Bound> tensors{*x, *y};
  const auto residual = conv_residual(n, attrs->epilogue, e, &tensors);
  if (!residual) return std::unexpected(residual.error());
  const auto slope = prelu_slope(n, attrs->epilogue, yc.c);
  if (!slope) return std::unexpected(slope.error());
  auto direct = shader("net_conv", tensors);
  if (!direct) return std::unexpected(direct.error());
  // Pairs read as x stores them: x in float16 (type 1).
  const ConvModule module = conv_module(*tuning, target_, std::move(*direct), x->type == 1);
  const std::string& name = module.name;
  const std::uint32_t z = depthwise ? x->desc.n : x->desc.n * groups * blocks * split;
  if (yc.h > kMaxGroups || z > kMaxGroups)
    return refuse_node(RefusalCode::ShapeInvalid, n, "too many groups");

  std::vector<std::uint32_t> constants = conv_constants(x->desc, x->type, yc, y->type, *win, groups, e);
  constants.push_back(quads);
  constants.push_back(wg);
  constants.push_back(pix);
  for (const std::uint32_t c : space_constants(attrs->epilogue)) constants.push_back(c);
  // Weights in float16: packed fp16 and paired products (rounded, exact for a float16 model).
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(conv_blob(*weights, module.weights, winograd, groups, 4 * quads))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), yc.c))};
  // Winograd: one tile of 2 × 2 pixels per invocation.
  const std::uint32_t across = winograd ? div_up(yc.w, 2) : div_up(yc.w, pix);
  if (winograd) {
    // The tiles of all rows in a row on x (net_conv_wino.glsl).
    emit(index, name, std::move(constants), {x->binding, w, b, *slope, *residual, y->binding}, {},
         {div_up(across * div_up(yc.h, 2), wg), 1, z});
    program_.dispatches.back().subgroup = sg;
    return {};
  }
  // K split: the partial sums of each slice in the work buffer, then their sum and the epilogue
  // (net_conv_reduce), one invocation per output value.
  const Binding scratch = split > 1 ? Binding{.kind = BindingKind::Scratch} : Binding{};
  constants.push_back(split);
  std::vector<std::uint32_t> reduce_constants = reduce_then_flush(constants, target_, packed);
  // Tiles with two pixel packs per invocation: TPG (37), behind FLUSH's place (36); with one pack, the
  // earlier constants.
  if (tiled && groups4 > 1) constants.insert(constants.end(), {0U, groups4});
  // Tiles: TM output pixels in a row per workgroup, all rows together. Per channel: the channel quads of each
  // pixel in a row, all pixels on x.
  const std::array<std::uint32_t, 3> grid =
      depthwise ? std::array<std::uint32_t, 3>{div_up(yc.h * yc.w * div_up(yc.c, 4), wg), 1, z}
      : tiled   ? std::array<std::uint32_t, 3>{div_up(yc.h * yc.w, wg / (quads / pix) * groups4 * 4), 1, z}
                : std::array<std::uint32_t, 3>{div_up(across, wg), yc.h, z};
  if (grid[0] > target_.max_workgroup_count_x)
    return refuse_node(RefusalCode::ShapeInvalid, n, "too many groups");
  emit(index, name, std::move(constants), {x->binding, w, b, *slope, *residual, y->binding, scratch}, {},
       grid);
  program_.dispatches.back().subgroup = sg;
  if (split == 1) return {};
  return reduce_split(index, tensors, std::move(reduce_constants),
                      {x->binding, b, *slope, *residual, y->binding},
                      static_cast<std::uint64_t>(x->desc.n) * yc.c * yc.h * yc.w, split);
}

std::expected<void, Refusal> Lowerer::reduce_split(std::size_t index, std::span<const Bound> tensors,
                                                   std::vector<std::uint32_t> constants,
                                                   const std::array<Binding, 5>& io, std::uint64_t outputs,
                                                   std::uint32_t split) {
  program_.scratch_bytes = std::max<std::uint64_t>(program_.scratch_bytes, outputs * split * 4);
  auto reduce = shader("net_conv_reduce", tensors);
  if (!reduce) return std::unexpected(reduce.error());
  emit_linear(index, *reduce, std::move(constants),
              {io[0], Binding{.kind = BindingKind::Scratch}, io[1], io[2], io[3], io[4]}, {}, outputs);
  return {};
}

// --- Convolution on cooperative matrices ---

namespace {

// The dispatch grid of a coopmat Conv: halo tiles within the device and the shared memory, or, without halo,
// the candidates' guard (net/conv_matrix.cpp) repeated here, so that a choice from a cache or an artifact is
// refused at build time, not by the recorder at the opening of a video. Empty: it fits.
std::string_view matrix_grid_problem(const MatrixTuning& t, const Desc4& yc, const Window& win,
                                     std::uint32_t hpix, const Target& target) {
  const std::uint32_t rows = t.subgroups * t.tm;
  if (t.halo == 1) {
    if (!detail::matrix_halo_stride(win) || div_up(yc.w, 16) > target.max_workgroup_count_x ||
        div_up(yc.h, rows) > kMaxGroups ||
        detail::matrix_halo_shared_bytes(t.subgroups, 16, hpix) > target.max_shared_memory)
      return "halo tiles out of bounds";
    return {};
  }
  if (div_up(yc.h * yc.w, rows * 16) > target.max_workgroup_count_x)
    return "coopmat: too many groups for the device";
  return {};
}

}  // namespace

std::expected<void, Refusal> Lowerer::conv_matrix(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const bool acc16 = choice.variant == kMatrixAcc16;
  if ((!acc16 && choice.variant != kMatrix) || choice.tuning.size() < 2 || choice.tuning.size() > 8U)
    return refuse_node(RefusalCode::InputMismatch, n, "incomplete coopmat tuning");
  if (acc16 && !target_.matrix_f16_acc) {
    return refuse_node(RefusalCode::FeatureUnavailable, n, "tiles with float16 sums missing from the driver");
  }
  if (!matrix_eligible(graph_, n, target_)) {
    return refuse_node(RefusalCode::FeatureUnavailable, n, "cooperative matrices unavailable for this node");
  }
  const MatrixTuning t = detail::matrix_tuning(choice);
  const auto [tm, subgroups, shared_b, direct, halo, ntg, split, tiled_b] = t;
  if (const std::string_view problem =
          matrix_tuning_problem(t, acc16 || !direct_epilogue_eligible(graph_, n));
      !problem.empty())
    return refuse_node(RefusalCode::InputMismatch, n, problem);
  const std::uint32_t sgs = matrix_subgroup(target_);
  const std::uint32_t wg = subgroups * sgs;
  const auto* attrs = std::get_if<lower::ConvAttrs>(&n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc = result_desc(y->desc, attrs->epilogue);  // computed shape, before the fused DepthToSpace
  const std::uint32_t tiles = matrix_tiles(yc.c);
  const std::uint32_t np_shared = shared_b == 1 ? tiles * 16 : 0;
  const std::uint32_t ntw = ntg == 0 ? tiles : ntg;
  if (ntg > tiles || (ntg != 0 && tiles % ntg != 0) || x->desc.n * (tiles / ntw) * split > kMaxGroups)
    return refuse_node(RefusalCode::InputMismatch, n, "channel split out of bounds");
  if (tm * ntw > 16 || wg > target_.max_workgroup_invocations ||
      detail::matrix_shared_bytes(subgroups, tm, 16, np_shared) > target_.max_shared_memory) {
    return refuse_node(RefusalCode::InputMismatch, n, "coopmat tuning out of bounds");
  }
  auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const std::uint32_t rows = subgroups * tm;
  const std::uint32_t hpix = detail::matrix_window_pixels(rows, *win);
  if (const std::string_view problem = matrix_grid_problem(t, yc, *win, hpix, target_); !problem.empty())
    return refuse_node(RefusalCode::InputMismatch, n, problem);
  const std::uint32_t kc =
      halo == 1 ? matrix_halo_step_channels(ckp(x->desc), subgroups, hpix, target_.max_shared_memory)
                : matrix_step_channels(ckp(x->desc), subgroups, tm, np_shared, target_.max_shared_memory);
  if (!detail::matrix_split_fits(t, win->kh * win->kw * ckp(x->desc) / kc))
    return refuse_node(RefusalCode::InputMismatch, n, "K split out of bounds");

  ConvConstants e;
  std::vector<Bound> tensors{*x, *y};
  const auto residual = conv_residual(n, attrs->epilogue, e, &tensors);
  if (!residual) return std::unexpected(residual.error());
  const auto slope = prelu_slope(n, attrs->epilogue, yc.c);
  if (!slope) return std::unexpected(slope.error());
  const std::uint32_t pixels = yc.h * yc.w;
  const std::uint32_t bm = subgroups * tm * 16;
  std::vector<std::uint32_t> constants = conv_constants(x->desc, x->type, yc, y->type, *win, 1, e);
  constants.insert(constants.end(), {tm, wg, sgs, kc});
  for (const std::uint32_t c : space_constants(attrs->epilogue)) constants.push_back(c);
  constants.push_back(shared_b);
  add_matrix_tail(constants, {direct, halo, ntg, split}, target_);
  const lower::Tensor* weights = constant_input(graph_, n, lower::kConvW);
  const Binding w{
      .kind = BindingKind::Blob,
      .index = add_blob(matrix_b_blob(*weights, ckp(x->desc), tiles * 16, tiled_b == 1, target_))};
  auto bias = channel_floats(constant_input(graph_, n, lower::kConvB), yc.c);
  if (direct == 1) bias = replicated_bias(bias, tiles * 16);
  const Binding b{.kind = BindingKind::Blob, .index = add_blob(std::move(bias))};
  if (x->desc.n > kMaxGroups) return refuse_node(RefusalCode::ShapeInvalid, n, "too many frames");
  // The seventh binding of net_conv_coopmat.glsl: the partial sums of the K split.
  const Binding scratch = split > 1 ? Binding{.kind = BindingKind::Scratch} : Binding{};
  emit(index, std::string(detail::matrix_shader(acc16, tiled_b)), constants,
       {x->binding, w, b, *slope, *residual, y->binding, scratch}, {},
       halo == 1
           ? std::array<std::uint32_t, 3>{div_up(yc.w, 16), div_up(yc.h, rows), x->desc.n * (tiles / ntw)}
           : std::array<std::uint32_t, 3>{div_up(pixels, bm), 1, x->desc.n * (tiles / ntw) * split});
  if (sgs != target_.subgroup_size) program_.dispatches.back().subgroup = sgs;
  if (split == 1) return {};
  return reduce_split(index, tensors, detail::matrix_reduce_constants(constants, attrs->epilogue, split),
                      {x->binding, b, *slope, *residual, y->binding},
                      static_cast<std::uint64_t>(x->desc.n) * yc.c * pixels, split);
}

// --- Transposed convolution ---

std::expected<void, Refusal> Lowerer::conv_transpose(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  if (choice.variant != kDirect || choice.tuning.size() != 2) {
    return refuse_node(RefusalCode::InputMismatch, n, std::format("unknown variant {}", choice.variant));
  }
  const std::uint32_t quads = choice.tuning[0];
  const std::uint32_t wg = choice.tuning[1];
  if (quads < 1 || quads > 8 || wg < 1 || wg > target_.max_workgroup_invocations) {
    return refuse_node(RefusalCode::InputMismatch, n, "tuning out of bounds");
  }
  const lower::Tensor* weights = constant_input(graph_, n, 1);
  if (weights == nullptr) return refuse_node(RefusalCode::ShapeInvalid, n, "non-constant weights");
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto win = conv_transpose_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const std::uint32_t groups = groups_of(n);
  const std::uint32_t blocks = div_up(y->desc.c / groups, 4 * quads);
  const std::array tensors{*x, *y};
  auto name = shader("net_conv_transpose", tensors);
  if (!name) return std::unexpected(name.error());
  const std::uint32_t z = x->desc.n * groups * blocks;
  if (y->desc.h > kMaxGroups || z > kMaxGroups || div_up(y->desc.w, wg) > target_.max_workgroup_count_x)
    return refuse_node(RefusalCode::ShapeInvalid, n, "too many groups");
  std::vector<std::uint32_t> constants = conv_constants(x->desc, x->type, y->desc, y->type, *win, groups, {});
  constants.push_back(quads);
  constants.push_back(wg);
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(conv_transpose_weights(*weights, groups, 4 * quads))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, 2), y->desc.c))};
  emit(index, *name, std::move(constants), {x->binding, w, b, Binding{}, Binding{}, y->binding}, {},
       {div_up(y->desc.w, wg), y->desc.h, z});
  return {};
}

}  // namespace kirari::gpu::vk::net
