#include "gpu/vulkan/backend/nets/rife/fused_engine.h"

#include <algorithm>
#include <array>
#include <format>
#include <tuple>
#include <utility>

#include "core/charconv.h"
#include "core/text.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/half.h"
#include "lower/graph.h"

namespace kirari::gpu::vk {
namespace {

using kernels::kFusedEncodePlanes;
using kernels::kFusedFlowChannels;
using kernels::kFusedInputPlanes;

constexpr VkDeviceSize kHalf = 2;

// An index or a size computed in std::size_t from the factors on, never an int product widened afterwards.
constexpr std::size_t as_size(int v) {
  return static_cast<std::size_t>(v);
}

// The push constants of the three kernels, in the order of their GLSL blocks.
struct EntryPush {
  std::uint32_t height, width, reduce, out_height, out_width;
};
struct GluePush {
  std::uint32_t height, width, reduce, out_height, out_width, flows;
  std::uint32_t pad[2];  // uvec4 aligned on 16 bytes (std430 of the push_constants)
  std::array<std::uint32_t, 4> yh, yw, scale;
};
struct FinishPush {
  std::uint32_t height, width, y_height, y_width;
};
struct FinishConvPush {
  std::uint32_t height, width, f_height, f_width;
};
struct ProjectPush {
  std::uint32_t f_height, f_width;
};

using core::parse_int;
using core::split;

std::uint32_t u32(int v) {
  return static_cast<std::uint32_t>(v);
}

// The push constant of the glue of block k: X_k, and for each source s < 4 the shape of Y_s and the factor of
// its output Resize (an absent source takes those of the last, bound in its place, never read).
GluePush glue_push(const kernels::RifeFusedPlan& plan, int height, int width, int k) {
  const kernels::FusedDims x = kernels::rife_fused_x(plan, k, height, width);
  GluePush push{};
  push.height = u32(height);
  push.width = u32(width);
  push.reduce = u32(plan.reduce[static_cast<std::size_t>(k)]);
  push.out_height = u32(x.height);
  push.out_width = u32(x.width);
  push.flows = u32(k);
  for (int s = 0; s < 4; ++s) {
    const int source = std::min(s, k - 1);
    const kernels::FusedDims dims = kernels::rife_fused_y(plan, source, height, width);
    const auto i = static_cast<std::size_t>(s);
    push.yh[i] = u32(dims.height);
    push.yw[i] = u32(dims.width);
    push.scale[i] = u32(plan.reduce[static_cast<std::size_t>(source)]);
  }
  return push;
}

// A piece: one FP16 input and one FP16 output with the shape of the split.
Done expect_piece(VulkanEngine& piece, std::string_view what, const lower::Dims& in, const lower::Dims& out) {
  const lower::Graph& g = piece.net().graph();
  if (g.inputs.size() != 1 || g.outputs.size() != 1)
    return refuse(RefusalCode::InputMismatch,
                  std::format("fused RIFE: {} without one input and one output", what));
  const lower::Tensor& x = g.tensors[g.inputs[0]];
  const lower::Tensor& y = g.tensors[g.outputs[0]];
  if (x.type != lower::DataType::F16 || y.type != lower::DataType::F16 || x.dims != in || y.dims != out) {
    return refuse(RefusalCode::InputMismatch,
                  std::format("fused RIFE: {} {} → {}, {} → {} expected", what, lower::format_dims(x.dims),
                              lower::format_dims(y.dims), lower::format_dims(in), lower::format_dims(out)));
  }
  return {};
}

}  // namespace

// --- Artifact key ---

std::string rife_fused_artifact_key(const RifeFusedKey& key) {
  std::string reduce;
  for (int k = 0; k < key.plan.blocks; ++k)
    reduce += std::format("{}{}", k == 0 ? "" : ",", key.plan.reduce[static_cast<std::size_t>(k)]);
  std::string artifacts;
  for (std::size_t i = 0; i < key.artifacts.size(); ++i) artifacts += (i == 0 ? "" : "|") + key.artifacts[i];
  const std::string_view output =
      key.motion ? "motion" : (key.warp == kernels::RifeWarp::CatmullRom ? "image-cubic" : "image");
  const std::string_view finish =
      key.matrix_blocks ? "fin-matrices" : (key.fused_tail ? "fin-fondue" : "fin");
  return std::format("rife-fused-vk:{}x{}:{}:{}:{}:{}", key.height, key.width, output, reduce, finish,
                     artifacts);
}

std::optional<RifeFusedKey> rife_fused_artifact_key_parse(std::string_view text) {
  constexpr std::string_view kPrefix = "rife-fused-vk:";
  if (!text.starts_with(kPrefix)) return std::nullopt;
  text.remove_prefix(kPrefix.size());
  // The artifact paths come last: they can carry ":" (Windows).
  std::vector<std::string_view> head;
  for (int field = 0; field < 4; ++field) {
    const std::size_t colon = text.find(':');
    if (colon == std::string_view::npos) return std::nullopt;
    head.push_back(text.substr(0, colon));
    text.remove_prefix(colon + 1);
  }
  RifeFusedKey key;
  const auto x = head[0].find('x');
  if (x == std::string_view::npos) return std::nullopt;
  const auto h = parse_int(head[0].substr(0, x));
  const auto w = parse_int(head[0].substr(x + 1));
  if (!h || !w) return std::nullopt;
  key.height = *h;
  key.width = *w;
  if (head[1] != "image" && head[1] != "motion" && head[1] != "image-cubic") return std::nullopt;
  key.motion = head[1] == "motion";
  key.warp = head[1] == "image-cubic" ? kernels::RifeWarp::CatmullRom : kernels::RifeWarp::Bilinear;
  const auto reduce = split(head[2], ',');
  if (reduce.size() > key.plan.reduce.size()) return std::nullopt;
  key.plan.blocks = static_cast<int>(reduce.size());
  for (std::size_t k = 0; k < reduce.size(); ++k) {
    const auto d = parse_int(reduce[k]);
    if (!d) return std::nullopt;
    key.plan.reduce[k] = *d;
  }
  if (head[3] != "fin" && head[3] != "fin-fondue" && head[3] != "fin-matrices") return std::nullopt;
  key.matrix_blocks = head[3] == "fin-matrices";
  key.fused_tail = key.matrix_blocks || head[3] == "fin-fondue";
  if (!kernels::rife_fused_size_valid(key.plan, key.height, key.width)) return std::nullopt;
  for (const std::string_view path : split(text, '|')) key.artifacts.emplace_back(path);
  if (key.artifacts.size() != static_cast<std::size_t>(key.plan.blocks) + 1) return std::nullopt;
  return key;
}

// --- Creation ---

std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> RifeFusedEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const RifeFusedKey& key,
    std::vector<std::unique_ptr<VulkanEngine>> pieces, std::span<const net::ConvHead> heads,
    const std::optional<net::ConvTail>& tail, std::uint32_t matrix_subgroup,
    std::span<const net::ConvTail> block_tails) {
  if (!kernels::rife_fused_size_valid(key.plan, key.height, key.width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: {}×{} outside the split", key.width, key.height));
  if (pieces.size() != static_cast<std::size_t>(key.plan.blocks) + 1)
    return refuse(RefusalCode::InputMismatch, "fused RIFE: wrong number of pieces");
  if (!block_tails.empty() &&
      (block_tails.size() != static_cast<std::size_t>(key.plan.blocks) - 1 || matrix_subgroup == 0))
    return refuse(RefusalCode::InputMismatch, "fused RIFE: block tails without the end by matrices");
  const int h = key.height;
  const int w = key.width;
  // One image at a time (fusion3): an encoder of the old split, in a batch of 2, is refused.
  if (auto ok = expect_piece(*pieces[0], "encoder", {1, 3, h, w}, {1, kFusedEncodePlanes / 2, h, w}); !ok)
    return std::unexpected(ok.error());
  std::unique_ptr<RifeFusedEngine> engine(new RifeFusedEngine(context, memory, pipelines));
  engine->matrix_subgroup_ = matrix_subgroup;  // before the heads and the tail, which depend on it
  if (auto ok = engine->expect_blocks(key, pieces, heads, tail, block_tails); !ok)
    return std::unexpected(ok.error());
  engine->pieces_ = std::move(pieces);
  engine->plan_ = key.plan;
  engine->height_ = h;
  engine->width_ = w;
  engine->motion_ = key.motion;
  engine->warp_ = key.warp;
  engine->layout_ = kernels::rife_fused_layout(key.plan, h, w, true, kRifeYHalves);
  if (auto ok = engine->read_layouts(tail.has_value(), !block_tails.empty()); !ok)
    return std::unexpected(ok.error());
  engine->outputs_ =
      key.motion ? std::vector<std::string>{"flow", "mask"} : std::vector<std::string>{"output"};
  if (tail) {
    if (auto ok = engine->take_tail(*tail); !ok) return std::unexpected(ok.error());
  }
  if (auto ok = engine->take_block_tails(block_tails); !ok) return std::unexpected(ok.error());
  if (auto ok = engine->allocate_packed(); !ok) return std::unexpected(ok.error());
  auto scratch = Buffer::create(context, memory, engine->layout_.bytes, MemoryUse::Device);
  if (!scratch) return std::unexpected(std::move(scratch.error()));
  engine->scratch_.emplace(std::move(*scratch));
  // The first frame would ask the driver for the pipelines of its glues one after the other.
  pipelines.rehearse([&] {
    const std::array<BufferView, 2> outputs{};
    std::ignore = engine->record_projections();
    std::ignore = engine->make_glue({}, outputs);
  });
  if (auto ok = engine->record_projections(); !ok) return std::unexpected(ok.error());
  return engine;
}

RifeFusedEngine::~RifeFusedEngine() = default;

// The pieces of the blocks against the split; the heads taken along the way (take_head).
Done RifeFusedEngine::expect_blocks(const RifeFusedKey& key,
                                    std::span<const std::unique_ptr<VulkanEngine>> pieces,
                                    std::span<const net::ConvHead> heads,
                                    const std::optional<net::ConvTail>& tail,
                                    std::span<const net::ConvTail> block_tails) {
  std::size_t head = 0;
  for (int k = 0; k < key.plan.blocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    const kernels::FusedDims x = kernels::rife_fused_x(key.plan, k, key.height, key.width);
    const kernels::FusedDims y = kernels::rife_fused_y(key.plan, k, key.height, key.width);
    lower::Dims in{1, x.channels, x.height, x.width};
    if (rife_glue_conv_block(key.plan, k, key.matrix_blocks)) {
      if (head >= heads.size()) return refuse(RefusalCode::InputMismatch, "fused RIFE: head missing");
      if (auto ok = take_head(k, heads[head++]); !ok) return std::unexpected(ok.error());
      in = {1, head_channels_[i], x.height / 2, x.width / 2};
    }
    // The last block stops at F, the input of its final ConvTranspose (at half of Y), when the end computes
    // it; otherwise at Y, reduced to the channels that the end reads. The others stop at Y stored by phase,
    // or at F when their tail is computed separately (block_tails).
    lower::Dims out{1, 4 * kRifeYHalves, y.height / 2, y.width / 2};
    if (k == key.plan.blocks - 1)
      out = tail ? lower::Dims{1, tail->in_channels, y.height / 2, y.width / 2}
                 : lower::Dims{1, kRifeLastYChannels, y.height, y.width};
    else if (!block_tails.empty())
      out[1] = block_tails[i].in_channels;
    if (auto ok = expect_piece(*pieces[i + 1], std::format("block {}", k), in, out); !ok)
      return std::unexpected(ok.error());
  }
  if (head != heads.size()) return refuse(RefusalCode::InputMismatch, "fused RIFE: too many heads");
  return {};
}

Done RifeFusedEngine::read_layouts(bool tail, bool block_tails) {
  for (int k = 0; k < plan_.blocks; ++k) {
    const lower::Graph& g = pieces_[static_cast<std::size_t>(k) + 1]->net().graph();
    x_hwc_[static_cast<std::size_t>(k)] = g.tensors[g.inputs[0]].layout == lower::Layout::Nhwc16;
    const bool hwc_out = g.tensors[g.outputs[0]].layout == lower::Layout::Nhwc16;
    if (k == plan_.blocks - 1) feature_hwc_ = tail && hwc_out;
    // The tail of a block through matrices reads F in Nhwc16 (net/build.h, nhwc_output).
    if (k < plan_.blocks - 1 && block_tails && !hwc_out)
      return refuse(RefusalCode::InputMismatch, std::format("fused RIFE: F of block {} outside Nhwc16", k));
  }
  // Only the matrix end reads F in Nhwc16 (net/build.h, nhwc_output).
  if (feature_hwc_ && matrix_subgroup_ == 0)
    return refuse(RefusalCode::InputMismatch, "fused RIFE: F in Nhwc16 without the end by matrices");
  return {};
}

Done RifeFusedEngine::allocate_packed() {
  const int h = height_;
  const int w = width_;
  const int last = plan_.blocks - 1;
  if (rife_glue_conv_block(plan_, last) &&
      flow_offset() + std::size_t{kFusedFlowChannels} * static_cast<std::size_t>(h * w) * kHalf >
          layout_.y[static_cast<std::size_t>(last)])
    return refuse(RefusalCode::ShapeInvalid, "fused RIFE: flow of the last block outside its area");
  const std::size_t packed = std::size_t{2} * static_cast<std::size_t>(h * w) * 16U;
  auto packed_buffer = Buffer::create(context_, memory_, packed, MemoryUse::Device);
  if (!packed_buffer) return std::unexpected(std::move(packed_buffer.error()));
  packed_.emplace(std::move(*packed_buffer));
  return {};
}

// The float16 weights, then the biases at bias_offset (aligned), in a device buffer.
std::expected<Buffer, Refusal> upload_matrix(VkContext& context, MemoryAllocator& memory,
                                             const RifeMatrixWeights& matrix, VkDeviceSize& bias_offset) {
  const std::span<const std::byte> weights = std::as_bytes(std::span(matrix.weights));
  const std::span<const std::byte> bias = std::as_bytes(std::span(matrix.bias));
  bias_offset = kernels::fused_align(weights.size());
  auto buffer = Buffer::create(context, memory, bias_offset + bias.size(), MemoryUse::Device);
  if (!buffer) return std::unexpected(std::move(buffer.error()));
  if (auto ok = upload(context, memory, *buffer, 0, weights); !ok) return std::unexpected(ok.error());
  if (auto ok = upload(context, memory, *buffer, bias_offset, bias); !ok) return std::unexpected(ok.error());
  return std::move(*buffer);
}

Done RifeFusedEngine::take_head(int k, const net::ConvHead& head) {
  const auto i = static_cast<std::size_t>(k);
  head_channels_[i] = head.out_channels;
  if (matrix_subgroup_ != 0) {
    auto matrix = rife_glue_conv_matrix(head);
    if (!matrix) return std::unexpected(matrix.error());
    auto buffer = upload_matrix(context_, memory_, *matrix, head_bias_offset_[i]);
    if (!buffer) return std::unexpected(std::move(buffer.error()));
    head_params_[i].emplace(std::move(*buffer));
    return {};
  }
  auto params = rife_glue_conv_params(head);
  if (!params) return std::unexpected(params.error());
  const std::span<const std::byte> bytes = std::as_bytes(std::span(*params));
  auto buffer = Buffer::create(context_, memory_, bytes.size(), MemoryUse::Device);
  if (!buffer) return std::unexpected(std::move(buffer.error()));
  if (auto ok = upload(context_, memory_, *buffer, 0, bytes); !ok) return ok;
  head_params_[i].emplace(std::move(*buffer));
  return {};
}

Done RifeFusedEngine::take_tail(const net::ConvTail& tail) {
  tail_channels_ = tail.in_channels;
  if (matrix_subgroup_ != 0) {
    auto matrix = rife_fused_tail_matrix(tail);
    if (!matrix) return std::unexpected(matrix.error());
    auto buffer = upload_matrix(context_, memory_, *matrix, tail_bias_offset_);
    if (!buffer) return std::unexpected(std::move(buffer.error()));
    tail_params_.emplace(std::move(*buffer));
    return {};
  }
  auto params = rife_fused_tail_params(tail);
  if (!params) return std::unexpected(params.error());
  const std::span<const std::byte> bytes = std::as_bytes(std::span(*params));
  auto buffer = Buffer::create(context_, memory_, bytes.size(), MemoryUse::Device);
  if (!buffer) return std::unexpected(std::move(buffer.error()));
  if (auto ok = upload(context_, memory_, *buffer, 0, bytes); !ok) return ok;
  tail_params_.emplace(std::move(*buffer));
  return {};
}

Done RifeFusedEngine::take_block_tails(std::span<const net::ConvTail> tails) {
  VkDeviceSize feature = 0;
  for (std::size_t k = 0; k < tails.size(); ++k) {
    auto matrix = rife_fused_phase_tail_matrix(tails[k]);
    if (!matrix) return std::unexpected(matrix.error());
    auto buffer = upload_matrix(context_, memory_, *matrix, block_tail_bias_[k]);
    if (!buffer) return std::unexpected(std::move(buffer.error()));
    block_tail_params_[k].emplace(std::move(*buffer));
    block_tail_channels_[k] = tails[k].in_channels;
    feature = std::max(feature, feature_view(static_cast<int>(k)).size);
  }
  if (tails.empty()) return {};
  auto buffer = Buffer::create(context_, memory_, feature, MemoryUse::Device);
  if (!buffer) return std::unexpected(std::move(buffer.error()));
  feature_.emplace(std::move(*buffer));
  return {};
}

// F of block k (block_tails): channels at Nhwc16 stride, at half of Y.
BufferView RifeFusedEngine::feature_view(int k) const {
  const kernels::FusedDims y = kernels::rife_fused_y(plan_, k, height_, width_);
  const int channels = kernels::rife_fused_nhwc16_pitch(block_tail_channels_[static_cast<std::size_t>(k)]);
  return {.buffer = feature_ ? feature_->handle() : VkBuffer{},
          .offset = 0,
          .size = static_cast<VkDeviceSize>(std::int64_t{channels} * (y.height / 2) * (y.width / 2)) * kHalf};
}

Done RifeFusedEngine::record_projections() {
  for (int k = 0; k + 1 < plan_.blocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    const std::optional<Buffer>& params = block_tail_params_[i];
    if (!params) continue;
    auto weights = params->view(0, block_tail_bias_[i]);
    if (!weights) return std::unexpected(weights.error());
    auto bias = params->view(block_tail_bias_[i], params->size() - block_tail_bias_[i]);
    if (!bias) return std::unexpected(bias.error());
    auto recorder = Recorder::begin(context_, memory_);
    if (!recorder) return std::unexpected(std::move(recorder.error()));
    const kernels::FusedDims y = kernels::rife_fused_y(plan_, k, height_, width_);
    const std::uint32_t shared = context_.caps().max_shared_memory;
    const std::optional<std::uint32_t> pad = rife_fused_project_pad(block_tail_channels_[i], shared);
    if (!pad)
      return refuse(RefusalCode::FormatUnsupported,
                    std::format("fused RIFE: block {} projection takes {} bytes of shared memory, the device "
                                "has {}",
                                k, rife_fused_project_shared_bytes(block_tail_channels_[i], 0), shared));
    if (auto ok = record_rife_fused_project_matrix(pipelines_, *recorder, y.height / 2, y.width / 2,
                                                   block_tail_channels_[i], feature_view(k), y_view(k),
                                                   *weights, *bias, matrix_subgroup_, *pad);
        !ok)
      return ok;
    auto done = recorder->finish();
    if (!done) return std::unexpected(std::move(done.error()));
    projections_[i] = std::move(*done);
  }
  return {};
}

std::int64_t RifeFusedEngine::x_elements(int k) const {
  kernels::FusedDims x = kernels::rife_fused_x(plan_, k, height_, width_);
  if (head_params_[static_cast<std::size_t>(k)])  // the head's output, Nhwc16 with 16 or 32 channels
    return std::int64_t{head_channels_[static_cast<std::size_t>(k)]} * (x.height / 2) * (x.width / 2);
  if (x_hwc_[static_cast<std::size_t>(k)]) x.channels = kernels::rife_fused_nhwc16_pitch(x.channels);
  return x.elements();
}

std::size_t RifeFusedEngine::flow_offset() const {
  const int last = plan_.blocks - 1;
  return kernels::fused_align(layout_.x[static_cast<std::size_t>(last)] +
                              static_cast<std::size_t>(x_elements(last)) * kHalf);
}

BufferView RifeFusedEngine::sources_view() const {
  if (!packed_) return {};  // set by create(), always there
  return {.buffer = packed_->handle(),
          .offset = 0,
          .size = VkDeviceSize{2} * static_cast<VkDeviceSize>(height_ * width_) * 16U};
}

BufferView RifeFusedEngine::y_view(int k) const {
  const kernels::FusedDims y = kernels::rife_fused_y(plan_, k, height_, width_);
  return scratch(layout_.y[static_cast<std::size_t>(k)], std::int64_t{y.height} * y.width * kRifeYHalves);
}

BufferView RifeFusedEngine::scratch(std::size_t offset, std::int64_t elements) const {
  if (!scratch_) return {};  // set by create(), always there
  return {
      .buffer = scratch_->handle(), .offset = offset, .size = static_cast<VkDeviceSize>(elements) * kHalf};
}

// --- Recording of the three kernels ---

Done record_rife_fused_entry(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                             int height, int width, const BufferView& input, const BufferView& encode,
                             const BufferView& x0, bool hwc) {
  const kernels::FusedDims x = kernels::rife_fused_x(plan, 0, height, width);
  const EntryPush push{u32(height), u32(width), u32(plan.reduce[0]), u32(x.height), u32(x.width)};
  const std::array buffers{input, encode, x0};
  const std::array constants{hwc ? 1U : 0U};
  return detail::run(pipelines, recorder, "rife_fused_entry", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(x.width)), detail::groups_for(u32(x.height)), 1});
}

Done record_rife_fused_glue(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                            int height, int width, int k, const BufferView& input, const BufferView& sources,
                            const BufferView& xk, std::span<const BufferView> y, bool hwc) {
  if (k < 1 || k >= plan.blocks || y.size() < static_cast<std::size_t>(k))
    return refuse(RefusalCode::InputMismatch,
                  std::format("fused RIFE: glue of block {} without its outputs", k));
  const kernels::FusedDims x = kernels::rife_fused_x(plan, k, height, width);
  const GluePush push = glue_push(plan, height, width, k);
  std::array<BufferView, 7> buffers{input, sources, xk};
  for (int s = 0; s < 4; ++s)
    buffers[3 + static_cast<std::size_t>(s)] = y[static_cast<std::size_t>(std::min(s, k - 1))];
  const std::array constants{hwc ? 1U : 0U, push.flows,    push.reduce,  push.scale[0],
                             push.scale[1], push.scale[2], push.scale[3]};
  // Outputs per group of 256 threads (rife_fused_glue.comp): 16 × 4 reduced, four threads per output; 32 × 8.
  const bool reduced = push.reduce > 1;
  return detail::run(pipelines, recorder, "rife_fused_glue", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(x.width), reduced ? 16 : 32),
                      detail::groups_for(u32(x.height), reduced ? 4 : 8), 1});
}

Done record_rife_fused_pack_sources(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                    const BufferView& input, const BufferView& encode,
                                    const BufferView& sources) {
  const std::array push{u32(height), u32(width)};
  const std::array buffers{input, encode, sources};
  return detail::run(pipelines, recorder, "rife_fused_pack", Precision::F16, {}, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(width)), detail::groups_for(u32(height)), 1});
}

std::expected<std::vector<float>, Refusal> rife_glue_conv_params(const net::ConvHead& head) {
  constexpr std::size_t kTaps = 9;
  const auto ci = static_cast<std::size_t>(head.in_channels);
  const auto co = static_cast<std::size_t>(head.out_channels);
  if (head.in_channels != kernels::rife_fused_block_channels(1) || (co != 16 && co != 32) ||
      head.weights.size() != co * ci * kTaps || head.bias.size() != co)
    return refuse(RefusalCode::ShapeInvalid, std::format("fused RIFE: head {} → {} outside the fused glue",
                                                         head.in_channels, head.out_channels));
  // [tap][input channel][output], then the bias, then the slope (one vec4).
  std::vector<float> out;
  out.reserve(kTaps * ci * co + co + 4);
  for (std::size_t t = 0; t < kTaps; ++t)
    for (std::size_t c = 0; c < ci; ++c)
      for (std::size_t o = 0; o < co; ++o) out.push_back(head.weights[(o * ci + c) * kTaps + t]);
  out.insert(out.end(), head.bias.begin(), head.bias.end());
  out.insert(out.end(), {head.alpha, 0.0F, 0.0F, 0.0F});
  return out;
}

std::expected<std::vector<float>, Refusal> rife_fused_tail_params(const net::ConvTail& tail) {
  constexpr std::size_t kTaps = 16;
  const int ci = tail.in_channels;
  const int co = tail.out_channels;
  if (co != kRifeLastYChannels || ci <= 0 || ci % 2 != 0 ||
      tail.weights.size() != as_size(ci) * as_size(co) * kTaps || tail.bias.size() != as_size(co))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: tail {} → {} outside the fused end", ci, co));
  // Class (ry, rx) of the full-resolution point: phase (py, px) = (ry >> 1, rx >> 1) of Y, sub-point (a, b) =
  // (ry & 1, rx & 1) of the DepthToSpace, channels 4c + 2a + b of Y (c from 0 to 4); tap (ty, tx): the point
  // of F shifted by py - ty, at weight ky = 2·ty + 1 - py (yy = 2·iy - 1 + ky). Per (class, tap, pair of
  // channels of F i, i + 1), three vec4: the weights of channels 0 to 3 of Z for i, then for i + 1, then
  // those of channel 4 for i and i + 1 and two zeros.
  const auto channel = [](int ry, int rx, int c) { return 4 * c + 2 * (ry & 1) + (rx & 1); };
  std::vector<float> out;
  out.reserve((as_size(ci) * 16 * 4 * 6) + (std::size_t{16} * 8));
  for (int cls = 0; cls < 16; ++cls) {
    const int ry = cls >> 2;
    const int rx = cls & 3;
    for (int tap = 0; tap < 4; ++tap) {
      const int ky = 2 * (tap >> 1) + 1 - (ry >> 1);
      const int kx = 2 * (tap & 1) + 1 - (rx >> 1);
      const auto weight = [&](int i, int c) {
        return tail
            .weights[(((as_size(i) * as_size(co) + as_size(channel(ry, rx, c))) * 4 + as_size(ky)) * 4) +
                     as_size(kx)];
      };
      for (int i = 0; i < ci; i += 2) {
        for (int c = 0; c < 4; ++c) out.push_back(weight(i, c));
        for (int c = 0; c < 4; ++c) out.push_back(weight(i + 1, c));
        out.insert(out.end(), {weight(i, 4), weight(i + 1, 4), 0.0F, 0.0F});
      }
    }
  }
  for (int cls = 0; cls < 16; ++cls) {
    for (int c = 0; c < 5; ++c) out.push_back(tail.bias[as_size(channel(cls >> 2, cls & 3, c))]);
    out.insert(out.end(), 3, 0.0F);
  }
  return out;
}

std::uint32_t rife_fused_finish_matrix_subgroup(const net::Target& target) {
  return target.subgroup_min != 0 && target.subgroup_min <= 32 && target.subgroup_max >= 32 ? 32 : 0;
}

std::uint32_t fused_glue_matrix_subgroup(const net::Target& target) {
  return target.matrix_units && target.matrix_first ? rife_fused_finish_matrix_subgroup(target) : 0;
}

std::expected<RifeMatrixWeights, Refusal> rife_fused_tail_matrix(const net::ConvTail& tail) {
  constexpr std::size_t kN = 32;  // two tiles of 16 channels of Y
  const int ci = tail.in_channels;
  const int co = tail.out_channels;
  if (co != kRifeLastYChannels || ci <= 0 || tail.weights.size() != as_size(ci) * as_size(co) * 16 ||
      tail.bias.size() != as_size(co))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: tail {} → {} outside the end by matrices", ci, co));
  const std::size_t cip = (as_size(ci) + 15) / 16 * 16;
  RifeMatrixWeights out;
  out.weights.assign(16 * cip * kN, 0);
  // Phase (py, px) of Y, tap (ty, tx): the point of F shifted by py − ty, at weight ky = 2·ty + 1 − py.
  for (int phase = 0; phase < 4; ++phase) {
    for (int tap = 0; tap < 4; ++tap) {
      const int ky = 2 * (tap >> 1) + 1 - (phase >> 1);
      const int kx = 2 * (tap & 1) + 1 - (phase & 1);
      for (int i = 0; i < ci; ++i) {
        for (int c = 0; c < co; ++c) {
          const float w =
              tail.weights[(((as_size(i) * as_size(co) + as_size(c)) * 4 + as_size(ky)) * 4) + as_size(kx)];
          out.weights[(((as_size(phase) * 4 + as_size(tap)) * cip + as_size(i)) * kN) + as_size(c)] =
              kernels::ref::float_to_half(w);
        }
      }
    }
  }
  // The start of the sums: 16 identical rows of 32 biases (zero beyond the channels of Y).
  out.bias.assign(16 * kN, 0.0F);
  for (std::size_t r = 0; r < 16; ++r)
    std::ranges::copy(tail.bias, out.bias.begin() + static_cast<std::ptrdiff_t>(r * kN));
  return out;
}

std::expected<RifeMatrixWeights, Refusal> rife_fused_phase_tail_matrix(const net::ConvTail& tail) {
  constexpr std::size_t kN =
      std::size_t{4} * kRifeYPhaseGroup;  // the four phases of the DepthToSpace, 16 columns each
  const int ci = tail.in_channels;
  const int co = tail.out_channels;
  if (co != kernels::kFusedOutChannels || ci <= 0 || tail.weights.size() != as_size(ci) * as_size(co) * 16 ||
      tail.bias.size() != as_size(co))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: block tail {} → {} outside the phases by matrices", ci, co));
  const std::size_t cip = (as_size(ci) + 15) / 16 * 16;
  // Channel o = 4c + p of Y at column p · 16 + c.
  const auto column = [](int o) { return as_size(((o & 3) * kRifeYPhaseGroup) + (o >> 2)); };
  RifeMatrixWeights out;
  out.weights.assign(16 * cip * kN, 0);
  // Phase (py, px) of Y, tap (ty, tx): the point of F shifted by py − ty, at weight ky = 2·ty + 1 − py.
  for (int phase = 0; phase < 4; ++phase) {
    for (int tap = 0; tap < 4; ++tap) {
      const int ky = 2 * (tap >> 1) + 1 - (phase >> 1);
      const int kx = 2 * (tap & 1) + 1 - (phase & 1);
      for (int i = 0; i < ci; ++i) {
        for (int o = 0; o < co; ++o) {
          const float w =
              tail.weights[(((as_size(i) * as_size(co) + as_size(o)) * 4 + as_size(ky)) * 4) + as_size(kx)];
          out.weights[(((as_size(phase) * 4 + as_size(tap)) * cip + as_size(i)) * kN) + column(o)] =
              kernels::ref::float_to_half(w);
        }
      }
    }
  }
  // The start of the sums: 16 identical rows of the 64 biases (zero outside the channels of Y).
  out.bias.assign(16 * kN, 0.0F);
  for (std::size_t r = 0; r < 16; ++r)
    for (int o = 0; o < co; ++o) out.bias[(r * kN) + column(o)] = tail.bias[as_size(o)];
  return out;
}

RifeMatrixWeights glue_conv_matrix(const net::ConvHead& head, std::size_t padded_in) {
  constexpr std::size_t kTaps = 9;
  const auto ci = as_size(head.in_channels);
  const auto co = as_size(head.out_channels);
  RifeMatrixWeights out;
  out.weights.assign(kTaps * padded_in * co, 0);
  for (std::size_t t = 0; t < kTaps; ++t)
    for (std::size_t c = 0; c < ci; ++c)
      for (std::size_t o = 0; o < co; ++o)
        out.weights[((t * padded_in + c) * co) + o] =
            kernels::ref::float_to_half(head.weights[((o * ci + c) * kTaps) + t]);
  out.bias.reserve(16 * co + 4);
  for (int r = 0; r < 16; ++r) out.bias.insert(out.bias.end(), head.bias.begin(), head.bias.end());
  out.bias.insert(out.bias.end(), {head.alpha, 0.0F, 0.0F, 0.0F});
  return out;
}

std::expected<RifeMatrixWeights, Refusal> rife_glue_conv_matrix(const net::ConvHead& head) {
  constexpr int kK = 32;  // the 28 channels of X, padded with zero weights
  const int ci = head.in_channels;
  const int co = head.out_channels;
  if (ci != kernels::rife_fused_block_channels(1) || ci > kK || (co != 16 && co != 32) ||
      head.weights.size() != as_size(co) * as_size(ci) * 9 || head.bias.size() != as_size(co))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: head {} → {} outside the glue by matrices", ci, co));
  return glue_conv_matrix(head, kK);
}

Done record_rife_fused_project_matrix(PipelineCache& pipelines, Recorder& recorder, int f_height, int f_width,
                                      int channels, const BufferView& feature, const BufferView& y,
                                      const BufferView& weights, const BufferView& bias,
                                      std::uint32_t subgroup_size, std::uint32_t pad) {
  const ProjectPush push{u32(f_height), u32(f_width)};
  const std::array buffers{feature, y, weights, bias};
  const std::array constants{u32(channels), pad};
  // One tile of 16 × 4 points of F and one spatial phase per group of 128 invocations.
  return detail::run(pipelines, recorder, "rife_fused_project_matrix", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(f_width), 16), detail::groups_for(u32(f_height), 4), 4},
                     DispatchOrder::AfterPrevious, subgroup_size);
}

Done record_rife_fused_finish_matrix(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                     bool motion, const BufferView& input, const BufferView& x_last,
                                     const BufferView& feature, const BufferView& weights,
                                     const BufferView& bias, int in_channels, const BufferView& first,
                                     const BufferView& mask, kernels::RifeWarp warp, bool hwc, bool flow_only,
                                     std::uint32_t subgroup_size, bool feature_hwc) {
  const FinishConvPush push{u32(height), u32(width), u32(height / 4), u32(width / 4)};
  const std::array buffers{input, x_last, feature, first, motion ? mask : first, weights, bias};
  const std::array constants{motion ? 1U : 0U, !motion && warp == kernels::RifeWarp::CatmullRom ? 1U : 0U,
                             flow_only ? 2U : (hwc ? 1U : 0U), u32(in_channels), feature_hwc ? 1U : 0U};
  // One tile of 64 × 16 points (16 × 4 of F) per group of 256 invocations.
  return detail::run(pipelines, recorder, "rife_fused_finish_matrix", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(width), 64), detail::groups_for(u32(height), 16), 1},
                     DispatchOrder::AfterPrevious, subgroup_size);
}

Done record_rife_fused_finish_conv(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                   bool motion, const BufferView& input, const BufferView& x_last,
                                   const BufferView& feature, const BufferView& params, int in_channels,
                                   const BufferView& first, const BufferView& mask, kernels::RifeWarp warp,
                                   bool hwc, bool flow_only) {
  const FinishConvPush push{u32(height), u32(width), u32(height / 4), u32(width / 4)};
  const std::array buffers{input, x_last, feature, first, motion ? mask : first, params};
  const std::array constants{motion ? 1U : 0U, !motion && warp == kernels::RifeWarp::CatmullRom ? 1U : 0U,
                             flow_only ? 2U : (hwc ? 1U : 0U), u32(in_channels)};
  // One tile of 32 × 32 points per group of 256 threads.
  return detail::run(pipelines, recorder, "rife_fused_finish_conv", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(width), 32), detail::groups_for(u32(height), 32), 1});
}

Done record_rife_fused_glue_conv(PipelineCache& pipelines, Recorder& recorder,
                                 const kernels::RifeFusedPlan& plan, int height, int width, int k,
                                 const BufferView& input, const BufferView& sources,
                                 std::span<const BufferView> y, const BufferView& params, int out_channels,
                                 const BufferView& head, const BufferView& flow) {
  if (!rife_glue_conv_block(plan, k) || y.size() < static_cast<std::size_t>(k))
    return refuse(RefusalCode::InputMismatch, std::format("fused RIFE: fused glue of block {} refused", k));
  const kernels::FusedDims x = kernels::rife_fused_x(plan, k, height, width);
  const GluePush push = glue_push(plan, height, width, k);
  std::array<BufferView, 9> buffers{input, sources, head};
  for (int s = 0; s < 4; ++s)
    buffers[3 + static_cast<std::size_t>(s)] = y[static_cast<std::size_t>(std::min(s, k - 1))];
  buffers[7] = params;
  buffers[8] = flow;
  const std::array constants{0U,
                             push.flows,
                             push.reduce,
                             push.scale[0],
                             push.scale[1],
                             push.scale[2],
                             push.scale[3],
                             u32(out_channels)};
  // One tile of 16 × 8 outputs of the Conv per group (rife_fused_glue_conv.comp).
  return detail::run(pipelines, recorder, "rife_fused_glue_conv", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(x.width / 2)), detail::groups_for(u32(x.height / 2), 8), 1});
}

Done record_rife_fused_glue_conv_matrix(PipelineCache& pipelines, Recorder& recorder,
                                        const kernels::RifeFusedPlan& plan, int height, int width, int k,
                                        const BufferView& input, const BufferView& sources,
                                        std::span<const BufferView> y, const BufferView& weights,
                                        const BufferView& bias, int out_channels, const BufferView& head,
                                        const BufferView& flow, std::uint32_t subgroup_size) {
  if (!rife_glue_conv_block(plan, k, true) || y.size() < static_cast<std::size_t>(k))
    return refuse(RefusalCode::InputMismatch, std::format("fused RIFE: fused glue of block {} refused", k));
  const kernels::FusedDims x = kernels::rife_fused_x(plan, k, height, width);
  const GluePush push = glue_push(plan, height, width, k);
  std::array<BufferView, 10> buffers{input, sources, head};
  for (int s = 0; s < 4; ++s)
    buffers[3 + static_cast<std::size_t>(s)] = y[static_cast<std::size_t>(std::min(s, k - 1))];
  buffers[7] = weights;
  buffers[8] = flow;
  buffers[9] = bias;
  const std::array constants{0U,
                             push.flows,
                             push.reduce,
                             push.scale[0],
                             push.scale[1],
                             push.scale[2],
                             push.scale[3],
                             u32(out_channels)};
  // One tile of 16 × 7 outputs of the Conv per group of 256 invocations (rife_fused_glue_conv_matrix.comp).
  return detail::run(pipelines, recorder, "rife_fused_glue_conv_matrix", Precision::F16, constants, buffers,
                     {}, detail::bytes_of(push),
                     {detail::groups_for(u32(x.width / 2), 16), detail::groups_for(u32(x.height / 2), 7), 1},
                     DispatchOrder::AfterPrevious, subgroup_size);
}

Done record_rife_fused_finish(PipelineCache& pipelines, Recorder& recorder,
                              const kernels::RifeFusedPlan& plan, int height, int width, bool motion,
                              const BufferView& input, const BufferView& x_last, const BufferView& y_last,
                              const BufferView& first, const BufferView& mask, kernels::RifeWarp warp,
                              bool hwc, bool flow_only) {
  const kernels::FusedDims y = kernels::rife_fused_y(plan, plan.blocks - 1, height, width);
  const FinishPush push{u32(height), u32(width), u32(y.height), u32(y.width)};
  const std::array buffers{input, x_last, y_last, first, motion ? mask : first};
  const std::array constants{motion ? 1U : 0U, !motion && warp == kernels::RifeWarp::CatmullRom ? 1U : 0U,
                             flow_only ? 2U : (hwc ? 1U : 0U)};
  return detail::run(pipelines, recorder, "rife_fused_finish", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(width)), detail::groups_for(u32(height)), 1});
}

// --- Encoding a pair ---

std::expected<Recording*, Refusal> RifeFusedEngine::shift_encoding() {
  if (shift_) return shift_.get();
  auto recorder = Recorder::begin(context_, memory_);
  if (!recorder) return std::unexpected(std::move(recorder.error()));
  const std::int64_t half_planes = std::int64_t{kFusedEncodePlanes / 2} * height_ * width_;
  const BufferView first = scratch(layout_.encode, half_planes);
  const BufferView second = scratch(layout_.encode + static_cast<std::size_t>(first.size), half_planes);
  const VkBuffer buffer = first.buffer;
  const DeviceFunctions& fn = context_.fn();
  const auto copy = [&fn, buffer, &first, &second](VkCommandBuffer cb) {
    const VkBufferCopy region{.srcOffset = second.offset, .dstOffset = first.offset, .size = first.size};
    fn.vkCmdCopyBuffer(cb, buffer, buffer, 1, &region);
  };
  // second is read: declared with first, the ordering between lanes also sees the read.
  const std::array touched{first, second};
  if (auto ok = recorder->commands(copy, touched, false); !ok) return std::unexpected(ok.error());
  auto recording = recorder->finish();
  if (!recording) return std::unexpected(std::move(recording.error()));
  shift_ = std::move(*recording);
  return shift_.get();
}

Done RifeFusedEngine::submit_net(BackendQueue& queue, VulkanEngine& piece, const BufferView& in,
                                 const BufferView& out) {
  const std::array ins{in};
  const std::array outs{out};
  auto recording = piece.net().recording(ins, outs);
  if (!recording) return std::unexpected(recording.error());
  return queue.submit(**recording);
}

std::expected<bool, Refusal> RifeFusedEngine::encode_pair(BackendQueue& queue, const BufferView& input,
                                                          Hint hint,
                                                          const std::optional<BufferView>& encoded_from) {
  // The encoding of the last call carried through to the end serves as is for the same instant (same input),
  // or for A when the pair follows; without a successful previous call, both images go through the encoder.
  if (hint == Hint::TimesOnly && encoded_from == input) return false;
  const std::int64_t plane = std::int64_t{height_} * width_;
  // The encoder reads one image (A at planes 0 to 2 of the input, B at planes 3 to 5) and writes its 4
  // encoding planes, A then B.
  const auto image = [&](int first_plane) {
    return BufferView{.buffer = input.buffer,
                      .offset = input.offset + static_cast<VkDeviceSize>(first_plane * plane) * kHalf,
                      .size = static_cast<VkDeviceSize>(3 * plane) * kHalf};
  };
  const BufferView encode_a = scratch(layout_.encode, (kFusedEncodePlanes / 2) * plane);
  const BufferView encode_b =
      scratch(layout_.encode + static_cast<std::size_t>(encode_a.size), (kFusedEncodePlanes / 2) * plane);
  if (hint == Hint::Follows && encoded_from) {
    auto shift = shift_encoding();
    if (!shift) return std::unexpected(shift.error());
    if (auto ok = queue.submit(**shift); !ok) return std::unexpected(ok.error());
  } else {
    if (auto ok = submit_net(queue, *pieces_[0], image(0), encode_a); !ok) return std::unexpected(ok.error());
    ++encodes_;
  }
  if (auto ok = submit_net(queue, *pieces_[0], image(3), encode_b); !ok) return std::unexpected(ok.error());
  ++encodes_;
  return true;
}

std::expected<std::unique_ptr<Recording>, Refusal> RifeFusedEngine::record_entry(const BufferView& input) {
  auto recorder = Recorder::begin(context_, memory_);
  if (!recorder) return std::unexpected(std::move(recorder.error()));
  const std::int64_t plane = std::int64_t{height_} * width_;
  if (auto ok = record_rife_fused_entry(pipelines_, *recorder, plan_, height_, width_, input,
                                        scratch(layout_.encode, kFusedEncodePlanes * plane),
                                        scratch(layout_.x[0], x_elements(0)), x_hwc_[0]);
      !ok) {
    return std::unexpected(ok.error());
  }
  return recorder->finish();
}

std::expected<std::unique_ptr<Recording>, Refusal> RifeFusedEngine::record_glue(const BufferView& input,
                                                                                int k) {
  auto recorder = Recorder::begin(context_, memory_);
  if (!recorder) return std::unexpected(std::move(recorder.error()));
  std::vector<BufferView> y;
  y.reserve(static_cast<std::size_t>(k));
  for (int s = 0; s < k; ++s) y.push_back(y_view(s));
  const auto i = static_cast<std::size_t>(k);
  if (const std::optional<Buffer>& head = head_params_[i]) {
    const BufferView flow = k == plan_.blocks - 1
                                ? scratch(flow_offset(), std::int64_t{kFusedFlowChannels} * height_ * width_)
                                : scratch(layout_.x[i], x_elements(k));  // not written
    if (auto ok = record_head(*recorder, *head, input, k, y, flow); !ok) return std::unexpected(ok.error());
    return recorder->finish();
  }
  if (auto ok = record_rife_fused_glue(pipelines_, *recorder, plan_, height_, width_, k, input,
                                       sources_view(), scratch(layout_.x[i], x_elements(k)), y, x_hwc_[i]);
      !ok) {
    return std::unexpected(ok.error());
  }
  return recorder->finish();
}

// The glue and the head of block k: through matrices (matrix_subgroup_), otherwise in FMA.
Done RifeFusedEngine::record_head(Recorder& recorder, const Buffer& params, const BufferView& input, int k,
                                  std::span<const BufferView> y, const BufferView& flow) {
  const auto i = static_cast<std::size_t>(k);
  const BufferView out = scratch(layout_.x[i], x_elements(k));
  if (matrix_subgroup_ == 0)
    return record_rife_fused_glue_conv(pipelines_, recorder, plan_, height_, width_, k, input, sources_view(),
                                       y, params.view(), head_channels_[i], out, flow);
  auto weights = params.view(0, head_bias_offset_[i]);
  if (!weights) return std::unexpected(weights.error());
  auto bias = params.view(head_bias_offset_[i], params.size() - head_bias_offset_[i]);
  if (!bias) return std::unexpected(bias.error());
  return record_rife_fused_glue_conv_matrix(pipelines_, recorder, plan_, height_, width_, k, input,
                                            sources_view(), y, *weights, *bias, head_channels_[i], out, flow,
                                            matrix_subgroup_);
}

std::expected<std::unique_ptr<Recording>, Refusal> RifeFusedEngine::record_finish(
    const BufferView& input, std::span<const BufferView> outputs) {
  auto recorder = Recorder::begin(context_, memory_);
  if (!recorder) return std::unexpected(std::move(recorder.error()));
  const int last = plan_.blocks - 1;
  const auto i = static_cast<std::size_t>(last);
  const bool flow_only = head_params_[i].has_value();
  const BufferView x_last = flow_only
                                ? scratch(flow_offset(), std::int64_t{kFusedFlowChannels} * height_ * width_)
                                : scratch(layout_.x[i], x_elements(last));
  const BufferView& mask = motion_ ? outputs[1] : outputs[0];
  const Done ok = tail_params_
                      ? record_tail_finish(*recorder, *tail_params_, input, x_last, outputs, flow_only)
                      : record_rife_fused_finish(pipelines_, *recorder, plan_, height_, width_, motion_,
                                                 input, x_last, scratch(layout_.y[i], last_net_elements()),
                                                 outputs[0], mask, warp_, x_hwc_[i], flow_only);
  if (!ok) return std::unexpected(ok.error());
  return recorder->finish();
}

// The end that computes the final ConvTranspose: through matrices (matrix_subgroup_), otherwise in FMA.
Done RifeFusedEngine::record_tail_finish(Recorder& recorder, const Buffer& tail, const BufferView& input,
                                         const BufferView& x_last, std::span<const BufferView> outputs,
                                         bool flow_only) {
  const auto i = static_cast<std::size_t>(plan_.blocks - 1);
  const BufferView feature = scratch(layout_.y[i], last_net_elements());
  const BufferView& mask = motion_ ? outputs[1] : outputs[0];
  if (matrix_subgroup_ == 0)
    return record_rife_fused_finish_conv(pipelines_, recorder, height_, width_, motion_, input, x_last,
                                         feature, tail.view(), tail_channels_, outputs[0], mask, warp_,
                                         x_hwc_[i], flow_only);
  auto weights = tail.view(0, tail_bias_offset_);
  if (!weights) return std::unexpected(weights.error());
  auto bias = tail.view(tail_bias_offset_, tail.size() - tail_bias_offset_);
  if (!bias) return std::unexpected(bias.error());
  return record_rife_fused_finish_matrix(pipelines_, recorder, height_, width_, motion_, input, x_last,
                                         feature, *weights, *bias, tail_channels_, outputs[0], mask, warp_,
                                         x_hwc_[i], flow_only, matrix_subgroup_, feature_hwc_);
}

std::expected<RifeFusedEngine::Glue*, Refusal> RifeFusedEngine::glue_for(
    const BufferView& input, std::span<const BufferView> outputs) {
  const std::array<BufferView, 3> io{input, outputs[0], outputs.size() > 1 ? outputs[1] : BufferView{}};
  if (Glue* found = glues_.find(io)) return found;
  auto glue = make_glue(input, outputs);
  if (!glue) return std::unexpected(std::move(glue.error()));
  (*glue)->io = io;
  return glues_.keep(std::move(*glue), retired_);
}

std::expected<std::unique_ptr<RifeFusedEngine::Glue>, Refusal> RifeFusedEngine::make_glue(
    const BufferView& input, std::span<const BufferView> outputs) {
  auto glue = std::make_unique<Glue>();
  {
    auto recorder = Recorder::begin(context_, memory_);
    if (!recorder) return std::unexpected(std::move(recorder.error()));
    const std::int64_t plane = std::int64_t{height_} * width_;
    if (auto ok = record_rife_fused_pack_sources(pipelines_, *recorder, height_, width_, input,
                                                 scratch(layout_.encode, kFusedEncodePlanes * plane),
                                                 sources_view());
        !ok) {
      return std::unexpected(ok.error());
    }
    auto pack = recorder->finish();
    if (!pack) return std::unexpected(std::move(pack.error()));
    glue->pack = std::move(*pack);
  }
  auto entry = record_entry(input);
  if (!entry) return std::unexpected(std::move(entry.error()));
  glue->steps.push_back(std::move(*entry));
  for (int k = 1; k < plan_.blocks; ++k) {
    auto step = record_glue(input, k);
    if (!step) return std::unexpected(std::move(step.error()));
    glue->steps.push_back(std::move(*step));
  }
  auto finish = record_finish(input, outputs);
  if (!finish) return std::unexpected(std::move(finish.error()));
  glue->steps.push_back(std::move(*finish));
  return glue;
}

// --- Queuing ---

Done RifeFusedEngine::submit_blocks(BackendQueue& queue, const Glue& glue) {
  for (int k = 0; k < plan_.blocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    if (auto ok = queue.submit(*glue.steps[i]); !ok) return ok;  // input of block k
    // The piece writes Y, or F, which its tail (projections_) stores into Y.
    const BufferView y = k == plan_.blocks - 1 ? scratch(layout_.y[i], last_net_elements())
                         : projections_[i]     ? feature_view(k)
                                               : y_view(k);
    if (auto ok = submit_net(queue, *pieces_[i + 1], scratch(layout_.x[i], x_elements(k)), y); !ok) return ok;
    if (projections_[i]) {
      if (auto ok = queue.submit(*projections_[i]); !ok) return ok;
    }
  }
  return {};
}

std::expected<void, Refusal> RifeFusedEngine::enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs) {
  const Hint hint = std::exchange(hint_, Hint::None);  // for this call only, even if refused
  if (inputs.size() != 1 || outputs.size() != outputs_.size())
    return refuse(RefusalCode::InputMismatch,
                  std::format("fused RIFE: 1 input and {} outputs expected", outputs_.size()));
  const std::int64_t plane = std::int64_t{height_} * width_;
  const auto view_of = [&](const Tensor& t, int planes,
                           std::string_view what) -> std::expected<BufferView, Refusal> {
    const Shape want{.dims = {1, planes, height_, width_}};
    if (t.type != TensorType::F16 || !(t.shape == want) || t.handle == 0)
      return refuse(RefusalCode::InputMismatch,
                    std::format("fused RIFE: {} FP16 1×{}×{}×{} expected", what, planes, height_, width_));
    return BufferView{.buffer = detail::to_buffer(t.handle),
                      .offset = t.offset,
                      .size = static_cast<VkDeviceSize>(planes * plane) * kHalf};
  };
  auto input = view_of(inputs[0], kFusedInputPlanes, "input");
  if (!input) return std::unexpected(input.error());
  std::array<BufferView, 2> outs{};
  auto first = view_of(outputs[0], motion_ ? kFusedFlowChannels : 3, motion_ ? "flow" : "output");
  if (!first) return std::unexpected(first.error());
  outs[0] = *first;
  if (motion_) {
    auto mask = view_of(outputs[1], 1, "mask");
    if (!mask) return std::unexpected(mask.error());
    outs[1] = *mask;
  }
  glues_.forget_destroyed(retired_);
  std::optional<BufferView> encoded_from =
      std::exchange(encoded_from_, std::nullopt);  // taken back at the end
  // The input of the last call destroyed since: its handle may designate other images, everything is encoded
  // again.
  if (encoded_from && glues_.gone(*encoded_from)) encoded_from.reset();
  auto glue = glue_for(*input, std::span<const BufferView>(outs).first(outputs_.size()));
  if (!glue) return std::unexpected(glue.error());
  auto encoded = encode_pair(queue, *input, hint, encoded_from);
  if (!encoded) return std::unexpected(encoded.error());
  if (*encoded) {
    if (auto ok = queue.submit(*(*glue)->pack); !ok) return ok;
  }
  if (auto ok = submit_blocks(queue, **glue); !ok) return ok;
  auto done = queue.submit(*(*glue)->steps.back());
  if (done) encoded_from_ = *input;
  return done;
}

}  // namespace kirari::gpu::vk
