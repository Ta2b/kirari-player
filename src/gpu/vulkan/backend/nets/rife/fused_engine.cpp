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

// The push constants of the kernels, in the order of their GLSL blocks.
struct EntryPush {
  std::uint32_t height, width, reduce, out_height, out_width;
};
struct GluePush {
  std::uint32_t height, width, out_height, out_width;
};
struct FinishPush {
  std::uint32_t height, width, y_height, y_width;  // of Y, or of F
};
struct SizePush {
  std::uint32_t height, width;
};

using core::parse_int;
using core::split;

std::uint32_t u32(int v) {
  return static_cast<std::uint32_t>(v);
}

GluePush glue_push(const kernels::RifeFusedPlan& plan, const RifeTextures& textures, int k) {
  const kernels::FusedDims x = kernels::rife_fused_x(plan, k, textures.height(), textures.width());
  return {u32(textures.height()), u32(textures.width()), u32(x.height), u32(x.width)};
}

// Constants 1 and 2 of the glue of block k: its input reduction, the tables that hold the flow so far.
std::array<std::uint32_t, 2> glue_constants(const kernels::RifeFusedPlan& plan, int k) {
  return {u32(plan.reduce[static_cast<std::size_t>(k)]), u32(rife_tables_before(plan, k))};
}

// The ten images that the glue of block k samples, image A in slot first (rife_fused_glue.glsl).
std::array<VkImageView, 10> glue_images(const kernels::RifeFusedPlan& plan, const RifeTextures& textures,
                                        unsigned first, int k) {
  std::array<VkImageView, 10> views{};
  auto at = std::ranges::copy(textures.images(first), views.begin()).out;
  at = std::ranges::copy(textures.flows(), at).out;
  std::ranges::copy(textures.found(rife_tables_before(plan, k) - 1), at);
  return views;
}

// The end's buffers after input and what the last block left: the image, or the flow and the mask.
const BufferView& end_mask(const RifeEnd& end) {
  return end.motion ? end.mask : end.first;
}
// Constants 0 to 2 of the end.
std::array<std::uint32_t, 3> end_constants(const RifeEnd& end) {
  return {end.motion ? 1U : 0U, !end.motion && end.warp == kernels::RifeWarp::CatmullRom ? 1U : 0U,
          u32(kRifeTables)};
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
  if (!kernels::rife_fused_size_valid(key.plan, key.height, key.width) || !rife_tables_hold(key.plan))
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
  if (auto ok = expect_piece(*pieces[0], "encoder", {1, 3, h, w}, {1, kFusedEncodePlanes, h, w}); !ok)
    return std::unexpected(ok.error());
  auto textures = RifeTextures::create(context, memory, h, w);
  if (!textures) return std::unexpected(textures.error());
  std::unique_ptr<RifeFusedEngine> engine(
      new RifeFusedEngine(context, memory, pipelines, std::move(*textures)));
  engine->plan_ = key.plan;
  engine->height_ = h;
  engine->width_ = w;
  engine->motion_ = key.motion;
  engine->warp_ = key.warp;
  engine->matrix_subgroup_ = matrix_subgroup;
  engine->outputs_ =
      key.motion ? std::vector<std::string>{"flow", "mask"} : std::vector<std::string>{"output"};
  if (auto ok = engine->take_blocks(key, pieces, heads, tail, block_tails); !ok)
    return std::unexpected(ok.error());
  engine->pieces_ = std::move(pieces);
  if (auto ok = engine->read_layouts(); !ok) return std::unexpected(ok.error());
  if (auto ok = engine->allocate(); !ok) return std::unexpected(ok.error());
  // The first frame would ask the driver for the pipelines of its glues one after the other.
  pipelines.rehearse([&] {
    if (auto recorder = Recorder::begin(context, memory)) std::ignore = engine->record_all(*recorder);
  });
  if (auto ok = engine->make_found(); !ok) return std::unexpected(ok.error());
  return engine;
}

RifeFusedEngine::~RifeFusedEngine() = default;

Done RifeFusedEngine::take_blocks(const RifeFusedKey& key,
                                  std::span<const std::unique_ptr<VulkanEngine>> pieces,
                                  std::span<const net::ConvHead> heads,
                                  const std::optional<net::ConvTail>& tail,
                                  std::span<const net::ConvTail> block_tails) {
  std::size_t head = 0;
  for (int k = 0; k < plan_.blocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    const kernels::FusedDims x = kernels::rife_fused_x(plan_, k, height_, width_);
    const kernels::FusedDims y = kernels::rife_fused_y(plan_, k, height_, width_);
    lower::Dims in{1, x.channels, x.height, x.width};
    if (rife_glue_conv_block(plan_, k, key.matrix_blocks)) {
      if (head >= heads.size()) return refuse(RefusalCode::InputMismatch, "fused RIFE: head missing");
      if (auto ok = take_head(k, heads[head++]); !ok) return ok;
      in = {1, heads_[i].channels, x.height / 2, x.width / 2};
    }
    // A block stops at F, the input of its final ConvTranspose (at half of Y), when another kernel computes
    // it. Otherwise at Y: the last one, reduced to the channels that the end reads, the others by phase.
    const bool last = k == plan_.blocks - 1;
    lower::Dims out{1, 4 * kRifeYHalves, y.height / 2, y.width / 2};
    if (last) out = {1, kRifeLastYChannels, y.height, y.width};
    if (last ? tail.has_value() : !block_tails.empty()) {
      if (auto ok = take_tail(k, last ? *tail : block_tails[i]); !ok) return ok;
      out = {1, tails_[i].channels, y.height / 2, y.width / 2};
    }
    if (auto ok = expect_piece(*pieces[i + 1], std::format("block {}", k), in, out); !ok) return ok;
  }
  if (head != heads.size()) return refuse(RefusalCode::InputMismatch, "fused RIFE: too many heads");
  return {};
}

Done RifeFusedEngine::read_layouts() {
  for (int k = 0; k < plan_.blocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    const lower::Graph& g = pieces_[i + 1]->net().graph();
    x_hwc_[i] = g.tensors[g.inputs[0]].layout == lower::Layout::Nhwc16;
    feature_hwc_[i] = tails_[i].weights && g.tensors[g.outputs[0]].layout == lower::Layout::Nhwc16;
    // The projections read F in Nhwc16 only, the matrix end both ways, the one in FMA in planes only.
    if (tails_[i].weights && k < plan_.blocks - 1 && !feature_hwc_[i])
      return refuse(RefusalCode::InputMismatch, std::format("fused RIFE: F of block {} outside Nhwc16", k));
    if (feature_hwc_[i] && matrix_subgroup_ == 0)
      return refuse(RefusalCode::InputMismatch, "fused RIFE: F in Nhwc16 without the end by matrices");
  }
  return {};
}

Done RifeFusedEngine::allocate() {
  std::int64_t in = 0;
  std::int64_t out = encode_elements();
  for (int k = 0; k < plan_.blocks; ++k) {
    in = std::max(in, input_elements(k));
    out = std::max(out, output_elements(k));
  }
  outputs_at_ = kernels::fused_align(static_cast<std::size_t>(in) * kHalf);
  auto work = Buffer::create(context_, memory_, outputs_at_ + static_cast<VkDeviceSize>(out) * kHalf,
                             MemoryUse::Device);
  if (!work) return std::unexpected(std::move(work.error()));
  work_.emplace(std::move(*work));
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

Done RifeFusedEngine::take(Taken& taken, const std::expected<RifeMatrixWeights, Refusal>& matrix,
                           int channels) {
  if (!matrix) return std::unexpected(matrix.error());
  auto buffer = upload_matrix(context_, memory_, *matrix, taken.bias_offset);
  if (!buffer) return std::unexpected(std::move(buffer.error()));
  taken.weights.emplace(std::move(*buffer));
  taken.channels = channels;
  return {};
}

Done RifeFusedEngine::take(Taken& taken, const std::expected<std::vector<float>, Refusal>& params,
                           int channels) {
  if (!params) return std::unexpected(params.error());
  const std::span<const std::byte> bytes = std::as_bytes(std::span(*params));
  auto buffer = Buffer::create(context_, memory_, bytes.size(), MemoryUse::Device);
  if (!buffer) return std::unexpected(std::move(buffer.error()));
  if (auto ok = upload(context_, memory_, *buffer, 0, bytes); !ok) return ok;
  taken.weights.emplace(std::move(*buffer));
  taken.channels = channels;
  return {};
}

Done RifeFusedEngine::take_head(int k, const net::ConvHead& head) {
  Taken& taken = heads_[static_cast<std::size_t>(k)];
  return matrix_subgroup_ != 0 ? take(taken, rife_glue_conv_matrix(head), head.out_channels)
                               : take(taken, rife_glue_conv_params(head), head.out_channels);
}

Done RifeFusedEngine::take_tail(int k, const net::ConvTail& tail) {
  Taken& taken = tails_[static_cast<std::size_t>(k)];
  if (k < plan_.blocks - 1) return take(taken, rife_fused_phase_tail_matrix(tail), tail.in_channels);
  return matrix_subgroup_ != 0 ? take(taken, rife_fused_tail_matrix(tail), tail.in_channels)
                               : take(taken, rife_fused_tail_params(tail), tail.in_channels);
}

RifeFusedEngine::MatrixViews RifeFusedEngine::matrix_views(const Taken& taken) {
  const BufferView all = taken.view();
  MatrixViews views{.weights = all, .bias = all};
  views.weights.size = taken.bias_offset;
  views.bias.offset += taken.bias_offset;
  views.bias.size -= taken.bias_offset;
  return views;
}

// --- The work buffer ---

std::int64_t RifeFusedEngine::encode_elements() const {
  return std::int64_t{kFusedEncodePlanes} * height_ * width_;
}

std::int64_t RifeFusedEngine::input_elements(int k) const {
  const auto i = static_cast<std::size_t>(k);
  kernels::FusedDims x = kernels::rife_fused_x(plan_, k, height_, width_);
  if (heads_[i].weights)  // in Nhwc16, of 16 or 32 channels
    return std::int64_t{heads_[i].channels} * (x.height / 2) * (x.width / 2);
  if (x_hwc_[i]) x.channels = kernels::rife_fused_nhwc16_pitch(x.channels);
  return x.elements();
}

std::int64_t RifeFusedEngine::output_elements(int k) const {
  const auto i = static_cast<std::size_t>(k);
  kernels::FusedDims y = kernels::rife_fused_y(plan_, k, height_, width_);
  if (tails_[i].weights) {
    const int channels = tails_[i].channels;
    return std::int64_t{feature_hwc_[i] ? kernels::rife_fused_nhwc16_pitch(channels) : channels} *
           (y.height / 2) * (y.width / 2);
  }
  if (k < plan_.blocks - 1) return kRifeYHalves * y.height * y.width;
  y.channels = kRifeLastYChannels;
  return y.elements();
}

BufferView RifeFusedEngine::area(VkDeviceSize offset, std::int64_t elements) const {
  if (!work_) return {};  // set by create(), always there
  return {.buffer = work_->handle(), .offset = offset, .size = static_cast<VkDeviceSize>(elements) * kHalf};
}

BufferView RifeFusedEngine::image_view(const BufferView& input, unsigned image) const {
  const VkDeviceSize bytes = static_cast<VkDeviceSize>(std::int64_t{3} * height_ * width_) * kHalf;
  return {.buffer = input.buffer, .offset = input.offset + image * bytes, .size = bytes};
}

// --- Recording of the kernels ---

Done record_rife_fused_pack(PipelineCache& pipelines, Recorder& recorder, const RifeTextures& textures,
                            unsigned slot, const BufferView& image, const BufferView& encode) {
  const SizePush push{u32(textures.height()), u32(textures.width())};
  const std::array buffers{image, encode};
  const auto stored = textures.stored_image(slot);
  return detail::run_textured(pipelines, recorder, "rife_fused_pack", Precision::F16, {}, buffers,
                              {.key = textures.key(), .stored = stored, .sampled = {}},
                              detail::bytes_of(push),
                              {detail::groups_for(push.width), detail::groups_for(push.height), 1});
}

Done record_rife_fused_tables(PipelineCache& pipelines, Recorder& recorder,
                              const kernels::RifeFusedPlan& plan, int k, const RifeTextures& textures,
                              const BufferView& y) {
  const int reduce = plan.reduce[static_cast<std::size_t>(k)];
  const SizePush push{u32(textures.height() / reduce), u32(textures.width() / reduce)};
  const std::array constants{rife_table_shared(plan, k) ? 1U : 0U};
  const auto stored = textures.stored_table(rife_table(reduce));
  return detail::run_textured(pipelines, recorder, "rife_fused_tables", Precision::F32, constants,
                              std::array{y}, {.key = textures.key(), .stored = stored, .sampled = {}},
                              detail::bytes_of(push),
                              {detail::groups_for(push.width), detail::groups_for(push.height), 1});
}

Done record_rife_fused_entry(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                             const BufferView& input, const RifeTextures& textures, unsigned first,
                             const BufferView& x0, bool hwc) {
  const kernels::FusedDims x = kernels::rife_fused_x(plan, 0, textures.height(), textures.width());
  const EntryPush push{u32(textures.height()), u32(textures.width()), u32(plan.reduce[0]), u32(x.height),
                       u32(x.width)};
  const std::array buffers{input, x0};
  const std::array constants{hwc ? 1U : 0U};
  const auto sampled = textures.images(first);
  return detail::run_textured(pipelines, recorder, "rife_fused_entry", Precision::F16, constants, buffers,
                              {.key = textures.key(), .stored = {}, .sampled = sampled},
                              detail::bytes_of(push),
                              {detail::groups_for(push.out_width), detail::groups_for(push.out_height), 1});
}

Done record_rife_fused_glue(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                            int k, const BufferView& input, const RifeTextures& textures, unsigned first,
                            const BufferView& xk, bool hwc) {
  if (k < 1 || k >= plan.blocks)
    return refuse(RefusalCode::InputMismatch, std::format("fused RIFE: no glue before block {}", k));
  const GluePush push = glue_push(plan, textures, k);
  const std::array buffers{input, xk};
  const auto [reduce, tables] = glue_constants(plan, k);
  const std::array constants{hwc ? 1U : 0U, reduce, tables};
  const auto sampled = glue_images(plan, textures, first, k);
  return detail::run_textured(pipelines, recorder, "rife_fused_glue", Precision::F16, constants, buffers,
                              {.key = textures.key(), .stored = {}, .sampled = sampled},
                              detail::bytes_of(push),
                              {detail::groups_for(push.out_width), detail::groups_for(push.out_height), 1});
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
  RifeMatrixWeights out = glue_conv_matrix(head, kK);
  // The mask (channel 15 of X) changes places with the first of the padding
  // (rife_fused_glue_conv_matrix.comp).
  for (std::ptrdiff_t tap = 0; tap < 9; ++tap) {
    const auto channel = [&](std::ptrdiff_t c) { return out.weights.begin() + (tap * kK + c) * co; };
    std::swap_ranges(channel(15), channel(16), channel(ci));
  }
  return out;
}

Done record_rife_fused_project_matrix(PipelineCache& pipelines, Recorder& recorder,
                                      const kernels::RifeFusedPlan& plan, int k, const RifeTextures& textures,
                                      int channels, const BufferView& feature, const BufferView& weights,
                                      const BufferView& bias, std::uint32_t subgroup_size,
                                      std::uint32_t pad) {
  const int reduce = plan.reduce[static_cast<std::size_t>(k)];
  const SizePush push{u32(textures.height() / (4 * reduce)), u32(textures.width() / (4 * reduce))};
  const std::array buffers{feature, weights, bias};
  const std::array constants{u32(channels), pad, rife_table_shared(plan, k) ? 1U : 0U};
  const auto stored = textures.stored_table(rife_table(reduce));
  // One tile of 16 × 4 points of F and one spatial phase per group of 128 invocations.
  return detail::run_textured(
      pipelines, recorder, "rife_fused_project_matrix", Precision::F16, constants, buffers,
      {.key = textures.key(), .stored = stored, .sampled = {}}, detail::bytes_of(push),
      {detail::groups_for(push.width, 16), detail::groups_for(push.height, 4), 4}, subgroup_size);
}

Done record_rife_fused_glue_conv(PipelineCache& pipelines, Recorder& recorder,
                                 const kernels::RifeFusedPlan& plan, int k, const BufferView& input,
                                 const RifeTextures& textures, unsigned first, const BufferView& params,
                                 int out_channels, const BufferView& head) {
  if (!rife_glue_conv_block(plan, k))
    return refuse(RefusalCode::InputMismatch, std::format("fused RIFE: fused glue of block {} refused", k));
  const GluePush push = glue_push(plan, textures, k);
  const std::array buffers{input, head, params};
  const auto [reduce, tables] = glue_constants(plan, k);
  const std::array constants{0U, reduce, tables, u32(out_channels)};
  const auto sampled = glue_images(plan, textures, first, k);
  // One tile of 16 × 8 outputs of the Conv per group.
  return detail::run_textured(
      pipelines, recorder, "rife_fused_glue_conv", Precision::F16, constants, buffers,
      {.key = textures.key(), .stored = {}, .sampled = sampled}, detail::bytes_of(push),
      {detail::groups_for(push.out_width / 2), detail::groups_for(push.out_height / 2, 8), 1});
}

Done record_rife_fused_glue_conv_matrix(PipelineCache& pipelines, Recorder& recorder,
                                        const kernels::RifeFusedPlan& plan, int k, const BufferView& input,
                                        const RifeTextures& textures, unsigned first,
                                        const BufferView& weights, const BufferView& bias, int out_channels,
                                        const BufferView& head, std::uint32_t subgroup_size) {
  if (!rife_glue_conv_block(plan, k, true))
    return refuse(RefusalCode::InputMismatch, std::format("fused RIFE: fused glue of block {} refused", k));
  const GluePush push = glue_push(plan, textures, k);
  const std::array buffers{input, head, weights, bias};
  const auto [reduce, tables] = glue_constants(plan, k);
  const std::array constants{0U, reduce, tables, u32(out_channels)};
  const auto sampled = glue_images(plan, textures, first, k);
  // One tile of 16 × 7 outputs of the Conv per group of 256 invocations.
  return detail::run_textured(
      pipelines, recorder, "rife_fused_glue_conv_matrix", Precision::F16, constants, buffers,
      {.key = textures.key(), .stored = {}, .sampled = sampled}, detail::bytes_of(push),
      {detail::groups_for(push.out_width / 2), detail::groups_for(push.out_height / 2, 7), 1}, subgroup_size);
}

Done record_rife_fused_finish(PipelineCache& pipelines, Recorder& recorder, const BufferView& input,
                              const RifeTextures& textures, const BufferView& y_last, const RifeEnd& end) {
  const FinishPush push{u32(textures.height()), u32(textures.width()), u32(textures.height() / 2),
                        u32(textures.width() / 2)};
  const std::array buffers{input, y_last, end.first, end_mask(end)};
  const auto constants = end_constants(end);
  const auto sampled = textures.flows();
  return detail::run_textured(pipelines, recorder, "rife_fused_finish", Precision::F16, constants, buffers,
                              {.key = textures.key(), .stored = {}, .sampled = sampled},
                              detail::bytes_of(push),
                              {detail::groups_for(push.width), detail::groups_for(push.height), 1});
}

Done record_rife_fused_finish_conv(PipelineCache& pipelines, Recorder& recorder, const BufferView& input,
                                   const RifeTextures& textures, const BufferView& feature,
                                   const BufferView& params, int in_channels, const RifeEnd& end) {
  const FinishPush push{u32(textures.height()), u32(textures.width()), u32(textures.height() / 4),
                        u32(textures.width() / 4)};
  const std::array buffers{input, feature, end.first, end_mask(end), params};
  const auto [motion, cubic, tables] = end_constants(end);
  const std::array constants{motion, cubic, tables, u32(in_channels)};
  const auto sampled = textures.flows();
  // One tile of 32 × 32 points per group of 256 threads.
  return detail::run_textured(pipelines, recorder, "rife_fused_finish_conv", Precision::F16, constants,
                              buffers, {.key = textures.key(), .stored = {}, .sampled = sampled},
                              detail::bytes_of(push),
                              {detail::groups_for(push.width, 32), detail::groups_for(push.height, 32), 1});
}

Done record_rife_fused_finish_matrix(PipelineCache& pipelines, Recorder& recorder, const BufferView& input,
                                     const RifeTextures& textures, const BufferView& feature,
                                     const BufferView& weights, const BufferView& bias, int in_channels,
                                     const RifeEnd& end, std::uint32_t subgroup_size, bool feature_hwc) {
  const FinishPush push{u32(textures.height()), u32(textures.width()), u32(textures.height() / 4),
                        u32(textures.width() / 4)};
  const std::array buffers{input, feature, end.first, end_mask(end), weights, bias};
  const auto [motion, cubic, tables] = end_constants(end);
  const std::array constants{motion, cubic, tables, u32(in_channels), feature_hwc ? 1U : 0U};
  const auto sampled = textures.flows();
  // One tile of 64 × 16 points (16 × 4 of F) per group of 256 invocations.
  return detail::run_textured(
      pipelines, recorder, "rife_fused_finish_matrix", Precision::F16, constants, buffers,
      {.key = textures.key(), .stored = {}, .sampled = sampled}, detail::bytes_of(push),
      {detail::groups_for(push.width, 64), detail::groups_for(push.height, 16), 1}, subgroup_size);
}

// --- What a call replays ---

Done RifeFusedEngine::record_block_input(Recorder& recorder, const BufferView& input, unsigned first, int k) {
  const auto i = static_cast<std::size_t>(k);
  if (heads_[i].weights) return record_head(recorder, input, first, k);
  const BufferView x = area(0, input_elements(k));
  if (k == 0)
    return record_rife_fused_entry(pipelines_, recorder, plan_, input, textures_, first, x, x_hwc_[i]);
  return record_rife_fused_glue(pipelines_, recorder, plan_, k, input, textures_, first, x, x_hwc_[i]);
}

Done RifeFusedEngine::record_head(Recorder& recorder, const BufferView& input, unsigned first, int k) {
  const Taken& head = heads_[static_cast<std::size_t>(k)];
  const BufferView out = area(0, input_elements(k));
  if (matrix_subgroup_ == 0)
    return record_rife_fused_glue_conv(pipelines_, recorder, plan_, k, input, textures_, first, head.view(),
                                       head.channels, out);
  const MatrixViews views = matrix_views(head);
  return record_rife_fused_glue_conv_matrix(pipelines_, recorder, plan_, k, input, textures_, first,
                                            views.weights, views.bias, head.channels, out, matrix_subgroup_);
}

Done RifeFusedEngine::record_found(Recorder& recorder, int k) {
  const Taken& tail = tails_[static_cast<std::size_t>(k)];
  const BufferView left = area(outputs_at_, output_elements(k));  // F or Y
  if (!tail.weights) return record_rife_fused_tables(pipelines_, recorder, plan_, k, textures_, left);
  const std::uint32_t shared = context_.caps().max_shared_memory;
  const std::optional<std::uint32_t> pad = rife_fused_project_pad(tail.channels, shared);
  if (!pad)
    return refuse(RefusalCode::FormatUnsupported,
                  std::format("fused RIFE: block {} projection takes {} bytes of shared memory, the device "
                              "has {}",
                              k, rife_fused_project_shared_bytes(tail.channels, 0), shared));
  const MatrixViews views = matrix_views(tail);
  return record_rife_fused_project_matrix(pipelines_, recorder, plan_, k, textures_, tail.channels, left,
                                          views.weights, views.bias, matrix_subgroup_, *pad);
}

Done RifeFusedEngine::make_found() {
  for (int k = 0; k + 1 < plan_.blocks; ++k) {
    auto recorder = Recorder::begin(context_, memory_);
    if (!recorder) return std::unexpected(std::move(recorder.error()));
    if (auto ok = record_found(*recorder, k); !ok) return ok;
    auto done = recorder->finish();
    if (!done) return std::unexpected(std::move(done.error()));
    found_[static_cast<std::size_t>(k)] = std::move(*done);
  }
  return {};
}

Done RifeFusedEngine::record_finish(Recorder& recorder, const BufferView& input,
                                    std::span<const BufferView> outputs) {
  const auto last = static_cast<std::size_t>(plan_.blocks - 1);
  const Taken& tail = tails_[last];
  const RifeEnd end{
      .motion = motion_, .warp = warp_, .first = outputs[0], .mask = motion_ ? outputs[1] : BufferView{}};
  const BufferView left = area(outputs_at_, output_elements(plan_.blocks - 1));  // F or Y
  if (!tail.weights) return record_rife_fused_finish(pipelines_, recorder, input, textures_, left, end);
  if (matrix_subgroup_ == 0)
    return record_rife_fused_finish_conv(pipelines_, recorder, input, textures_, left, tail.view(),
                                         tail.channels, end);
  const MatrixViews views = matrix_views(tail);
  return record_rife_fused_finish_matrix(pipelines_, recorder, input, textures_, left, views.weights,
                                         views.bias, tail.channels, end, matrix_subgroup_,
                                         feature_hwc_[last]);
}

Done RifeFusedEngine::record_all(Recorder& recorder) {
  const std::array<BufferView, 2> outputs{};
  if (auto ok = record_rife_fused_pack(pipelines_, recorder, textures_, 0, {}, {}); !ok) return ok;
  for (int k = 0; k < plan_.blocks; ++k) {
    if (auto ok = record_block_input(recorder, {}, 0, k); !ok) return ok;
    if (k + 1 == plan_.blocks) break;
    if (auto ok = record_found(recorder, k); !ok) return ok;
  }
  return record_finish(recorder, {}, outputs);
}

// --- Queuing ---

Done RifeFusedEngine::submit_net(BackendQueue& queue, VulkanEngine& piece, const BufferView& in,
                                 const BufferView& out) {
  const std::array ins{in};
  const std::array outs{out};
  auto recording = piece.net().recording(ins, outs);
  if (!recording) return std::unexpected(recording.error());
  return queue.submit(**recording);
}

Done RifeFusedEngine::submit_images(BackendQueue& queue, Start& start, const Ring::Pass& pass) {
  const BufferView encode = area(outputs_at_, encode_elements());
  for (unsigned image = 0; image < kernels::kFusedImages; ++image) {
    if (!ring_.encodes(pass, image)) continue;
    const BufferView planes = image_view(start.io[0], image);
    if (auto ok = submit_net(queue, *pieces_[0], planes, encode); !ok) return ok;
    const unsigned slot = ring_.slot(pass, image);
    if (auto ok = submit_step(queue, start.packs[image][slot], context_, memory_,
                              [&](Recorder& r) {
                                return record_rife_fused_pack(pipelines_, r, textures_, slot, planes, encode);
                              });
        !ok)
      return ok;
  }
  return {};
}

Done RifeFusedEngine::submit_blocks(BackendQueue& queue, Start& start, unsigned first) {
  for (int k = 0; k < plan_.blocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    if (auto ok = submit_step(queue, start.blocks[first][i], context_, memory_,
                              [&](Recorder& r) { return record_block_input(r, start.io[0], first, k); });
        !ok)
      return ok;
    if (auto ok = submit_net(queue, *pieces_[i + 1], area(0, input_elements(k)),
                             area(outputs_at_, output_elements(k)));
        !ok)
      return ok;
    if (!found_[i]) continue;  // the last block: the end reads what it left
    if (auto ok = queue.submit(*found_[i]); !ok) return ok;
  }
  return {};
}

Done RifeFusedEngine::submit_chain(BackendQueue& queue, const BufferView& input,
                                   std::span<const BufferView> outputs) {
  starts_.forget_destroyed(retired_);
  ends_.forget_destroyed(retired_);
  // The input of the last call destroyed since: its handle may designate other images, everything is encoded
  // again.
  if (const BufferView* last = ring_.last(); last != nullptr && starts_.gone(*last)) ring_.forget();
  const Ring::Pass pass = ring_.next(input);
  Start& start = starts_.of({input}, retired_);
  if (auto ok = submit_images(queue, start, pass); !ok) return ok;
  if (auto ok = submit_blocks(queue, start, pass.first); !ok) return ok;
  End& end = ends_.of({input, outputs[0], outputs.size() > 1 ? outputs[1] : BufferView{}}, retired_);
  return submit_step(queue, end.step, context_, memory_,
                     [&](Recorder& r) { return record_finish(r, input, outputs); });
}

std::expected<void, Refusal> RifeFusedEngine::enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs) {
  const auto view_of = [&](const Tensor& t, int planes,
                           std::string_view what) -> std::expected<BufferView, Refusal> {
    const Shape want{.dims = {1, planes, height_, width_}};
    if (t.type != TensorType::F16 || !(t.shape == want) || t.handle == 0)
      return refuse(RefusalCode::InputMismatch,
                    std::format("fused RIFE: {} FP16 1×{}×{}×{} expected", what, planes, height_, width_));
    return BufferView{.buffer = detail::to_buffer(t.handle),
                      .offset = t.offset,
                      .size = static_cast<VkDeviceSize>(std::int64_t{planes} * height_ * width_) * kHalf};
  };
  const auto call = [&]() -> Done {
    if (inputs.size() != 1 || outputs.size() != outputs_.size())
      return refuse(RefusalCode::InputMismatch,
                    std::format("fused RIFE: 1 input and {} outputs expected", outputs_.size()));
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
    return submit_chain(queue, *input, std::span<const BufferView>(outs).first(outputs_.size()));
  };
  auto done = call();
  // Refused, before or within the chain: its announcement was for this call, and the slots may hold half of
  // it.
  if (!done) ring_.forget();
  return done;
}

}  // namespace kirari::gpu::vk
