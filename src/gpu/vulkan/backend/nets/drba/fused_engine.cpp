#include "gpu/vulkan/backend/nets/drba/fused_engine.h"

#include <algorithm>
#include <format>
#include <tuple>
#include <utility>

#include "core/charconv.h"
#include "core/text.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "lower/graph.h"

namespace kirari::gpu::vk {
namespace {

using kernels::kDrbaFusedBlocks;
using kernels::kDrbaFusedEncodeChannels;
using kernels::kDrbaFusedFixedChannels;
using kernels::kDrbaFusedImages;
using kernels::kDrbaFusedInputPlanes;
using kernels::kDrbaFusedReduce;

constexpr VkDeviceSize kHalf = 2;
constexpr std::uint32_t kLinearGroup = 256;
constexpr std::uint32_t kMaxGroups = 65535;
// Channels per pixel of the two parts of X_k in Nhwc16 (drba_fused_glue.comp): 48 fixed, 61 at stride 64.
constexpr VkDeviceSize kXFixedPitch = kDrbaFusedFixedChannels;
constexpr VkDeviceSize kXTimePitch = 64;

// The kernels' push constants, in the order of their GLSL blocks.
struct PrePush {
  std::uint32_t height, width, groups_x, from, first;
};
struct PostPush {
  std::uint32_t enc_height, enc_width, groups_x, from, first;
};
struct GluePush {
  std::uint32_t height, width, full_height, full_width, skip_fixed, first;
};
struct FinishPush {
  std::uint32_t height, width;
};
struct GlueConvPush {
  std::uint32_t height, width, full_height, full_width, cache_width, first;
};
struct ProjectPush {
  std::uint32_t f_height, f_width;
};

using core::parse_int;

std::uint32_t u32(int v) {
  return static_cast<std::uint32_t>(v);
}

// A linear dispatch of n threads in groups of 256: x bounded, the rest in y.
std::array<std::uint32_t, 3> linear_groups(std::uint64_t n, std::uint32_t& groups_x) {
  const std::uint64_t groups = (n + kLinearGroup - 1) / kLinearGroup;
  groups_x = static_cast<std::uint32_t>(std::min<std::uint64_t>(groups, kMaxGroups));
  const auto rows = static_cast<std::uint32_t>((groups + groups_x - 1) / groups_x);
  return {groups_x, rows, 1};
}

// Pixels of a block's input or output.
std::uint64_t pixels(const kernels::DrbaFusedDims& dims) {
  return static_cast<std::uint64_t>(dims.height) * static_cast<std::uint64_t>(dims.width);
}

// The views of an image in X_2, given its slot: the encoder reads its 3 planes, after those of the slots
// before, and writes its encoding after the planes of the three images.
std::pair<BufferView, BufferView> encoder_views(const BufferView& x2, unsigned slot,
                                                std::uint64_t enc_plane) {
  const VkDeviceSize plane = enc_plane * kHalf;
  const VkDeviceSize image = 3 * plane;
  const VkDeviceSize encoding = VkDeviceSize{kDrbaFusedEncodeChannels} * plane;
  return {BufferView{.buffer = x2.buffer, .offset = x2.offset + slot * image, .size = image},
          BufferView{.buffer = x2.buffer,
                     .offset = x2.offset + kernels::kDrbaFusedImagePlanes * plane + slot * encoding,
                     .size = encoding}};
}

// The inputs (the first in float16, the next, "fixed", in planes) and the output of a piece, in planes except
// out_layout.
Done expect(VulkanEngine& piece, std::string_view what, std::span<const lower::Dims> in,
            const lower::Dims& out, lower::Layout out_layout = lower::Layout::Nchw) {
  const lower::Graph& g = piece.net().graph();
  const auto refused = [&] {
    std::string want;
    for (const lower::Dims& d : in) want += (want.empty() ? "" : ", ") + lower::format_dims(d);
    return refuse(RefusalCode::InputMismatch,
                  std::format("fused DistilDRBA: {}: {} → {} expected", what, want, lower::format_dims(out)));
  };
  if (g.inputs.size() != in.size() || g.outputs.size() != 1) return refused();
  for (std::size_t i = 0; i < in.size(); ++i) {
    const lower::Tensor& x = g.tensors[g.inputs[i]];
    if (x.type != lower::DataType::F16 || x.dims != in[i] || (i > 0 && x.layout != lower::Layout::Nchw))
      return refused();
  }
  const lower::Tensor& y = g.tensors[g.outputs[0]];
  if (y.type != lower::DataType::F16 || y.dims != out || y.layout != out_layout) return refused();
  return {};
}

}  // namespace

// --- Artifact key ---

std::string drba_fused_artifact_key(const DrbaFusedKey& key) {
  std::string artifacts;
  for (std::size_t i = 0; i < key.artifacts.size(); ++i) artifacts += (i == 0 ? "" : "|") + key.artifacts[i];
  return std::format("drba-fused-vk:{}x{}:{}:{}", key.height, key.width,
                     key.glue_conv ? "colle-conv" : "parties", artifacts);
}

std::optional<DrbaFusedKey> drba_fused_artifact_key_parse(std::string_view text) {
  constexpr std::string_view kPrefix = "drba-fused-vk:";
  if (!text.starts_with(kPrefix)) return std::nullopt;
  text.remove_prefix(kPrefix.size());
  std::array<std::string_view, 2> head;
  for (std::string_view& field : head) {
    const std::size_t colon = text.find(':');
    if (colon == std::string_view::npos) return std::nullopt;
    field = text.substr(0, colon);
    text.remove_prefix(colon + 1);
  }
  DrbaFusedKey key;
  const auto x = head[0].find('x');
  if (x == std::string_view::npos) return std::nullopt;
  const auto h = parse_int(head[0].substr(0, x));
  const auto w = parse_int(head[0].substr(x + 1));
  if (!h || !w) return std::nullopt;
  key.height = *h;
  key.width = *w;
  if (head[1] != "colle-conv" && head[1] != "parties") return std::nullopt;
  key.glue_conv = head[1] == "colle-conv";
  if (!kernels::drba_fused_size_valid(key.height, key.width)) return std::nullopt;
  // The paths come last: they can carry ":" (Windows).
  for (const std::string_view path : core::split(text, '|')) key.artifacts.emplace_back(path);
  if (key.artifacts.size() != 2 * kDrbaFusedBlocks + (key.glue_conv ? 0U : 1U)) return std::nullopt;
  return key;
}

// --- Glues ---

Done record_drba_fused_glue(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                            int full_height, int full_width, bool skip_fixed, const BufferView& y,
                            const BufferView& pair01, const DrbaKept& kept, const BufferView& x_fixed,
                            const BufferView& x_time) {
  const GluePush push{u32(height),     u32(width),           u32(full_height),
                      u32(full_width), skip_fixed ? 1U : 0U, kept.first};
  const std::array buffers{y, pair01, kept.planes, x_fixed, x_time};
  return detail::run(pipelines, recorder, "drba_fused_glue", Precision::F16, {}, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(width)), detail::groups_for(u32(height)), 1});
}

std::expected<RifeMatrixWeights, Refusal> drba_glue_conv_matrix(const net::ConvHead& head) {
  constexpr std::size_t kTaps = 9;
  constexpr int kOut = 48;
  constexpr std::size_t kK = 112;  // the 109 channels of X_2, padded with zero weights
  const int ci = head.in_channels;
  const int co = head.out_channels;
  if (ci != kernels::kDrbaFusedNextChannels || co != kOut ||
      head.weights.size() != static_cast<std::size_t>(co) * static_cast<std::size_t>(ci) * kTaps ||
      head.bias.size() != static_cast<std::size_t>(co))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused DistilDRBA: head {} → {} outside the glue by matrices", ci, co));
  return glue_conv_matrix(head, kK);
}

Done record_drba_fused_glue_conv_matrix(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                        int full_height, int full_width, bool cold, const BufferView& y,
                                        const BufferView& pair01, const DrbaKept& kept,
                                        const BufferView& cache, const BufferView& head,
                                        const BufferView& weights, const BufferView& bias,
                                        std::uint32_t subgroup_size) {
  const GlueConvPush push{
      u32(height), u32(width), u32(full_height), u32(full_width), u32(drba_glue_conv_cache_width(width / 2)),
      kept.first};
  const std::array buffers{y, pair01, kept.planes, cache, head, weights, bias};
  const std::array constants{cold ? 1U : 0U};
  // One tile of 16 × 4 outputs of the head per group of 128 invocations (drba_fused_glue_conv_matrix.comp).
  return detail::run(pipelines, recorder, "drba_fused_glue_conv_matrix", Precision::F16, constants, buffers,
                     {}, detail::bytes_of(push),
                     {detail::groups_for(u32(width / 2), 16), detail::groups_for(u32(height / 2), 4), 1},
                     DispatchOrder::AfterPrevious, subgroup_size);
}

// --- Tail of block 2 ---

Done record_drba_fused_project_matrix(PipelineCache& pipelines, Recorder& recorder, int f_height, int f_width,
                                      int channels, const BufferView& feature, const BufferView& y,
                                      const BufferView& weights, const BufferView& bias,
                                      std::uint32_t subgroup_size) {
  const ProjectPush push{u32(f_height), u32(f_width)};
  const std::array buffers{feature, y, weights, bias};
  const std::array constants{u32(channels)};
  // One tile of 16 × 4 points of F per group of 128 invocations (drba_fused_project_matrix.comp).
  return detail::run(pipelines, recorder, "drba_fused_project_matrix", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(f_width), 16), detail::groups_for(u32(f_height), 4), 1},
                     DispatchOrder::AfterPrevious, subgroup_size);
}

// --- Creation ---

namespace {

// The pieces of block k: its remainder, and the fixed part of its head (except a head computed by the glue).
// heads[k] receives the output of the fixed part (nothing without it). With the matrix glue, block 2 stops at
// F, the input of its tail (tail_channels channels in Nhwc16).
Done expect_block(const DrbaFusedKey& key, std::span<const std::unique_ptr<VulkanEngine>> pieces, int k,
                  std::span<lower::Dims, kDrbaFusedBlocks> heads, int glue_conv_channels, int tail_channels) {
  const auto i = static_cast<std::size_t>(k);
  const int h = key.height;
  const int w = key.width;
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, h, w);
  const kernels::DrbaFusedDims y = kernels::drba_fused_y(k, h, w);
  // The last block only writes the channels that the end reads (kDrbaFusedReadChannels), at the start of Y_2.
  const int out = k == kDrbaFusedBlocks - 1 ? kernels::kDrbaFusedReadChannels : y.channels;
  if (key.glue_conv && k == kDrbaFusedBlocks - 1)
    return expect(*pieces[i + 1], "block 2 without its head or tail",
                  std::array{lower::Dims{1, glue_conv_channels, x.height / 2, x.width / 2}},
                  {1, tail_channels, y.height / 2, y.width / 2}, lower::Layout::Nhwc16);
  const lower::Graph& fixed = pieces[i + 1 + kDrbaFusedBlocks]->net().graph();
  if (fixed.outputs.size() != 1)
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: fixed part without one output");
  heads[i] = fixed.tensors[fixed.outputs[0]].dims;
  if (auto ok = expect(*pieces[i + 1 + kDrbaFusedBlocks], std::format("fixed head of block {}", k),
                       std::array{lower::Dims{1, kDrbaFusedFixedChannels, x.height, x.width}}, heads[i]);
      !ok)
    return ok;
  // The remainder of blocks 1 and 2 reads its 61 channels at stride 64, padding included (net/head_split.h,
  // padded).
  const auto rest = k > 0 ? static_cast<std::int64_t>(kXTimePitch) : x.channels - kDrbaFusedFixedChannels;
  return expect(*pieces[i + 1], std::format("block {}", k),
                std::array{lower::Dims{1, rest, x.height, x.width}, heads[i]}, {1, out, y.height, y.width});
}

// The pieces against the split: their number, the encoder, then each block; with the matrix glue, the head
// and the tail of block 2. heads, as for expect_block.
Done expect_pieces(const DrbaFusedKey& key, std::span<const std::unique_ptr<VulkanEngine>> pieces,
                   const std::optional<net::ConvHead>& head, const std::optional<net::ConvTail>& tail,
                   std::uint32_t subgroup, std::span<lower::Dims, kDrbaFusedBlocks> heads) {
  if (pieces.size() != 2 * kDrbaFusedBlocks + (key.glue_conv ? 0U : 1U))
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: wrong number of pieces");
  if (key.glue_conv && (!head || !tail || subgroup == 0))
    return refuse(RefusalCode::InputMismatch,
                  "fused DistilDRBA: head or tail of block 2 for the matrices missing");
  const int eh = key.height / kDrbaFusedReduce;
  const int ew = key.width / kDrbaFusedReduce;
  if (auto ok = expect(*pieces[0], "encoder", std::array{lower::Dims{1, 3, eh, ew}},
                       {1, kDrbaFusedEncodeChannels, eh, ew});
      !ok)
    return ok;
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    if (auto ok =
            expect_block(key, pieces, k, heads, head ? head->out_channels : 0, tail ? tail->in_channels : 0);
        !ok)
      return ok;
  }
  return {};
}

}  // namespace

std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> DrbaFusedEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DrbaFusedKey& key,
    std::vector<std::unique_ptr<VulkanEngine>> pieces, const std::optional<net::ConvHead>& head,
    const std::optional<net::ConvTail>& tail, std::uint32_t subgroup) {
  if (!kernels::drba_fused_size_valid(key.height, key.width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused DistilDRBA: {}×{} outside the split", key.width, key.height));
  std::array<lower::Dims, kDrbaFusedBlocks> heads;
  if (auto ok = expect_pieces(key, pieces, head, tail, subgroup, heads); !ok)
    return std::unexpected(ok.error());
  const int h = key.height;
  const int w = key.width;
  std::unique_ptr<DrbaFusedEngine> engine(new DrbaFusedEngine(context, memory, pipelines));
  engine->pieces_ = std::move(pieces);
  engine->height_ = h;
  engine->width_ = w;
  engine->layout_ = kernels::drba_fused_layout(h, w);
  auto scratch = Buffer::create(context, memory, engine->layout_.bytes, MemoryUse::Device);
  if (!scratch) return std::unexpected(std::move(scratch.error()));
  engine->scratch_.emplace(std::move(*scratch));
  const auto allocate = [&](std::optional<Buffer>& into, VkDeviceSize bytes) -> std::expected<void, Refusal> {
    auto made = Buffer::create(context, memory, bytes, MemoryUse::Device);
    if (!made) return std::unexpected(std::move(made.error()));
    into.emplace(std::move(*made));
    return {};
  };
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    if (key.glue_conv && k == kDrbaFusedBlocks - 1) break;  // neither fixed part nor X_2 written
    if (auto ok = allocate(engine->head_[i], lower::element_count(heads[i]) * kHalf); !ok)
      return std::unexpected(ok.error());
    const lower::Graph& rest = engine->pieces_[i + 1]->net().graph();
    const lower::Graph& fixed = engine->pieces_[i + 1 + kDrbaFusedBlocks]->net().graph();
    // Block 0 reads the planes of X_0, the others what their glue writes, in Nhwc16.
    const lower::Layout wanted = k == 0 ? lower::Layout::Nchw : lower::Layout::Nhwc16;
    if (rest.tensors[rest.inputs[0]].layout != wanted || fixed.tensors[fixed.inputs[0]].layout != wanted)
      return refuse(RefusalCode::InputMismatch,
                    std::format("fused DistilDRBA: head of block {} in another layout", k));
    if (k == 0) continue;
    const VkDeviceSize bytes = pixels(kernels::drba_fused_x(k, h, w)) * kHalf;
    if (auto ok = allocate(engine->x_fixed_[i], kXFixedPitch * bytes); !ok)
      return std::unexpected(ok.error());
    if (auto ok = allocate(engine->x_time_[i], kXTimePitch * bytes); !ok) return std::unexpected(ok.error());
  }
  if (key.glue_conv && head && tail) {  // both present: expect_pieces checked it
    if (auto ok = engine->take_glue_conv(*head, subgroup); !ok) return std::unexpected(ok.error());
    if (auto ok = engine->take_projection(*tail); !ok) return std::unexpected(ok.error());
  }
  // The first frame would ask the driver for the pipelines of its glues one after the other.
  pipelines.rehearse([&] {
    if (auto recorder = Recorder::begin(context, memory)) std::ignore = engine->record_all(*recorder);
  });
  return engine;
}

Done DrbaFusedEngine::take_projection(const net::ConvTail& tail) {
  if (tail.in_channels % 16 != 0)
    return refuse(
        RefusalCode::ShapeInvalid,
        std::format("fused DistilDRBA: tail of {} channels outside the projection", tail.in_channels));
  auto matrix = rife_fused_tail_matrix(tail);
  if (!matrix) return std::unexpected(matrix.error());
  auto params = upload_matrix(context_, memory_, *matrix, project_bias_offset_);
  if (!params) return std::unexpected(std::move(params.error()));
  project_params_.emplace(std::move(*params));
  const kernels::DrbaFusedDims y = kernels::drba_fused_y(kDrbaFusedBlocks - 1, height_, width_);
  const auto bytes = static_cast<VkDeviceSize>(tail.in_channels) * static_cast<VkDeviceSize>(y.height / 2) *
                     static_cast<VkDeviceSize>(y.width / 2) * kHalf;
  auto made = Buffer::create(context_, memory_, bytes, MemoryUse::Device);
  if (!made) return std::unexpected(std::move(made.error()));
  feature_.emplace(std::move(*made));
  feature_channels_ = tail.in_channels;
  return {};
}

Done DrbaFusedEngine::take_glue_conv(const net::ConvHead& head, std::uint32_t subgroup) {
  auto matrix = drba_glue_conv_matrix(head);
  if (!matrix) return std::unexpected(matrix.error());
  auto params = upload_matrix(context_, memory_, *matrix, conv_bias_offset_);
  if (!params) return std::unexpected(std::move(params.error()));
  conv_params_.emplace(std::move(*params));
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(kDrbaFusedBlocks - 1, height_, width_);
  const auto rows = static_cast<VkDeviceSize>(x.height / 2);
  const auto channels = static_cast<VkDeviceSize>(head.out_channels);
  const auto cache_bytes =
      rows * static_cast<VkDeviceSize>(drba_glue_conv_cache_width(x.width / 2)) * channels * sizeof(float);
  for (auto [into, bytes] :
       {std::pair{&conv_cache_, cache_bytes},
        std::pair{&conv_out_, rows * static_cast<VkDeviceSize>(x.width / 2) * channels * kHalf}}) {
    auto made = Buffer::create(context_, memory_, bytes, MemoryUse::Device);
    if (!made) return std::unexpected(std::move(made.error()));
    into->emplace(std::move(*made));
  }
  glue_conv_ = true;
  subgroup_ = subgroup;
  return {};
}

DrbaFusedEngine::~DrbaFusedEngine() = default;

BufferView DrbaFusedEngine::scratch(std::size_t offset, std::int64_t elements) const {
  if (!scratch_) return {};  // set by create(), always there
  return {
      .buffer = scratch_->handle(), .offset = offset, .size = static_cast<VkDeviceSize>(elements) * kHalf};
}

BufferView DrbaFusedEngine::x_view(int k) const {
  return scratch(layout_.x[static_cast<std::size_t>(k)],
                 kernels::drba_fused_stored(k, height_, width_).elements());
}

BufferView DrbaFusedEngine::y_view(int k) const {
  return scratch(layout_.y[static_cast<std::size_t>(k)],
                 kernels::drba_fused_y(k, height_, width_).elements());
}

namespace {

BufferView whole(const std::optional<Buffer>& buffer) {
  if (!buffer) return {};
  return {.buffer = buffer->handle(), .offset = 0, .size = buffer->size()};
}

Done submit_net(BackendQueue& queue, VulkanEngine& piece, std::span<const BufferView> ins,
                const BufferView& out) {
  const std::array outs{out};
  auto recording = piece.net().recording(ins, outs);
  if (!recording) return std::unexpected(recording.error());
  return queue.submit(**recording);
}

}  // namespace

BufferView DrbaFusedEngine::fixed_view(int k) const {
  const auto i = static_cast<std::size_t>(k);
  if (x_fixed_[i]) return whole(x_fixed_[i]);
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, height_, width_);
  return scratch(layout_.x[i], std::int64_t{kDrbaFusedFixedChannels} * x.height * x.width);
}

BufferView DrbaFusedEngine::time_view(int k) const {
  const auto i = static_cast<std::size_t>(k);
  if (x_time_[i]) return whole(x_time_[i]);
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, height_, width_);
  const std::int64_t plane = std::int64_t{x.height} * x.width;
  return scratch(layout_.x[i] + static_cast<std::size_t>(kDrbaFusedFixedChannels * plane) * kHalf,
                 (x.channels - kDrbaFusedFixedChannels) * plane);
}

// --- Recordings ---

Done DrbaFusedEngine::record_pre(Recorder& recorder, std::span<const BufferView, 2> io,
                                 const Ring::Pass& pass) const {
  const unsigned from = ring_.from(pass);
  const auto pixels_of = [&](int k) { return pixels(kernels::drba_fused_x(k, height_, width_)); };
  // The images of X_1 and X_2 that the call encodes, the three of X_0, then its instant.
  std::uint64_t elements = pixels_of(0);
  if (from < kDrbaFusedImages)
    elements += std::uint64_t{3} * (kDrbaFusedImages - from) * (pixels_of(1) + pixels_of(2)) +
                std::uint64_t{kernels::kDrbaFusedImagePlanes} * pixels_of(0);
  PrePush push{u32(height_), u32(width_), 0, from, pass.first};
  const auto groups = linear_groups(elements, push.groups_x);
  const std::array buffers{io[0], io[1], x_view(0), x_view(1), x_view(2)};
  return detail::run(pipelines_, recorder, "drba_fused_pre", Precision::F16, {}, buffers, {},
                     detail::bytes_of(push), groups);
}

Done DrbaFusedEngine::record_post(Recorder& recorder, const Ring::Pass& pass) const {
  const unsigned from = ring_.from(pass);
  PostPush push{u32(height_ / kDrbaFusedReduce), u32(width_ / kDrbaFusedReduce), 0, from, pass.first};
  const std::uint64_t elements =
      std::uint64_t{kDrbaFusedEncodeChannels} *
      ((kDrbaFusedImages - from) * pixels(kernels::drba_fused_x(1, height_, width_)) +
       kDrbaFusedImages * pixels(kernels::drba_fused_x(0, height_, width_)));
  const auto groups = linear_groups(elements, push.groups_x);
  const std::array buffers{x_view(2), x_view(1), x_view(0)};
  return detail::run(pipelines_, recorder, "drba_fused_post", Precision::F16, {}, buffers, {},
                     detail::bytes_of(push), groups);
}

Done DrbaFusedEngine::record_glue(Recorder& recorder, const BufferView& pair01, const Ring::Pass& pass,
                                  int k) const {
  const DrbaKept kept{.planes = x_view(k), .first = pass.first};
  const bool same_images = pass.encode == Ring::Encode::kNone;
  if (glue_conv_ && k == kDrbaFusedBlocks - 1) return record_glue_conv(recorder, pair01, kept, !same_images);
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, height_, width_);
  return record_drba_fused_glue(pipelines_, recorder, x.height, x.width, height_, width_, same_images,
                                y_view(k - 1), pair01, kept, fixed_view(k), time_view(k));
}

Done DrbaFusedEngine::record_glue_conv(Recorder& recorder, const BufferView& pair01, const DrbaKept& kept,
                                       bool cold) const {
  const kernels::DrbaFusedDims dims = kernels::drba_fused_x(kDrbaFusedBlocks - 1, height_, width_);
  if (!conv_params_) return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: glue without its weights");
  const Buffer& params = *conv_params_;
  auto weights = params.view(0, conv_bias_offset_);
  if (!weights) return std::unexpected(weights.error());
  auto bias = params.view(conv_bias_offset_, params.size() - conv_bias_offset_);
  if (!bias) return std::unexpected(bias.error());
  return record_drba_fused_glue_conv_matrix(pipelines_, recorder, dims.height, dims.width, height_, width_,
                                            cold, y_view(kDrbaFusedBlocks - 2), pair01, kept,
                                            whole(conv_cache_), whole(conv_out_), *weights, *bias, subgroup_);
}

Done DrbaFusedEngine::record_projection(Recorder& recorder) const {
  const kernels::DrbaFusedDims dims = kernels::drba_fused_y(kDrbaFusedBlocks - 1, height_, width_);
  if (!project_params_)
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: projection without its weights");
  const Buffer& params = *project_params_;
  auto weights = params.view(0, project_bias_offset_);
  if (!weights) return std::unexpected(weights.error());
  auto bias = params.view(project_bias_offset_, params.size() - project_bias_offset_);
  if (!bias) return std::unexpected(bias.error());
  return record_drba_fused_project_matrix(pipelines_, recorder, dims.height / 2, dims.width / 2,
                                          feature_channels_, whole(feature_), y_view(kDrbaFusedBlocks - 1),
                                          *weights, *bias, subgroup_);
}

Done DrbaFusedEngine::record_finish(Recorder& recorder, std::span<const BufferView, 4> io,
                                    bool motion) const {
  // The tail of block 2 through the projection, before the end that reads Y_2.
  if (glue_conv_) {
    if (auto done = record_projection(recorder); !done) return done;
  }
  const FinishPush push{u32(height_), u32(width_)};
  const std::array buffers{y_view(kDrbaFusedBlocks - 1), io[0], io[1], io[2], motion ? io[3] : io[2]};
  const std::array constants{motion ? 1U : 0U};
  return detail::run(pipelines_, recorder, "drba_fused_finish", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(width_)), detail::groups_for(u32(height_)), 1});
}

Done DrbaFusedEngine::record_all(Recorder& recorder) const {
  const std::array<BufferView, 4> io{};
  const Ring::Pass cold;
  if (auto ok = record_pre(recorder, std::span(io).first<2>(), cold); !ok) return ok;
  if (auto ok = record_post(recorder, cold); !ok) return ok;
  for (const Ring::Encode encode : {Ring::Encode::kAll, Ring::Encode::kNone})
    for (int k = 1; k < kDrbaFusedBlocks; ++k)
      if (auto ok = record_glue(recorder, {}, {.encode = encode}, k); !ok) return ok;
  return record_finish(recorder, io, true);  // the motion, which the player takes
}

// --- Queuing ---

Done DrbaFusedEngine::submit_images(BackendQueue& queue, Start& start, const Ring::Pass& pass) {
  if (auto ok = submit_step(queue, step_of(start.steps[0], pass), context_, memory_,
                            [&](Recorder& r) { return record_pre(r, start.io, pass); });
      !ok)
    return ok;
  if (pass.encode == Ring::Encode::kNone) return {};
  for (unsigned image = ring_.from(pass); image < kDrbaFusedImages; ++image) {
    const auto [planes, encoding] =
        encoder_views(x_view(2), ring_.slot(pass, image), pixels(kernels::drba_fused_x(2, height_, width_)));
    if (auto ok = submit_net(queue, *pieces_[0], std::array{planes}, encoding); !ok) return ok;
  }
  return submit_step(queue, step_of(posts_, pass), context_, memory_,
                     [&](Recorder& r) { return record_post(r, pass); });
}

Done DrbaFusedEngine::submit_block(BackendQueue& queue, Start& start, const Ring::Pass& pass, int k) {
  const auto i = static_cast<std::size_t>(k);
  if (k > 0) {
    if (auto ok = submit_step(queue, step_of(start.steps[i], pass), context_, memory_,
                              [&](Recorder& r) { return record_glue(r, start.io[0], pass, k); });
        !ok)
      return ok;
  }
  // The head computed by the glue; the piece stops at F, which the projection reads (with the end).
  if (glue_conv_ && k == kDrbaFusedBlocks - 1)
    return submit_net(queue, *pieces_[i + 1], std::array{whole(conv_out_)}, whole(feature_));
  // The fixed part of the head, once per trio; then the remainder, which takes it as a residual.
  const BufferView head = whole(head_[i]);
  if (pass.encode != Ring::Encode::kNone) {
    if (auto ok = submit_net(queue, *pieces_[i + 1 + kDrbaFusedBlocks], std::array{fixed_view(k)}, head); !ok)
      return ok;
  }
  return submit_net(queue, *pieces_[i + 1], std::array{time_view(k), head}, y_view(k));
}

Done DrbaFusedEngine::submit_chain(BackendQueue& queue, std::span<const BufferView, 4> io, bool motion) {
  starts_.forget_destroyed(retired_);
  ends_.forget_destroyed(retired_);
  // An input of the last call destroyed since: its handle may designate other images, everything is encoded
  // again.
  if (const auto* last = ring_.last();
      last != nullptr && std::ranges::any_of(*last, [&](const BufferView& v) { return starts_.gone(v); }))
    ring_.forget();
  const std::array inputs{io[0], io[1]};
  const Ring::Pass pass = ring_.next(inputs);
  Start& start = starts_.of(inputs, retired_);
  if (auto ok = submit_images(queue, start, pass); !ok) return ok;
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    if (auto ok = submit_block(queue, start, pass, k); !ok) return ok;
  }
  End& end = ends_.of({io[0], io[1], io[2], io[3]}, retired_);
  return submit_step(queue, end.step, context_, memory_,
                     [&](Recorder& r) { return record_finish(r, end.io, motion); });
}

std::expected<void, Refusal> DrbaFusedEngine::enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs) {
  const auto view_of = [&](const Tensor& t, int planes,
                           std::string_view what) -> std::expected<BufferView, Refusal> {
    const Shape want{.dims = {1, planes, height_, width_}};
    if (t.type != TensorType::F16 || !(t.shape == want) || t.handle == 0)
      return refuse(RefusalCode::InputMismatch, std::format("fused DistilDRBA: {} FP16 1×{}×{}×{} expected",
                                                            what, planes, height_, width_));
    return BufferView{.buffer = detail::to_buffer(t.handle),
                      .offset = t.offset,
                      .size = static_cast<VkDeviceSize>(std::int64_t{planes} * height_ * width_) * kHalf};
  };
  const auto call = [&]() -> Done {
    if (inputs.size() != 2 || (outputs.size() != 1 && outputs.size() != 2))
      return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: 2 inputs and 1 or 2 outputs expected");
    const bool motion = outputs.size() == 2;
    std::array<BufferView, 4> io{};
    const std::array<std::expected<BufferView, Refusal>, 4> views{
        view_of(inputs[0], kDrbaFusedInputPlanes, "pair01"),
        view_of(inputs[1], kDrbaFusedInputPlanes, "pair12"),
        view_of(outputs[0], motion ? 4 : 3, motion ? "flow" : "output"),
        motion ? view_of(outputs[1], 1, "mask") : std::expected<BufferView, Refusal>(BufferView{})};
    for (std::size_t i = 0; i < views.size(); ++i) {
      if (!views[i]) return std::unexpected(views[i].error());
      io[i] = *views[i];
    }
    return submit_chain(queue, io, motion);
  };
  auto done = call();
  // Refused, before or within the chain: its announcement was for this call, and the slots may hold half of
  // it.
  if (!done) ring_.forget();
  return done;
}

}  // namespace kirari::gpu::vk
