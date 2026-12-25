#include "gpu/vulkan/backend/nets/drba/fused_engine.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <tuple>
#include <utility>

#include "core/charconv.h"
#include "core/text.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/rife_fused.h"
#include "lower/graph.h"

namespace kirari::gpu::vk {
namespace {

using kernels::fused_align;
using kernels::kDrbaFusedBlocks;
using kernels::kDrbaFusedEncodeChannels;
using kernels::kDrbaFusedFixedChannels;
using kernels::kDrbaFusedImages;
using kernels::kDrbaFusedInputPlanes;
using kernels::kDrbaFusedReadChannels;
using kernels::kDrbaFusedReduce;

constexpr VkDeviceSize kHalf = 2;
constexpr int kLast = kDrbaFusedBlocks - 1;
// The images that a glue samples: three images with their encodings, and a table.
constexpr std::size_t kGlueImages = 19;

// The kernels' push constants, in the order of their GLSL blocks.
struct SizePush {
  std::uint32_t height, width;
};
struct GluePush {
  std::uint32_t height, width, instant;
};

using core::parse_int;

std::uint32_t u32(int v) {
  return static_cast<std::uint32_t>(v);
}

// X_k and where the instant is: the start of the last plane of pair01.
GluePush glue_push(const DrbaTextures& textures, int k) {
  const int reduce = kernels::drba_fused_reduce(k);
  return {u32(textures.height() / reduce), u32(textures.width() / reduce),
          u32(kDrbaFusedInputPlanes - 1) * u32(textures.height()) * u32(textures.width())};
}

// What the glue of block k ≥ 1 samples, image 0 in slot first (drba_fused_glue.glsl).
std::array<VkImageView, kGlueImages> glue_images(const DrbaTextures& textures, int k, unsigned first) {
  std::array<VkImageView, kGlueImages> views{};
  const auto at = std::ranges::copy(textures.images(k, first), views.begin()).out;
  std::ranges::copy(textures.found(k - 1), at);
  return views;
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
  return std::format("drba-fused-vk:{}x{}:{}:{}", key.height, key.width, key.matrices ? "matrices" : "pieces",
                     artifacts);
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
  if (head[1] != "matrices" && head[1] != "pieces") return std::nullopt;
  key.matrices = head[1] == "matrices";
  if (!kernels::drba_fused_size_valid(key.height, key.width)) return std::nullopt;
  // The paths come last: they can carry ":" (Windows).
  for (const std::string_view path : core::split(text, '|')) key.artifacts.emplace_back(path);
  if (key.artifacts.size() != 2 * kDrbaFusedBlocks + (key.matrices ? 0U : 1U)) return std::nullopt;
  return key;
}

// --- The glue kernels ---

Done record_drba_fused_reduce(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                              unsigned slot, const BufferView& image, const BufferView& reduced) {
  const SizePush push{u32(textures.height()), u32(textures.width())};
  const std::array buffers{image, reduced};
  const auto stored = textures.stored_colors(slot);
  // One invocation per point of the eighth.
  return detail::run_textured(pipelines, recorder, "drba_fused_reduce", Precision::F16, {}, buffers,
                              {.key = textures.key(), .stored = stored, .sampled = {}},
                              detail::bytes_of(push),
                              {detail::groups_for(push.width / 8), detail::groups_for(push.height / 8), 1});
}

Done record_drba_fused_pack(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                            unsigned slot, const BufferView& encoding) {
  const SizePush push{u32(textures.height() / kDrbaFusedReduce), u32(textures.width() / kDrbaFusedReduce)};
  const auto stored = textures.stored_encoding(slot);
  return detail::run_textured(pipelines, recorder, "drba_fused_pack", Precision::F16, {},
                              std::array{encoding}, {.key = textures.key(), .stored = stored, .sampled = {}},
                              detail::bytes_of(push),
                              {detail::groups_for(push.width / 2), detail::groups_for(push.height / 2), 1});
}

Done record_drba_fused_entry(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                             unsigned first, bool cold, std::span<const BufferView, 2> pairs,
                             const DrbaInput& x) {
  const SizePush push{u32(textures.height()), u32(textures.width())};
  const std::array buffers{pairs[0], pairs[1], x.fixed, x.moving};
  const std::array constants{cold ? 1U : 0U};
  const auto sampled = textures.images(kLast, first);  // the encodings at a quarter
  const std::uint32_t reduce = u32(kernels::drba_fused_reduce(0));
  return detail::run_textured(
      pipelines, recorder, "drba_fused_entry", Precision::F16, constants, buffers,
      {.key = textures.key(), .stored = {}, .sampled = sampled}, detail::bytes_of(push),
      {detail::groups_for(push.width / reduce), detail::groups_for(push.height / reduce), 1});
}

Done record_drba_fused_glue(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures, int k,
                            unsigned first, bool cold, const BufferView& pair01, const DrbaInput& x) {
  const GluePush push = glue_push(textures, k);
  const std::array buffers{pair01, x.fixed, x.moving};
  const std::array constants{cold ? 1U : 0U};
  const auto sampled = glue_images(textures, k, first);
  return detail::run_textured(pipelines, recorder, "drba_fused_glue", Precision::F16, constants, buffers,
                              {.key = textures.key(), .stored = {}, .sampled = sampled},
                              detail::bytes_of(push),
                              {detail::groups_for(push.width), detail::groups_for(push.height), 1});
}

std::expected<KernelWeights, Refusal> drba_glue_conv_matrix(const net::ConvHead& head) {
  constexpr std::ptrdiff_t kTaps = 9;
  constexpr std::ptrdiff_t kOut = 48;
  constexpr std::ptrdiff_t kK = 112;  // the 109 channels of X_2, padded with zero weights
  const int ci = head.in_channels;
  const int co = head.out_channels;
  if (ci != kernels::kDrbaFusedNextChannels || co != kOut ||
      head.weights.size() != static_cast<std::size_t>(kTaps * co * ci) ||
      head.bias.size() != static_cast<std::size_t>(co))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused DistilDRBA: head {} → {} outside the glue by matrices", ci, co));
  const KernelWeights planes = glue_conv_matrix(head, kK);
  // The channels of X_2 in the order in which the glue makes them, slice by slice
  // (drba_fused_glue_conv_matrix.comp): runs of kCount channels from kFrom.
  constexpr std::array<std::ptrdiff_t, 11> kFrom{9, 25, 0, 41, 63, 79, 57, 95, 105, 48, 109};
  constexpr std::array<std::ptrdiff_t, 11> kCount{16, 16, 9, 7, 16, 16, 6, 10, 4, 9, 3};
  KernelWeights out{.weights = {}, .bias = planes.bias};
  out.weights.reserve(planes.weights.size());
  for (std::ptrdiff_t tap = 0; tap < kTaps; ++tap) {
    const auto rows = planes.weights.begin() + tap * kK * kOut;
    for (std::size_t r = 0; r < kFrom.size(); ++r)
      out.weights.insert(out.weights.end(), rows + kFrom[r] * kOut, rows + (kFrom[r] + kCount[r]) * kOut);
  }
  return out;
}

Done record_drba_fused_glue_conv_matrix(PipelineCache& pipelines, Recorder& recorder,
                                        const DrbaTextures& textures, unsigned first, bool cold,
                                        const BufferView& pair01, const BufferView& cache,
                                        const TakenWeights& weights, const BufferView& head,
                                        std::uint32_t subgroup_size) {
  const GluePush push = glue_push(textures, kLast);
  const std::array buffers{pair01, cache, head, weights.weights(), weights.bias()};
  const std::array constants{cold ? 1U : 0U};
  const auto sampled = glue_images(textures, kLast, first);
  // One tile of 16 × 7 outputs of the head per group of 256 invocations.
  return detail::run_textured(
      pipelines, recorder, "drba_fused_glue_conv_matrix", Precision::F16, constants, buffers,
      {.key = textures.key(), .stored = {}, .sampled = sampled}, detail::bytes_of(push),
      {detail::groups_for(push.width / 2, 16), detail::groups_for(push.height / 2, 7), 1},
      DispatchOrder::AfterPrevious, subgroup_size);
}

Done record_drba_fused_project_matrix(PipelineCache& pipelines, Recorder& recorder, int f_height, int f_width,
                                      const BufferView& feature, const TakenWeights& tail,
                                      const BufferView& y, std::uint32_t subgroup_size) {
  const SizePush push{u32(f_height), u32(f_width)};
  const std::array buffers{feature, y, tail.weights(), tail.bias()};
  const std::array constants{u32(tail.channels)};
  // One tile of 16 × 4 points of F per group of 128 invocations (drba_fused_project_matrix.comp).
  return detail::run(pipelines, recorder, "drba_fused_project_matrix", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(u32(f_width), 16), detail::groups_for(u32(f_height), 4), 1},
                     DispatchOrder::AfterPrevious, subgroup_size);
}

// --- Creation ---

namespace {

// The pieces of block k: its remainder, and the fixed part of its head (except a head computed by the glue).
// heads[k] receives the output of the fixed part (nothing without it). head, tails: with the matrices, the
// first Conv of block 2 and the final ConvTranspose of each block, that the pieces leave.
Done expect_block(const DrbaFusedKey& key, std::span<const std::unique_ptr<VulkanEngine>> pieces, int k,
                  std::span<lower::Dims, kDrbaFusedBlocks> heads, const std::optional<net::ConvHead>& head,
                  std::span<const net::ConvTail> tails) {
  const auto i = static_cast<std::size_t>(k);
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, key.height, key.width);
  const kernels::DrbaFusedDims y = kernels::drba_fused_y(k, key.height, key.width);
  // The remainder stops at F, the input of the final ConvTranspose (at half of Y), when another kernel
  // computes it. Otherwise at Y: by phase, or for the last block the channels that the end reads.
  lower::Dims out{1, 4 * kRifeYHalves, y.height / 2, y.width / 2};
  lower::Layout out_layout = lower::Layout::Nhwc16;
  if (key.matrices) {
    out[1] = tails[i].in_channels;
  } else if (k == kLast) {
    out = {1, kDrbaFusedReadChannels, y.height, y.width};
    out_layout = lower::Layout::Nchw;
  }
  if (key.matrices && head && k == kLast)  // there: expect_pieces checked it
    return expect(*pieces[i + 1], "block 2 without its head",
                  std::array{lower::Dims{1, head->out_channels, x.height / 2, x.width / 2}}, out, out_layout);
  VulkanEngine& fixed_part = *pieces[i + 1 + kDrbaFusedBlocks];
  const lower::Graph& fixed = fixed_part.net().graph();
  if (fixed.outputs.size() != 1)
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: fixed part without one output");
  heads[i] = fixed.tensors[fixed.outputs[0]].dims;
  if (auto ok = expect(fixed_part, std::format("fixed head of block {}", k),
                       std::array{lower::Dims{1, kDrbaFusedFixedChannels, x.height, x.width}}, heads[i]);
      !ok)
    return ok;
  VulkanEngine& rest = *pieces[i + 1];
  if (auto ok = expect(rest, std::format("block {}", k),
                       std::array{lower::Dims{1, drba_moving_channels(k), x.height, x.width}, heads[i]}, out,
                       out_layout);
      !ok)
    return ok;
  // Block 0 reads the planes of X_0, the others what their glue writes, in Nhwc16.
  const lower::Layout wanted = k == 0 ? lower::Layout::Nchw : lower::Layout::Nhwc16;
  for (VulkanEngine* piece : {&fixed_part, &rest}) {
    const lower::Graph& g = piece->net().graph();
    if (g.tensors[g.inputs[0]].layout != wanted)
      return refuse(RefusalCode::InputMismatch,
                    std::format("fused DistilDRBA: head of block {} in another layout", k));
  }
  return {};
}

// The images of a kernel, more than Vulkan guarantees: known here, not at the first frame.
Done expect_images(const DeviceCaps& caps) {
  constexpr std::size_t kStored = 2 * kDrbaEncodingTexels;  // drba_fused_pack
  if (caps.max_sampled_images >= kGlueImages && caps.max_stored_images >= kStored) return {};
  return refuse(
      RefusalCode::FeatureUnavailable,
      std::format("fused DistilDRBA: {} sampled and {} stored images in a kernel, {} and {} allowed",
                  kGlueImages, kStored, caps.max_sampled_images, caps.max_stored_images));
}

// The pieces against the split: their number, the encoder, then each block. heads, as for expect_block.
Done expect_pieces(const DrbaFusedKey& key, std::span<const std::unique_ptr<VulkanEngine>> pieces,
                   const std::optional<net::ConvHead>& head, std::span<const net::ConvTail> tails,
                   std::uint32_t subgroup, std::span<lower::Dims, kDrbaFusedBlocks> heads) {
  if (pieces.size() != 2 * kDrbaFusedBlocks + (key.matrices ? 0U : 1U))
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: wrong number of pieces");
  if (key.matrices && (!head || tails.size() != kDrbaFusedBlocks || subgroup == 0))
    return refuse(RefusalCode::InputMismatch,
                  "fused DistilDRBA: ends of the blocks for the matrices missing");
  const int eh = key.height / kDrbaFusedReduce;
  const int ew = key.width / kDrbaFusedReduce;
  if (auto ok = expect(*pieces[0], "encoder", std::array{lower::Dims{1, 3, eh, ew}},
                       {1, kDrbaFusedEncodeChannels, eh, ew});
      !ok)
    return ok;
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    if (auto ok = expect_block(key, pieces, k, heads, head, tails); !ok) return ok;
  }
  return {};
}

}  // namespace

std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> DrbaFusedEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DrbaFusedKey& key,
    std::vector<std::unique_ptr<VulkanEngine>> pieces, const std::optional<net::ConvHead>& head,
    std::span<const net::ConvTail> tails, const net::Target& target) {
  if (!kernels::drba_fused_size_valid(key.height, key.width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused DistilDRBA: {}×{} outside the split", key.width, key.height));
  if (auto ok = expect_images(context.caps()); !ok) return std::unexpected(ok.error());
  std::array<lower::Dims, kDrbaFusedBlocks> heads;
  if (auto ok = expect_pieces(key, pieces, head, tails, fused_glue_matrix_subgroup(target), heads); !ok)
    return std::unexpected(ok.error());
  auto textures = DrbaTextures::create(context, memory, key.height, key.width);
  if (!textures) return std::unexpected(textures.error());
  std::unique_ptr<DrbaFusedEngine> engine(
      new DrbaFusedEngine(context, memory, pipelines, std::move(*textures)));
  engine->pieces_ = std::move(pieces);
  if (key.matrices && head) {
    if (auto ok = engine->take_ends(*head, tails, target); !ok) return std::unexpected(ok.error());
  }
  if (auto ok = engine->allocate(heads); !ok) return std::unexpected(ok.error());
  // The first frame would ask the driver for the pipelines of its glues one after the other.
  pipelines.rehearse([&] {
    if (auto recorder = Recorder::begin(context, memory)) std::ignore = engine->record_all(*recorder);
  });
  if (auto ok = engine->make_own_steps(); !ok) return std::unexpected(ok.error());
  return engine;
}

DrbaFusedEngine::~DrbaFusedEngine() = default;

Done DrbaFusedEngine::take_ends(const net::ConvHead& head, std::span<const net::ConvTail> tails,
                                const net::Target& target) {
  auto first = take_weights(context_, memory_, drba_glue_conv_matrix(head), head.out_channels);
  if (!first) return std::unexpected(std::move(first.error()));
  head_ = std::move(*first);
  for (std::size_t k = 0; k < tails_.size(); ++k) {
    const net::ConvTail& tail = tails[k];
    end_cuts_[k] = rife_end_cut(target, tail.in_channels, false);
    auto taken =
        take_weights(context_, memory_,
                     k + 1 == tails_.size() ? rife_fused_tail_matrix(tail)
                                            : rife_end_weights(tail, false, end_cuts_[k].weights_columns),
                     tail.in_channels);
    if (!taken) return std::unexpected(std::move(taken.error()));
    tails_[k] = std::move(*taken);
  }
  subgroup_ = fused_glue_matrix_subgroup(target);
  return {};
}

Done DrbaFusedEngine::allocate(std::span<const lower::Dims, kDrbaFusedBlocks> heads) {
  const auto make = [&](std::optional<Buffer>& into, VkDeviceSize bytes) -> Done {
    auto made = Buffer::create(context_, memory_, bytes, MemoryUse::Device);
    if (!made) return std::unexpected(std::move(made.error()));
    into.emplace(std::move(*made));
    return {};
  };
  VkDeviceSize in = static_cast<VkDeviceSize>(image_elements()) * kHalf;
  std::int64_t out = encoding_elements();
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    out = std::max(out, output_elements(k));
    if (head_in_glue(k)) {
      const int reduce = 2 * kernels::drba_fused_reduce(k);
      const std::int64_t rows = height() / reduce;
      const std::int64_t sums = rows * drba_glue_conv_cache_width(width() / reduce) * head_.channels;
      if (auto ok = make(sums_, static_cast<VkDeviceSize>(sums) * sizeof(float)); !ok) return ok;
      in = std::max(in, head_view().size);
      continue;
    }
    if (auto ok = make(fixed_[i], static_cast<VkDeviceSize>(lower::element_count(heads[i])) * kHalf); !ok)
      return ok;
    const BufferView moving = input_views(k).moving;
    in = std::max(in, moving.offset + moving.size);
  }
  if (tail(kLast).buffer) in = std::max(in, last_y_view().size);
  outputs_at_ = fused_align(in);
  return make(work_, outputs_at_ + static_cast<VkDeviceSize>(out) * kHalf);
}

// --- The work buffer ---

BufferView DrbaFusedEngine::area(VkDeviceSize offset, std::int64_t elements) const {
  return {.buffer = work_ ? work_->handle() : VK_NULL_HANDLE,
          .offset = offset,
          .size = static_cast<VkDeviceSize>(elements) * kHalf};
}

std::int64_t DrbaFusedEngine::points(int reduce) const {
  return std::int64_t{height() / reduce} * (width() / reduce);
}

std::int64_t DrbaFusedEngine::image_elements() const {
  return 3 * points(kDrbaFusedReduce);
}

std::int64_t DrbaFusedEngine::encoding_elements() const {
  return kDrbaFusedEncodeChannels * points(kDrbaFusedReduce);
}

DrbaInput DrbaFusedEngine::input_views(int k) const {
  const std::int64_t x = points(kernels::drba_fused_reduce(k));
  const BufferView fixed = area(0, kDrbaFusedFixedChannels * x);
  return {.fixed = fixed, .moving = area(fused_align(fixed.size), drba_moving_channels(k) * x)};
}

BufferView DrbaFusedEngine::head_view() const {
  return area(0, head_.channels * points(2 * kernels::drba_fused_reduce(kLast)));
}

std::int64_t DrbaFusedEngine::output_elements(int k) const {
  const int reduce = 2 * kernels::drba_fused_reduce(k);  // of Y
  if (tail(k).buffer) return tail(k).channels * points(2 * reduce);
  return (k == kLast ? kDrbaFusedReadChannels : kRifeYHalves) * points(reduce);
}

BufferView DrbaFusedEngine::output_view(int k) const {
  return area(outputs_at_, output_elements(k));
}

BufferView DrbaFusedEngine::last_y_view() const {
  if (!tail(kLast).buffer) return output_view(kLast);
  return area(0, kDrbaFusedReadChannels * points(2 * kernels::drba_fused_reduce(kLast)));
}

// --- Recordings ---

Done DrbaFusedEngine::record_block_input(Recorder& recorder, std::span<const BufferView, 2> pairs,
                                         unsigned first, bool cold, int k) const {
  if (head_in_glue(k))
    return record_drba_fused_glue_conv_matrix(pipelines_, recorder, textures_, first, cold, pairs[0],
                                              sums_ ? sums_->view() : BufferView{}, head_, head_view(),
                                              subgroup_);
  if (k == 0)
    return record_drba_fused_entry(pipelines_, recorder, textures_, first, cold, pairs, input_views(k));
  return record_drba_fused_glue(pipelines_, recorder, textures_, k, first, cold, pairs[0], input_views(k));
}

Done DrbaFusedEngine::record_after(Recorder& recorder, int k) const {
  const BufferView left = output_view(k);  // F or Y
  if (k == kLast) {
    const int reduce = 4 * kernels::drba_fused_reduce(k);
    return record_drba_fused_project_matrix(pipelines_, recorder, height() / reduce, width() / reduce, left,
                                            tail(k), last_y_view(), subgroup_);
  }
  const BlockTable table = textures_.stored_table(k);
  if (!tail(k).buffer) return record_rife_fused_tables(pipelines_, recorder, table, left);
  return record_rife_fused_tables_matrix(pipelines_, recorder, table, left, tail(k),
                                         end_cuts_[static_cast<std::size_t>(k)]);
}

Done DrbaFusedEngine::record_finish(Recorder& recorder, std::span<const BufferView, 4> io,
                                    bool motion) const {
  const SizePush push{u32(height()), u32(width())};
  const std::array buffers{last_y_view(), io[0], io[1], io[2], motion ? io[3] : io[2]};
  const std::array constants{motion ? 1U : 0U};
  return detail::run(pipelines_, recorder, "drba_fused_finish", Precision::F16, constants, buffers, {},
                     detail::bytes_of(push),
                     {detail::groups_for(push.width), detail::groups_for(push.height), 1});
}

Done DrbaFusedEngine::record_all(Recorder& recorder) const {
  const std::array<BufferView, 4> io{};
  if (auto ok = record_drba_fused_reduce(pipelines_, recorder, textures_, 0, {}, {}); !ok) return ok;
  if (auto ok = record_drba_fused_pack(pipelines_, recorder, textures_, 0, {}); !ok) return ok;
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    for (const bool cold : {true, false})
      if (auto ok = record_block_input(recorder, std::span(io).first<2>(), 0, cold, k); !ok) return ok;
    if (!has_after(k)) continue;
    if (auto ok = record_after(recorder, k); !ok) return ok;
  }
  return record_finish(recorder, io, true);  // the motion, which the player takes
}

Done DrbaFusedEngine::make_own_steps() {
  const auto make = [&](Step& step, const auto& record) -> Done {
    auto recorder = Recorder::begin(context_, memory_);
    if (!recorder) return std::unexpected(std::move(recorder.error()));
    if (auto ok = record(*recorder); !ok) return ok;
    auto done = recorder->finish();
    if (!done) return std::unexpected(std::move(done.error()));
    step = std::move(*done);
    return {};
  };
  const BufferView encoding = area(outputs_at_, encoding_elements());
  for (unsigned slot = 0; slot < kDrbaFusedImages; ++slot) {
    if (auto ok = make(
            packs_[slot],
            [&](Recorder& r) { return record_drba_fused_pack(pipelines_, r, textures_, slot, encoding); });
        !ok)
      return ok;
  }
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    if (!has_after(k)) continue;
    if (auto ok = make(after_[static_cast<std::size_t>(k)], [&](Recorder& r) { return record_after(r, k); });
        !ok)
      return ok;
  }
  return {};
}

// --- Queuing ---

namespace {

Done submit_net(BackendQueue& queue, VulkanEngine& piece, std::span<const BufferView> ins,
                const BufferView& out) {
  const std::array outs{out};
  auto recording = piece.net().recording(ins, outs);
  if (!recording) return std::unexpected(recording.error());
  return queue.submit(**recording);
}

}  // namespace

Done DrbaFusedEngine::submit_images(BackendQueue& queue, Start& start, const Ring::Pass& pass) {
  const BufferView reduced = area(0, image_elements());
  const BufferView encoding = area(outputs_at_, encoding_elements());
  const VkDeviceSize bytes = static_cast<VkDeviceSize>(3 * points(1)) * kHalf;
  for (unsigned image = ring_.from(pass); image < kDrbaFusedImages; ++image) {
    const unsigned slot = ring_.slot(pass, image);
    // pair01 holds images 0 and 1, pair12 images 1 and 2.
    BufferView planes = start.io[image / 2];
    planes.offset += (image == 0 ? 0 : 1) * bytes;
    planes.size = bytes;
    if (auto ok = submit_step(queue, start.reduces[image][slot], context_, memory_,
                              [&](Recorder& r) {
                                return record_drba_fused_reduce(pipelines_, r, textures_, slot, planes,
                                                                reduced);
                              });
        !ok)
      return ok;
    if (auto ok = submit_net(queue, *pieces_[0], std::array{reduced}, encoding); !ok) return ok;
    if (auto ok = queue.submit(*packs_[slot]); !ok) return ok;
  }
  return {};
}

Done DrbaFusedEngine::submit_block(BackendQueue& queue, Start& start, const Ring::Pass& pass, int k) {
  const auto i = static_cast<std::size_t>(k);
  const bool cold = pass.encode != Ring::Encode::kNone;
  if (auto ok =
          submit_step(queue, start.blocks[cold ? 1 : 0][pass.first][i], context_, memory_,
                      [&](Recorder& r) { return record_block_input(r, start.io, pass.first, cold, k); });
      !ok)
    return ok;
  if (head_in_glue(k)) {
    if (auto ok = submit_net(queue, *pieces_[i + 1], std::array{head_view()}, output_view(k)); !ok) return ok;
  } else {
    // The fixed part of the head, once per trio; then the remainder, which takes it as a residual.
    const std::optional<Buffer>& kept = fixed_[i];
    const BufferView fixed = kept ? kept->view() : BufferView{};
    const DrbaInput x = input_views(k);
    if (cold) {
      if (auto ok = submit_net(queue, *pieces_[i + 1 + kDrbaFusedBlocks], std::array{x.fixed}, fixed); !ok)
        return ok;
    }
    if (auto ok = submit_net(queue, *pieces_[i + 1], std::array{x.moving, fixed}, output_view(k)); !ok)
      return ok;
  }
  if (!after_[i]) return {};  // the end reads what the last block left
  return queue.submit(*after_[i]);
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
    const Shape want{.dims = {1, planes, height(), width()}};
    if (t.type != TensorType::F16 || !(t.shape == want) || t.handle == 0)
      return refuse(RefusalCode::InputMismatch, std::format("fused DistilDRBA: {} FP16 1×{}×{}×{} expected",
                                                            what, planes, height(), width()));
    return BufferView{.buffer = detail::to_buffer(t.handle),
                      .offset = t.offset,
                      .size = static_cast<VkDeviceSize>(planes * points(1)) * kHalf};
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
