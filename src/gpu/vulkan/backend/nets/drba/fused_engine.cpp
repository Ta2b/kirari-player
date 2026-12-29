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
struct ReducePush {
  std::uint32_t height, width, frame_height, frame_width, top, left;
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

// The inputs, in float16 (from the second on, "fixed", in Nhwc16), and the output of a piece, in planes
// except out_layout.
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
    if (x.type != lower::DataType::F16 || x.dims != in[i] || (i > 0 && x.layout != lower::Layout::Nhwc16))
      return refused();
  }
  const lower::Tensor& y = g.tensors[g.outputs[0]];
  if (y.type != lower::DataType::F16 || y.dims != out || y.layout != out_layout) return refused();
  return {};
}

}  // namespace

// --- Artifact key ---

namespace {

constexpr std::array<std::string_view, 4> kEnds{"pieces", "matrices", "teams", "held"};  // DrbaEnds

}  // namespace

DrbaEnds drba_ends(const net::Target& target) {
  if (fused_glue_matrix_subgroup(target) == 0) {
    constexpr int kLastHead = 48;  // channels
    return drba_held_glue_cut(target, kLastHead) ? DrbaEnds::Held : DrbaEnds::Pieces;
  }
  return drba_glue_teams(target) && drba_encoder_cut(target) ? DrbaEnds::Teams : DrbaEnds::Matrices;
}

std::vector<DrbaPiece> drba_pieces(DrbaEnds ends) {
  std::vector<DrbaPiece> pieces;
  pieces.reserve(1 + 2 * kDrbaFusedBlocks);
  if (ends != DrbaEnds::Teams) pieces.push_back({});
  for (int k = 0; k < kDrbaFusedBlocks; ++k) pieces.push_back({.piece = k + 1});
  for (int k = 0; k < kDrbaFusedBlocks; ++k)
    if (!drba_head_in_glue(ends, k)) pieces.push_back({.piece = k + 1, .fixed = true});
  return pieces;
}

std::string drba_fused_artifact_key(const DrbaFusedKey& key) {
  std::string artifacts;
  for (std::size_t i = 0; i < key.artifacts.size(); ++i) artifacts += (i == 0 ? "" : "|") + key.artifacts[i];
  return std::format("drba-fused-vk:{}x{}:{}:{}", key.height, key.width,
                     kEnds[static_cast<std::size_t>(key.ends)], artifacts);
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
  const auto ends = std::ranges::find(kEnds, head[1]);
  if (ends == kEnds.end()) return std::nullopt;
  key.ends = static_cast<DrbaEnds>(ends - kEnds.begin());
  if (!kernels::drba_fused_size_valid(key.height, key.width)) return std::nullopt;
  // The paths come last: they can carry ":" (Windows).
  for (const std::string_view path : core::split(text, '|')) key.artifacts.emplace_back(path);
  if (key.artifacts.size() != drba_pieces(key.ends).size()) return std::nullopt;
  return key;
}

// --- The glue kernels ---

Done record_drba_fused_reduce(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                              unsigned slot, const BufferView& frame, const kernels::Window& window,
                              const BufferView& reduced) {
  const ReducePush push{u32(textures.height()), u32(textures.width()), u32(window.height),
                        u32(window.width),      u32(window.y),         u32(window.x)};
  const std::array buffers{frame, reduced};
  const auto stored = textures.stored_colors(slot);
  // One invocation per point of the eighth.
  return detail::run_textured(pipelines, recorder, "drba_fused_reduce", Precision::F32, {}, buffers,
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
                             unsigned first, bool cold, const BufferView& pair01, const DrbaInput& x) {
  const SizePush push{u32(textures.height()), u32(textures.width())};
  const std::array buffers{pair01, x.fixed, x.moving};
  const std::array constants{cold ? 1U : 0U};
  const auto sampled = textures.images(0, first);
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

// --- Creation ---

namespace {

// The pieces of block k: rest, its remainder, and fixed_part, that of its head unless its glue computes it,
// whose output kept[k] receives.
Done expect_block(const DrbaFusedKey& key, VulkanEngine& rest, VulkanEngine* fixed_part, int k,
                  const DrbaFusedLayers& layers, std::span<lower::Dims, kDrbaFusedBlocks> kept) {
  const auto i = static_cast<std::size_t>(k);
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, key.height, key.width);
  const kernels::DrbaFusedDims y = kernels::drba_fused_y(k, key.height, key.width);
  // The remainder stops at F, the input of the final ConvTranspose (at half of Y), when another kernel
  // computes it. Otherwise at Y, by phase: for the last block, the channels that the end reads.
  lower::Dims out{1, 4 * (k == kLast ? kDrbaFusedReadChannels : kRifeYHalves), y.height / 2, y.width / 2};
  const lower::Layout out_layout = lower::Layout::Nhwc16;
  if (drba_tails_by_kernels(key.ends)) out[1] = layers.tails[i].in_channels;
  const auto reads = [&](VulkanEngine& piece, lower::Layout wanted) -> Done {
    const lower::Graph& g = piece.net().graph();
    if (g.tensors[g.inputs[0]].layout == wanted) return {};
    return refuse(RefusalCode::InputMismatch,
                  std::format("fused DistilDRBA: head of block {} in another layout", k));
  };
  if (fixed_part == nullptr) {
    if (auto ok = expect(rest, std::format("block {} without its head", k),
                         std::array{lower::Dims{1, layers.heads[i].out_channels, x.height / 2, x.width / 2}},
                         out, out_layout);
        !ok)
      return ok;
    return reads(rest, lower::Layout::Nhwc16);
  }
  const lower::Graph& fixed = fixed_part->net().graph();
  if (fixed.outputs.size() != 1)
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: fixed part without one output");
  kept[i] = fixed.tensors[fixed.outputs[0]].dims;
  if (auto ok = expect(*fixed_part, std::format("fixed head of block {}", k),
                       std::array{lower::Dims{1, kDrbaFusedFixedChannels, x.height, x.width}}, kept[i],
                       lower::Layout::Nhwc16);
      !ok)
    return ok;
  if (auto ok = expect(rest, std::format("block {}", k),
                       std::array{lower::Dims{1, drba_moving_channels(k), x.height, x.width}, kept[i]}, out,
                       out_layout);
      !ok)
    return ok;
  // Block 0 reads the planes of X_0, the others what their glue writes, in Nhwc16.
  const lower::Layout wanted = k == 0 ? lower::Layout::Nchw : lower::Layout::Nhwc16;
  if (auto ok = reads(*fixed_part, wanted); !ok) return ok;
  return reads(rest, wanted);
}

// The images of a kernel, more than Vulkan guarantees: known here, not at the first frame.
Done expect_images(const DeviceCaps& caps) {
  constexpr std::size_t kStored = 4;  // rife_fused_tables
  if (caps.max_sampled_images >= kGlueImages && caps.max_stored_images >= kStored) return {};
  return refuse(
      RefusalCode::FeatureUnavailable,
      std::format("fused DistilDRBA: {} sampled and {} stored images in a kernel, {} and {} allowed",
                  kGlueImages, kStored, caps.max_sampled_images, caps.max_stored_images));
}

// The pieces against the split: their number, the encoder, then each block. kept, as for expect_block.
Done expect_pieces(const DrbaFusedKey& key, std::span<const std::unique_ptr<VulkanEngine>> pieces,
                   const DrbaFusedLayers& layers, const net::Target& target,
                   std::span<lower::Dims, kDrbaFusedBlocks> kept) {
  const std::vector<DrbaPiece> parts = drba_pieces(key.ends);
  if (pieces.size() != parts.size())
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: wrong number of pieces");
  const bool teams = key.ends == DrbaEnds::Teams;
  if (key.ends == DrbaEnds::Held && layers.heads.size() != kDrbaFusedBlocks)
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: heads for the glues missing");
  if (drba_tails_by_kernels(key.ends) &&
      (layers.heads.size() != kDrbaFusedBlocks || layers.tails.size() != kDrbaFusedBlocks ||
       fused_glue_matrix_subgroup(target) == 0 || (teams && !layers.encoder)))
    return refuse(RefusalCode::InputMismatch,
                  "fused DistilDRBA: layers for the matrices missing, or a device without them");
  const std::size_t first = teams ? 0 : 1;
  const int eh = key.height / kDrbaFusedReduce;
  const int ew = key.width / kDrbaFusedReduce;
  if (!teams) {
    if (auto ok = expect(*pieces[0], "encoder", std::array{lower::Dims{1, 3, eh, ew}},
                         {1, kDrbaFusedEncodeChannels, eh, ew});
        !ok)
      return ok;
  }
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    const std::size_t rest = first + static_cast<std::size_t>(k);
    VulkanEngine* const fixed =
        drba_head_in_glue(key.ends, k) ? nullptr : pieces[rest + kDrbaFusedBlocks].get();
    if (auto ok = expect_block(key, *pieces[rest], fixed, k, layers, kept); !ok) return ok;
  }
  return {};
}

}  // namespace

std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> DrbaFusedEngine::create(
    VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DrbaFusedKey& key,
    std::vector<std::unique_ptr<VulkanEngine>> pieces, const DrbaFusedLayers& layers,
    const net::Target& target) {
  if (!kernels::drba_fused_size_valid(key.height, key.width))
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused DistilDRBA: {}×{} outside the split", key.width, key.height));
  if (auto ok = expect_images(context.caps()); !ok) return std::unexpected(ok.error());
  std::array<lower::Dims, kDrbaFusedBlocks> kept;
  if (auto ok = expect_pieces(key, pieces, layers, target, kept); !ok) return std::unexpected(ok.error());
  auto textures = DrbaTextures::create(context, memory, key.height, key.width);
  if (!textures) return std::unexpected(textures.error());
  std::unique_ptr<DrbaFusedEngine> engine(
      new DrbaFusedEngine(context, memory, pipelines, std::move(*textures), key.ends));
  engine->pieces_ = std::move(pieces);
  if (key.ends != DrbaEnds::Pieces) {
    if (auto ok = engine->take_layers(layers, target); !ok) return std::unexpected(ok.error());
  }
  if (auto ok = engine->allocate(kept); !ok) return std::unexpected(ok.error());
  // The first frame would ask the driver for the pipelines of its glues one after the other.
  pipelines.rehearse([&] {
    if (auto recorder = Recorder::begin(context, memory)) std::ignore = engine->record_all(*recorder);
  });
  if (auto ok = engine->make_own_steps(); !ok) return std::unexpected(ok.error());
  return engine;
}

DrbaFusedEngine::~DrbaFusedEngine() = default;

Done DrbaFusedEngine::take_held_glue(const net::Target& target, const net::ConvHead& head) {
  const auto cut = drba_held_glue_cut(target, head.out_channels);
  if (!cut)
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: the held glue does not fit the device");
  const auto take = [&](DrbaGluePart part) {
    return take_weights(context_, memory_, drba_held_glue_weights(head, part, *cut), head.out_channels);
  };
  auto images = take(DrbaGluePart::Images);
  if (!images) return std::unexpected(std::move(images.error()));
  auto instant = take(DrbaGluePart::Instant);
  if (!instant) return std::unexpected(std::move(instant.error()));
  const std::int64_t sums = head.out_channels * points(2 * kernels::drba_fused_reduce(kLast));
  auto kept = Buffer::create(context_, memory_, static_cast<VkDeviceSize>(sums) * kHalf, MemoryUse::Device);
  if (!kept) return std::unexpected(std::move(kept.error()));
  held_.emplace(HeldGlue{
      .cut = *cut, .images = std::move(*images), .instant = std::move(*instant), .kept = std::move(*kept)});
  return {};
}

Done DrbaFusedEngine::take_layers(const DrbaFusedLayers& layers, const net::Target& target) {
  const auto take = [&](TakenWeights& into, const std::expected<KernelWeights, Refusal>& weights,
                        int channels) -> Done {
    auto taken = take_weights(context_, memory_, weights, channels);
    if (!taken) return std::unexpected(std::move(taken.error()));
    into = std::move(*taken);
    return {};
  };
  if (by_kernels_ == DrbaEnds::Held) return take_held_glue(target, layers.heads.back());
  const auto cut = drba_encoder_cut(target);
  if (by_kernels_ == DrbaEnds::Teams && layers.encoder && cut) {
    encoder_cut_ = *cut;
    if (auto ok = take(encoder_, drba_encoder_weights(*layers.encoder, *cut), kDrbaFusedEncodeChannels); !ok)
      return ok;
    auto glues = DrbaGlues::create(context_, memory_, target, layers.heads, height(), width());
    if (!glues) return std::unexpected(std::move(glues.error()));
    glues_ = std::move(*glues);
  } else {
    const net::ConvHead& last = layers.heads.back();
    if (auto ok = take(head_, drba_glue_conv_matrix(last), last.out_channels); !ok) return ok;
  }
  for (std::size_t k = 0; k < tails_.size(); ++k) {
    const net::ConvTail& tail = layers.tails[k];
    const bool last = k + 1 == tails_.size();  // the flow and the mask alone
    end_cuts_[k] = rife_end_cut(target, tail.in_channels, last);
    if (auto ok =
            take(tails_[k], rife_end_weights(tail, last, end_cuts_[k].weights_columns), tail.in_channels);
        !ok)
      return ok;
  }
  subgroup_ = fused_glue_matrix_subgroup(target);
  return {};
}

Done DrbaFusedEngine::allocate(std::span<const lower::Dims, kDrbaFusedBlocks> kept) {
  const auto make = [&](std::optional<Buffer>& into, VkDeviceSize bytes) -> Done {
    auto made = Buffer::create(context_, memory_, bytes, MemoryUse::Device);
    if (!made) return std::unexpected(std::move(made.error()));
    into.emplace(std::move(*made));
    return {};
  };
  VkDeviceSize in = static_cast<VkDeviceSize>(image_elements()) * kHalf;
  std::int64_t out = encoder_.buffer ? 0 : encoding_elements();
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    const auto i = static_cast<std::size_t>(k);
    out = std::max(out, output_elements(k));
    if (head_in_glue(k)) {
      in = std::max(in, head_view(k).size);
      continue;
    }
    if (auto ok = make(fixed_[i], static_cast<VkDeviceSize>(lower::element_count(kept[i])) * kHalf); !ok)
      return ok;
    const BufferView moving = input_views(k).moving;
    in = std::max(in, moving.offset + moving.size);
  }
  if (by_kernels_ == DrbaEnds::Matrices) {
    const int reduce = 2 * kernels::drba_fused_reduce(kLast);
    const std::int64_t rows = height() / reduce;
    const std::int64_t sums = rows * drba_glue_conv_cache_width(width() / reduce) * head_.channels;
    if (auto ok = make(sums_, static_cast<VkDeviceSize>(sums) * sizeof(float)); !ok) return ok;
  }
  if (tail(kLast).buffer) in = std::max(in, found().masks.offset + found().masks.size);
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

BufferView DrbaFusedEngine::head_view(int k) const {
  const int channels = glues_ ? glues_->channels(k) : (held_ ? held_->instant.channels : head_.channels);
  return area(0, channels * points(2 * kernels::drba_fused_reduce(k)));
}

std::int64_t DrbaFusedEngine::output_elements(int k) const {
  const int reduce = 2 * kernels::drba_fused_reduce(k);  // of Y
  if (tail(k).buffer) return tail(k).channels * points(2 * reduce);
  return (k == kLast ? kDrbaFusedReadChannels : kRifeYHalves) * points(reduce);
}

BufferView DrbaFusedEngine::output_view(int k) const {
  return area(outputs_at_, output_elements(k));
}

DrbaFound DrbaFusedEngine::found() const {
  if (!tail(kLast).buffer) return {.flows = output_view(kLast), .masks = output_view(kLast), .phases = true};
  const std::int64_t count = points(kernels::drba_fused_reduce(kLast));
  const BufferView flows = area(0, 4 * count);
  return {.flows = flows, .masks = area(fused_align(flows.size), count)};
}

// --- Recordings ---

Done DrbaFusedEngine::record_block_input(Recorder& recorder, const BufferView& pair01, unsigned first,
                                         bool cold, int k) const {
  if (glues_) return glues_->record_instant(pipelines_, recorder, textures_, k, first, pair01, head_view(k));
  if (held_ && head_in_glue(k)) {
    const DrbaGlueBuffers buffers{.kept = held_->kept.view(), .pair01 = pair01, .head = head_view(k)};
    if (cold) {
      if (auto ok = record_drba_fused_glue_held(pipelines_, recorder, textures_, DrbaGluePart::Images, first,
                                                buffers, held_->images, held_->cut);
          !ok)
        return ok;
    }
    return record_drba_fused_glue_held(pipelines_, recorder, textures_, DrbaGluePart::Instant, first, buffers,
                                       held_->instant, held_->cut);
  }
  if (head_in_glue(k))
    return record_drba_fused_glue_conv_matrix(pipelines_, recorder, textures_, first, cold, pair01,
                                              sums_ ? sums_->view() : BufferView{}, head_, head_view(k),
                                              subgroup_);
  if (k == 0)
    return record_drba_fused_entry(pipelines_, recorder, textures_, first, cold, pair01, input_views(k));
  return record_drba_fused_glue(pipelines_, recorder, textures_, k, first, cold, pair01, input_views(k));
}

Done DrbaFusedEngine::record_after(Recorder& recorder, int k) const {
  const BufferView left = output_view(k);  // F or Y
  const RifeEndCut& cut = end_cuts_[static_cast<std::size_t>(k)];
  if (k == kLast)
    return record_drba_fused_found_matrix(pipelines_, recorder, height(), width(), left, tail(k), found(),
                                          cut);
  const BlockTable table = textures_.stored_table(k);
  if (!tail(k).buffer) return record_rife_fused_tables(pipelines_, recorder, table, left);
  return record_rife_fused_tables_matrix(pipelines_, recorder, table, left, tail(k), cut);
}

Done DrbaFusedEngine::record_finish(Recorder& recorder, std::span<const BufferView, 4> io,
                                    bool motion) const {
  if (motion) return record_drba_fused_motion(pipelines_, recorder, height(), width(), found(), io[2], io[3]);
  return record_drba_fused_image(pipelines_, recorder, height(), width(), found(), io[0], io[1], io[2]);
}

Done DrbaFusedEngine::record_encoding(Recorder& recorder, unsigned slot) const {
  if (!encoder_.buffer)
    return record_drba_fused_pack(pipelines_, recorder, textures_, slot,
                                  area(outputs_at_, encoding_elements()));
  return record_drba_fused_encode(pipelines_, recorder, height() / kDrbaFusedReduce,
                                  width() / kDrbaFusedReduce, area(0, image_elements()), encoder_,
                                  {.stored = textures_.stored_encoding(slot), .key = textures_.key()},
                                  encoder_cut_);
}

Done DrbaFusedEngine::record_all(Recorder& recorder) const {
  const std::array<BufferView, 4> io{};
  if (auto ok = record_drba_fused_reduce(pipelines_, recorder, textures_, 0, {}, {}, {}); !ok) return ok;
  if (auto ok = record_encoding(recorder, 0); !ok) return ok;
  if (glues_) {
    if (auto ok = glues_->record_images(pipelines_, recorder, textures_, 0); !ok) return ok;
  }
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    for (const bool cold : {true, false})
      if (auto ok = record_block_input(recorder, io[0], 0, cold, k); !ok) return ok;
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
  for (unsigned slot = 0; slot < kDrbaFusedImages; ++slot) {
    if (auto ok = make(encodings_[slot], [&](Recorder& r) { return record_encoding(r, slot); }); !ok)
      return ok;
    if (!glues_) continue;
    if (auto ok = make(kept_[slot],
                       [&](Recorder& r) { return glues_->record_images(pipelines_, r, textures_, slot); });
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

Done DrbaFusedEngine::submit_images(BackendQueue& queue, StageClock* clock, const Start& start,
                                    const Ring::Pass& pass, PlacedInputs placed) {
  const BufferView reduced = area(0, image_elements());
  const VkDeviceSize bytes = static_cast<VkDeviceSize>(3 * points(1)) * kHalf;
  for (unsigned image = ring_.from(pass); image < kDrbaFusedImages; ++image) {
    const StageClock::Scope timed(clock, "DistilDRBA, image");
    const unsigned slot = ring_.slot(pass, image);
    // pair01 holds images 0 and 1, pair12 images 1 and 2.
    const std::size_t pair = image / 2, side = image == 0 ? 0 : 1;
    BufferView frame = start.io[pair];
    frame.offset += side * bytes;
    frame.size = bytes;
    kernels::Window window{.width = width(), .height = height()};
    if (pair < placed.size() && placed[pair] != nullptr) {
      frame = placed[pair]->frames[side].buffer;
      window = placed[pair]->window;
    }
    if (auto ok = submit_step(queue, reduces_.of({frame}, retired_).steps[slot], context_, memory_,
                              [&](Recorder& r) {
                                return record_drba_fused_reduce(pipelines_, r, textures_, slot, frame, window,
                                                                reduced);
                              });
        !ok)
      return ok;
    if (!encoder_.buffer) {
      if (auto ok =
              submit_net(queue, *pieces_[0], std::array{reduced}, area(outputs_at_, encoding_elements()));
          !ok)
        return ok;
    }
    if (auto ok = queue.submit(*encodings_[slot]); !ok) return ok;
  }
  return {};
}

Done DrbaFusedEngine::submit_block(BackendQueue& queue, StageClock* clock, Start& start,
                                   const Ring::Pass& pass, int k) {
  const auto i = static_cast<std::size_t>(k);
  const bool cold = !glues_ && pass.encode != Ring::Encode::kNone;  // glues_: made for all the blocks at once
  {
    const StageClock::Scope timed(clock, std::format("DistilDRBA, block {}, input", k + 1));
    if (auto ok =
            submit_step(queue, start.blocks[cold ? 1 : 0][pass.first][i], context_, memory_,
                        [&](Recorder& r) { return record_block_input(r, start.io[0], pass.first, cold, k); });
        !ok)
      return ok;
  }
  if (auto ok = submit_layers(queue, clock, cold, k); !ok) return ok;
  if (!after_[i]) return {};  // the end reads what the last block left
  const StageClock::Scope timed(clock, std::format("DistilDRBA, block {}, end", k + 1));
  return queue.submit(*after_[i]);
}

Done DrbaFusedEngine::submit_layers(BackendQueue& queue, StageClock* clock, bool cold, int k) {
  const auto i = static_cast<std::size_t>(k);
  const StageClock::Scope timed(clock, std::format("DistilDRBA, block {}, layers", k + 1));
  if (head_in_glue(k)) {
    if (auto ok = submit_net(queue, block(k), std::array{head_view(k)}, output_view(k)); !ok) return ok;
  } else {
    // The fixed part of the head, once per trio; then the remainder, which takes it as a residual.
    const std::optional<Buffer>& kept = fixed_[i];
    const BufferView fixed = kept ? kept->view() : BufferView{};
    const DrbaInput x = input_views(k);
    if (cold) {
      if (auto ok = submit_net(queue, fixed_part(k), std::array{x.fixed}, fixed); !ok) return ok;
    }
    if (auto ok = submit_net(queue, block(k), std::array{x.moving, fixed}, output_view(k)); !ok) return ok;
  }
  return {};
}

Done DrbaFusedEngine::submit_chain(BackendQueue& queue, StageClock* clock, std::span<const BufferView, 4> io,
                                   bool motion, PlacedInputs placed) {
  reduces_.forget_destroyed(retired_);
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
  if (auto ok = submit_images(queue, clock, start, pass, placed); !ok) return ok;
  if (glues_ && pass.encode != Ring::Encode::kNone) {
    if (auto ok = queue.submit(*kept_[pass.first]); !ok) return ok;
  }
  for (int k = 0; k < kDrbaFusedBlocks; ++k) {
    if (auto ok = submit_block(queue, clock, start, pass, k); !ok) return ok;
  }
  End& end = ends_.of({io[0], io[1], io[2], io[3]}, retired_);
  const StageClock::Scope timed(clock, "DistilDRBA, end");
  return submit_step(queue, end.step, context_, memory_,
                     [&](Recorder& r) { return record_finish(r, end.io, motion); });
}

std::expected<void, Refusal> DrbaFusedEngine::enqueue(BackendQueue& queue, StageClock* clock,
                                                      std::span<const Tensor> inputs,
                                                      std::span<const Tensor> outputs, PlacedInputs placed) {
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
    return submit_chain(queue, clock, io, motion, placed);
  };
  auto done = call();
  // Refused, before or within the chain: its announcement was for this call, and the slots may hold half of
  // it.
  if (!done) ring_.forget();
  return done;
}

}  // namespace kirari::gpu::vk
