#include "gpu/vulkan/backend/nets/drba/glue.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/device/matrix_lanes.h"
#include "gpu/vulkan/backend/nets/launch.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/half.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kTile = 16;
constexpr std::size_t kTaps = 9;
constexpr std::uint32_t kSubgroup = 32;
constexpr int kUseful = 15;       // columns of a strip
constexpr std::size_t kWide = 4;  // tiles of sixteen channels that hold a part, but for the instant alone
constexpr std::uint32_t kSharedBytes = 27'680;
constexpr std::uint32_t kAtOnce = 8;  // subgroups that the registers of a unit hold
constexpr int kMostChannels = 96;     // six subgroups, and two that feed them
constexpr std::uint32_t kColumnsSharedBytes = 16'384;
constexpr std::uint32_t kColumnsAtOnce = 7;  // subgroups of the largest group by columns

constexpr std::uint32_t u32(int v) {
  return static_cast<std::uint32_t>(v);
}
constexpr std::uint32_t multipliers(int channels) {
  return u32(channels) / static_cast<std::uint32_t>(kTile);
}

// Where the kernel puts the channels of the input (store_points): `count` of them, from `from` on, at `to`.
struct Run {
  std::size_t from = 0;
  std::size_t count = 0;
  std::size_t to = 0;
};
constexpr std::array kImageRuns{Run{0, 3, 48}, Run{3, 3, 52}, Run{6, 3, 56}, Run{9, 48, 0}};
// The images' parts of the three blocks run beside each other: their groups on the 58 units of an L4, in
// proportion to their images: 0.160 ms at 1080p against 0.184 with as many for each block.
constexpr std::array<std::uint32_t, kernels::kDrbaFusedBlocks> kImageGroups{5, 18, 72};
constexpr std::uint32_t kImageGroupsUnits = 58;
constexpr std::array kInstantRuns{Run{57, 3, 32}, Run{60, 3, 36}, Run{63, 32, 0}, Run{95, 1, 35},
                                  Run{96, 1, 39}, Run{97, 8, 44}, Run{105, 4, 40}};
constexpr std::array kFirstInstantRuns{Run{57, 1, 0}};  // block 0: no flow yet

}  // namespace

bool drba_glue_teams(const net::Target& target) {
  return target.matrix_lanes && target.max_shared_memory >= kSharedBytes &&
         target.max_workgroup_invocations >= kAtOnce * kSubgroup;
}

bool drba_glue_columns(const net::Target& target) {
  return target.matrix_wino && target.matrix_columns_held &&
         target.max_shared_memory >= kColumnsSharedBytes &&
         target.max_workgroup_invocations >= kColumnsAtOnce * kSubgroup;
}

DrbaGlueCut drba_glue_cut(const net::Target& target, int channels) {
  if (drba_glue_columns(target)) {
    // One subgroup samples the two rows of a step: 253 registers of 256 on RDNA 4, and nothing spilled.
    DrbaGlueCut cut{.columns = true};
    if (target.compute_units != 0)
      cut.groups = target.compute_units * std::max(1U, kAtOnce / (multipliers(channels) + cut.feeders));
    return cut;
  }
  // The points of a step are sampled by one subgroup, or by two for more than three that multiply.
  DrbaGlueCut cut{.feeders = multipliers(channels) <= 3 ? 1U : 2U, .form = net::matrix_form(target)};
  const std::uint32_t subgroups = multipliers(channels) + cut.feeders;
  if (target.compute_units != 0) cut.groups = target.compute_units * std::max(1U, kAtOnce / subgroups);
  return cut;
}

std::expected<KernelWeights, Refusal> drba_glue_weights(const net::ConvHead& head, DrbaGluePart part,
                                                        bool columns) {
  const auto ci = static_cast<std::size_t>(head.in_channels);
  const auto co = static_cast<std::size_t>(head.out_channels);
  const bool first = head.in_channels == kernels::kDrbaFusedFirstChannels;
  if ((!first && head.in_channels != kernels::kDrbaFusedNextChannels) || head.out_channels <= 0 ||
      head.out_channels > kMostChannels || co % kTile != 0 || head.weights.size() != co * ci * kTaps ||
      head.bias.size() != co || head.alpha < 0.0F || head.alpha > 1.0F)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused DistilDRBA: head {} → {} outside the glue by teams", ci, co));
  std::span<const Run> runs = kImageRuns;
  if (part == DrbaGluePart::Instant) runs = first ? std::span<const Run>(kFirstInstantRuns) : kInstantRuns;
  const std::size_t tiles = part == DrbaGluePart::Instant && first ? 1 : kWide;
  // The channel at each place of the tiles; none: ci.
  std::vector<std::size_t> channel(tiles * kTile, ci);
  for (const Run& run : runs)
    for (std::size_t i = 0; i < run.count; ++i) channel[run.to + i] = run.from + i;
  const auto weight = [&](std::size_t output, std::size_t c, std::size_t tap) {
    return c == ci ? std::uint16_t{0}
                   : kernels::ref::float_to_half(head.weights[(((output * ci) + c) * kTaps) + tap]);
  };
  KernelWeights out{.weights = {}, .bias = head.bias};
  out.bias.push_back(head.alpha);
  out.weights.reserve(co * kTaps * tiles * kTile);
  for (std::size_t o = 0; o < co; o += kTile)
    for (std::size_t tap = 0; tap < kTaps; ++tap)
      for (std::size_t k = 0; k < tiles; ++k)
        for (std::size_t i = 0; i < kMatrixLanes * kLaneHalves; ++i) {
          if (columns) {
            out.weights.push_back(weight(o + (i / kTile), channel[(k * kTile) + (i % kTile)], tap));
            continue;
          }
          const MatrixPlace place = place_in_b(i / kLaneHalves, i % kLaneHalves);
          out.weights.push_back(
              weight(o + channel_in_row(place.column), channel[(k * kTile) + place.row], tap));
        }
  return out;
}

std::int64_t drba_glue_kept_bytes(int k, int height, int width, int channels) {
  const int reduce = 2 * kernels::drba_fused_reduce(k);
  const std::int64_t strips = ((width / reduce) + kUseful - 1) / kUseful;
  return strips * (height / reduce) * channels * static_cast<std::int64_t>(kTile * sizeof(std::uint16_t));
}

Done record_drba_fused_glue_teams(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                                  int k, DrbaGluePart part, unsigned first, const DrbaGlueBuffers& buffers,
                                  const TakenWeights& weights, const DrbaGlueCut& cut, DispatchOrder order) {
  if (k < 0 || k >= kernels::kDrbaFusedBlocks || weights.channels <= 0 || cut.feeders < 1 || cut.feeders > 2)
    return refuse(RefusalCode::InputMismatch, std::format("fused DistilDRBA: glue of block {} refused", k));
  const bool images = part == DrbaGluePart::Images;
  // The parts as the kernel numbers them: FIXED, MOVING, INSTANT.
  const std::uint32_t numbered = images ? 0U : (k == 0 ? 2U : 1U);
  const std::uint32_t subgroups = cut.feeders + multipliers(weights.channels);
  // Block 0 samples the encodings of a quarter, at the corners that four of their points share.
  const auto spread = k == 0 ? u32(kernels::drba_fused_reduce(0) / kernels::kDrbaFusedReduce) : 1U;
  const std::array constants{0U, subgroups * kSubgroup, numbered, u32(weights.channels), cut.feeders, spread};
  const kernels::DrbaFusedDims x = kernels::drba_fused_x(k, textures.height(), textures.width());
  const std::array push{
      u32(x.height), u32(x.width),
      u32(kernels::kDrbaFusedInputPlanes - 1) * u32(textures.height()) * u32(textures.width())};
  const std::array bound{images ? buffers.kept : buffers.pair01, buffers.kept,
                         images ? buffers.kept : buffers.head, weights.weights(), weights.bias()};
  // Of a table that a part does not read, any view will do.
  std::array<VkImageView, 19> sampled{};
  const auto at = std::ranges::copy(textures.images(k, first), sampled.begin()).out;
  std::ranges::copy(textures.found(std::max(k, 1) - 1), at);
  const std::string shader =
      net::matrix_shader(cut.columns ? "drba_fused_glue_columns" : "drba_fused_glue_teams", cut.form);
  return record_launch(pipelines, recorder,
                       {.shader = shader,
                        .constants = constants,
                        .buffers = bound,
                        .images = {.key = textures.key(), .stored = {}, .sampled = sampled},
                        .push = detail::bytes_of(push),
                        .groups = {cut.groups, 1, 1},
                        .subgroup_size = net::matrix_form_subgroup(cut.form),
                        .order = order});
}

// --- The three blocks ---

std::expected<DrbaGlues, Refusal> DrbaGlues::create(VkContext& context, MemoryAllocator& memory,
                                                    const net::Target& target,
                                                    std::span<const net::ConvHead> heads, int height,
                                                    int width) {
  if (heads.size() != kernels::kDrbaFusedBlocks || (!drba_glue_teams(target) && !drba_glue_columns(target)))
    return refuse(RefusalCode::InputMismatch, "fused DistilDRBA: the glues by teams do not fit the device");
  DrbaGlues glues;
  glues.blocks_.reserve(heads.size());
  for (int k = 0; const net::ConvHead& head : heads) {
    const int channels = head.out_channels;
    const DrbaGlueCut cut = drba_glue_cut(target, channels);
    auto images =
        take_weights(context, memory, drba_glue_weights(head, DrbaGluePart::Images, cut.columns), channels);
    if (!images) return std::unexpected(std::move(images.error()));
    auto instant =
        take_weights(context, memory, drba_glue_weights(head, DrbaGluePart::Instant, cut.columns), channels);
    if (!instant) return std::unexpected(std::move(instant.error()));
    DrbaGlueCut beside = cut;
    if (target.compute_units != 0)
      beside.groups =
          std::max(1U, target.compute_units * kImageGroups[static_cast<std::size_t>(k)] / kImageGroupsUnits);
    auto kept = Buffer::create(context, memory,
                               static_cast<VkDeviceSize>(drba_glue_kept_bytes(k++, height, width, channels)),
                               MemoryUse::Device);
    if (!kept) return std::unexpected(std::move(kept.error()));
    glues.blocks_.push_back({.cut = cut,
                             .images_cut = beside,
                             .images = std::move(*images),
                             .instant = std::move(*instant),
                             .kept = std::move(*kept)});
  }
  return glues;
}

Done DrbaGlues::record_images(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                              unsigned first) const {
  for (int k = 0; k < kernels::kDrbaFusedBlocks; ++k) {
    const Block& block = at(k);
    const DispatchOrder order = k == 0 ? DispatchOrder::AfterPrevious : DispatchOrder::BesidePrevious;
    if (auto ok = record_drba_fused_glue_teams(pipelines, recorder, textures, k, DrbaGluePart::Images, first,
                                               {.kept = block.kept.view(), .pair01 = {}, .head = {}},
                                               block.images, block.images_cut, order);
        !ok)
      return ok;
  }
  return {};
}

Done DrbaGlues::record_instant(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                               int k, unsigned first, const BufferView& pair01,
                               const BufferView& head) const {
  const Block& block = at(k);
  return record_drba_fused_glue_teams(pipelines, recorder, textures, k, DrbaGluePart::Instant, first,
                                      {.kept = block.kept.view(), .pair01 = pair01, .head = head},
                                      block.instant, block.cut);
}

}  // namespace kirari::gpu::vk
