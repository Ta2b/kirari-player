#include "gpu/vulkan/backend/nets/rife/held.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <span>
#include <string_view>
#include <vector>

#include "gpu/vulkan/backend/net/conv_held_stride.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/half.h"
#include "kirari_vk_backend_spirv.h"

namespace kirari::gpu::vk {
namespace {

using net::detail::HeldStrideShape;

constexpr std::uint32_t u32(int v) {
  return static_cast<std::uint32_t>(v);
}

std::uint32_t units_of(const net::Target& target) {
  constexpr std::uint32_t kUnits = 32;  // of a card that does not say
  return target.compute_units == 0 ? kUnits : target.compute_units;
}

HeldStrideShape shape_of(int inputs, int outputs, std::uint32_t rounds) {
  return {.cin = u32(inputs), .cout = u32(outputs), .owners = u32(outputs) / 8, .rounds = rounds};
}

// The images of a launch, of the set key: those that it writes, or those that it samples between their
// texels.
struct Images {
  std::uintptr_t key = 0;
  std::span<const VkImageView> stored;
  std::span<const VkImageView> sampled;
};

Done launch(PipelineCache& pipelines, Recorder& recorder, std::string_view shader,
            std::span<const std::uint32_t> constants, std::span<const BufferView> buffers,
            const Images& images, std::span<const std::byte> push, std::uint32_t groups,
            DispatchOrder order = DispatchOrder::AfterPrevious) {
  const PipelineDesc desc{.shader = shader,
                          .constants = constants,
                          .buffers = static_cast<std::uint32_t>(buffers.size()),
                          .images = static_cast<std::uint32_t>(images.stored.size()),
                          .sampled = static_cast<std::uint32_t>(images.sampled.size()),
                          .linear = !images.sampled.empty(),
                          .push_bytes = static_cast<std::uint32_t>(push.size()),
                          .spirv = net::spirv::words(shader)};
  if (pipelines.rehearses(desc)) return {};
  auto pipeline = pipelines.get(desc);
  if (!pipeline) return std::unexpected(pipeline.error());
  return recorder.dispatch(**pipeline, buffers, images.stored.empty() ? images.sampled : images.stored, push,
                           {groups, 1, 1}, order, images.key);
}

// Of the ends (shaders/held_corners.glsl): a team of 32 invocations for each 32 channels of F.
constexpr std::size_t kTeam = 32;
constexpr std::size_t kEach = 8;  // channels of an invocation
constexpr std::size_t kTaps = 4;
constexpr std::size_t kPairs = 8;                       // of classes
constexpr std::size_t kLastValues = 5;                  // that the end of the network reads
constexpr std::array<std::size_t, 3> kValues{4, 4, 5};  // of the others, by group

}  // namespace

bool rife_holds_weights(const net::Target& target) {
  return target.resident && target.nvidia_tiles;
}

// --- The glue ---

std::optional<RifeHeldGlueCut> rife_held_glue_cut(const net::Target& target, int channels) {
  const RifeHeldGlueCut cut;
  const HeldStrideShape shape = shape_of(kernels::kFusedNextChannels, channels, cut.rounds);
  if (!rife_holds_weights(target) || (channels != 16 && channels != 32) ||
      shape.shared_bytes() > target.max_shared_memory || shape.lanes() > target.max_workgroup_invocations)
    return std::nullopt;
  constexpr std::uint32_t kAtOnce = 256;  // invocations of a unit
  return RifeHeldGlueCut{.rounds = cut.rounds, .groups = units_of(target) * (kAtOnce / shape.lanes())};
}

std::expected<KernelWeights, Refusal> rife_held_glue_weights(const net::ConvHead& head,
                                                             const RifeHeldGlueCut& cut) {
  const auto ci = static_cast<std::size_t>(head.in_channels);
  const auto co = static_cast<std::size_t>(head.out_channels);
  if (head.in_channels != kernels::kFusedNextChannels || (co != 16 && co != 32) ||
      head.weights.size() != co * ci * 9 || head.bias.size() != co)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: head {} → {} outside the held glue", ci, co));
  KernelWeights out{.weights = net::detail::held_stride_weights(
                        head.weights, shape_of(head.in_channels, head.out_channels, cut.rounds)),
                    .bias = head.bias};
  out.bias.push_back(head.alpha);
  return out;
}

Done record_rife_fused_glue_held(PipelineCache& pipelines, Recorder& recorder,
                                 const kernels::RifeFusedPlan& plan, const BufferView& input,
                                 const RifeTextures& textures, unsigned first, const TakenWeights& weights,
                                 const BufferView& head, const RifeHeldGlueCut& cut) {
  const int k = plan.blocks - 1;
  const std::uint32_t tables = u32(rife_tables_before(plan, k));
  const std::array constants{shape_of(kernels::kFusedNextChannels, weights.channels, cut.rounds).lanes(),
                             u32(plan.reduce[static_cast<std::size_t>(k)]), tables, cut.rounds};
  const kernels::FusedDims x = kernels::rife_fused_x(plan, k, textures.height(), textures.width());
  const std::array push{u32(textures.height()), u32(textures.width()), u32(x.height), u32(x.width)};
  const std::array buffers{input, head, weights.weights(), weights.bias()};
  std::array<VkImageView, 10> sampled{};
  auto at = std::ranges::copy(textures.images(first), sampled.begin()).out;
  at = std::ranges::copy(textures.flows(), at).out;
  std::ranges::copy(textures.found(static_cast<int>(tables) - 1), at);
  return launch(pipelines, recorder, "rife_fused_glue_held", constants, buffers,
                {.key = textures.key(), .stored = {}, .sampled = sampled}, detail::bytes_of(push),
                cut.groups);
}

// --- The end of the encoder ---

std::uint32_t rife_held_encoding_groups(const net::Target& target) {
  constexpr std::uint32_t kAtOnce = 12;  // groups of a unit, of a subgroup each
  return units_of(target) * kAtOnce;
}

std::expected<KernelWeights, Refusal> rife_held_encoding_weights(const net::ConvTail& tail) {
  constexpr std::size_t kIn = kRifeHeldFeatures;
  constexpr std::size_t kOut = 4;
  if (tail.in_channels != kRifeHeldFeatures || tail.out_channels != static_cast<int>(kOut) ||
      tail.weights.size() != kIn * kOut * 16 || tail.bias.size() != kOut)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: encoder's tail {} → {} outside its kernel", tail.in_channels,
                              tail.out_channels));
  KernelWeights out{.weights = {}, .bias = tail.bias};
  out.weights.reserve(tail.weights.size());
  // The pixel (dy, dx) reads the feature (ty, tx) of its corner at the weight ky = 2 + dy - 2·ty.
  for (std::size_t tap = 0; tap < 4; ++tap)
    for (std::size_t two = 0; two < kIn / 2; ++two)
      for (std::size_t pixel = 0; pixel < 4; ++pixel)
        for (std::size_t w = 0; w < 2 * kOut; ++w) {
          const std::size_t c = (2 * two) + (w / kOut);
          const std::size_t ky = 2 + (pixel >> 1) - (2 * (tap >> 1));
          const std::size_t kx = 2 + (pixel & 1) - (2 * (tap & 1));
          out.weights.push_back(
              kernels::ref::float_to_half(tail.weights[((((c * kOut) + (w % kOut)) * 4 + ky) * 4) + kx]));
        }
  return out;
}

Done record_rife_fused_encoding_held(PipelineCache& pipelines, Recorder& recorder,
                                     const RifeTextures& textures, unsigned slot, const BufferView& image,
                                     const BufferView& feature, const TakenWeights& weights,
                                     std::uint32_t groups) {
  const std::array push{u32(textures.height()), u32(textures.width())};
  const std::array buffers{image, feature, weights.weights(), weights.bias()};
  const auto stored = textures.stored_image(slot);
  return launch(pipelines, recorder, "rife_fused_encoding_held", {}, buffers,
                {.key = textures.key(), .stored = stored, .sampled = {}}, detail::bytes_of(push), groups);
}

// --- The ends ---

std::optional<RifeHeldEndCut> rife_held_end_cut(const net::Target& target, int channels) {
  constexpr std::uint32_t kMost = 192;  // channels, of the first block
  const std::uint32_t lanes = u32(channels);
  // The rows of F, then what the teams hand each other.
  const std::uint32_t shared = ((4 * ((6 * ((lanes / 8) + 4)) + 1)) + (2 * lanes)) * 16 + (2 * lanes * 4);
  if (!rife_holds_weights(target) || channels <= 0 || lanes % kTeam != 0 || lanes > kMost ||
      lanes > target.max_workgroup_invocations || shared > target.max_shared_memory)
    return std::nullopt;
  constexpr std::uint32_t kAtOnce = 256;  // invocations of a unit
  // Without the images to warp, the end of the network runs faster by more groups, and slower with them (T4,
  // by 256 invocations then by 384: 0.70 and 0.53 ms; 1.34 and 1.67).
  constexpr std::uint32_t kMotionAtOnce = 384;
  const std::uint32_t groups = units_of(target) * std::max(1U, kAtOnce / lanes);
  return RifeHeldEndCut{.fours = groups / 2 * 2,
                        .fives = groups,
                        .motion = units_of(target) * std::max(1U, kMotionAtOnce / lanes)};
}

std::expected<KernelWeights, Refusal> rife_held_end_weights(const net::ConvTail& tail) {
  const auto ci = static_cast<std::size_t>(tail.in_channels);
  const auto co = static_cast<std::size_t>(tail.out_channels);
  const std::array last{kLastValues};
  const bool all = tail.out_channels == kernels::kFusedOutChannels;
  const std::size_t values = co / 4;
  if (tail.in_channels <= 0 || ci % kTeam != 0 || (!all && values != kLastValues) || co % 4 != 0 ||
      tail.weights.size() != ci * co * 16 || tail.bias.size() != co)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("fused RIFE: tail {} → {} outside the held ends", ci, co));
  // A pair of classes: the phase (py, px) of Y and the row a of the DepthToSpace, of which b is the column;
  // tap (ty, tx): the point of F shifted by py - ty, at weight ky = 2·ty + 1 - py.
  const auto channel = [](std::size_t value, std::size_t pair, std::size_t b) {
    return (4 * value) + (2 * (pair & 1)) + b;
  };
  KernelWeights out;
  out.weights.resize(kTaps * kEach * values * ci * 2);
  std::size_t first = 0;  // of the values of a group
  for (const std::size_t count : all ? std::span<const std::size_t>(kValues) : std::span(last)) {
    for (std::size_t lane = 0; lane < ci; ++lane) {
      const std::size_t pair = lane / 4 % kPairs;
      const std::size_t py = pair >> 2;
      const std::size_t px = pair >> 1 & 1;
      for (std::size_t held = 0; held < kTaps * kEach * count; ++held) {
        const std::size_t tap = held / count / kEach;
        const std::size_t c = (lane / kTeam * kTeam) + (lane % 4 * kEach) + (held / count % kEach);
        const std::size_t ky = (2 * (tap >> 1)) + 1 - py;
        const std::size_t kx = (2 * (tap & 1)) + 1 - px;
        const std::size_t word = ((((first * kTaps * kEach / 4) + (held / 4)) * ci) + lane) * 4 + (held % 4);
        for (std::size_t b = 0; b < 2; ++b) {
          const std::size_t o = channel(first + (held % count), pair, b);
          out.weights[(word * 2) + b] =
              kernels::ref::float_to_half(tail.weights[((((c * co) + o) * 4 + ky) * 4) + kx]);
        }
      }
    }
    first += count;
  }
  for (std::size_t pair = 0; pair < kPairs; ++pair)
    for (std::size_t v = 0; v < values; ++v)
      for (std::size_t b = 0; b < 2; ++b) out.bias.push_back(tail.bias[channel(v, pair, b)]);
  return out;
}

Done record_rife_fused_tables_held(PipelineCache& pipelines, Recorder& recorder, const BlockTable& table,
                                   const BufferView& feature, const TakenWeights& weights,
                                   const RifeHeldEndCut& cut) {
  const std::uint32_t lanes = u32(weights.channels);
  const std::array push{u32(table.height / 4), u32(table.width / 4)};
  const std::array buffers{feature, weights.weights(), weights.bias()};
  const Images images{.key = table.key, .stored = table.stored, .sampled = {}};
  const auto run = [&](std::uint32_t values, std::uint32_t groups, DispatchOrder order) {
    const std::array constants{table.add && values == 4 ? 1U : 0U, values, lanes / 32, lanes};
    return launch(pipelines, recorder, "rife_fused_tables_held", constants, buffers, images,
                  detail::bytes_of(push), groups, order);
  };
  if (auto ok = run(4, cut.fours, DispatchOrder::AfterPrevious); !ok) return ok;
  // Its images are not those of the first launch.
  return run(5, cut.fives, DispatchOrder::BesidePrevious);
}

Done record_rife_fused_finish_held(PipelineCache& pipelines, Recorder& recorder, const BufferView& input,
                                   const RifeTextures& textures, const BufferView& feature,
                                   const TakenWeights& weights, const RifeEnd& end,
                                   const RifeHeldEndCut& cut) {
  if (weights.channels != kRifeHeldFinishChannels || (!end.motion && end.warp != kernels::RifeWarp::Bilinear))
    return refuse(RefusalCode::InputMismatch, "fused RIFE: held end of the network refused");
  const std::array constants{end.motion ? 1U : 0U, 0U, u32(kRifeTables)};
  const std::array push{u32(textures.height()), u32(textures.width()), u32(textures.height() / 4),
                        u32(textures.width() / 4)};
  const std::array buffers{
      input, feature, end.first, end.motion ? end.mask : end.first, weights.weights(), weights.bias()};
  const auto sampled = textures.flows();
  return launch(pipelines, recorder, "rife_fused_finish_held", constants, buffers,
                {.key = textures.key(), .stored = {}, .sampled = sampled}, detail::bytes_of(push),
                end.motion ? cut.motion : cut.fives);
}

}  // namespace kirari::gpu::vk
