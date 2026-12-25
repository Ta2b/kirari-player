#include "gpu/vulkan/backend/nets/tfix/steps.h"

#include <cstddef>
#include <span>
#include <string_view>

#include "gpu/vulkan/backend/nets/tfix/entry.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"

namespace kirari::gpu::vk {
namespace {

using kernels::kTfixCenter;
using kernels::kTfixLevels;
using kernels::kTfixSupports;

std::uint32_t u32(std::int64_t v) {
  return static_cast<std::uint32_t>(v);
}

std::array<std::uint32_t, 3> groups_of(int width, int height, std::uint32_t across = detail::kGroup,
                                       std::uint32_t down = detail::kGroup) {
  return {detail::groups_for(u32(width), across), detail::groups_for(u32(height), down), 1};
}

// Launches that write apart: the first one waits for what comes before, the others go beside it.
DispatchOrder order_of(int launch) {
  return launch == 0 ? DispatchOrder::AfterPrevious : DispatchOrder::BesidePrevious;
}

struct SizePush {
  std::int32_t height;
  std::int32_t width;
};

struct LevelPush {
  std::int32_t height;
  std::int32_t width;
  std::int32_t level;
};

const TfixFrame& centre_of(const TfixWindow& window) {
  return window.frames[static_cast<std::size_t>(kTfixCenter)];
}
const TfixFrame& support_of(const TfixWindow& window, int support) {
  const int frame = kernels::kTfixSupportFrame[static_cast<std::size_t>(support)];
  return window.frames[static_cast<std::size_t>(frame)];
}

}  // namespace

TfixShape tfix_shape(const TfixWindow& window, int support, int level) {
  const auto [height, width, half] = window.size;
  // Where the head finds this support, among those that it takes at once.
  const std::int64_t beside = support % kernels::tfix_head_supports(height, width, window.hwc) *
                              kernels::tfix_conf_in(height, width, window.hwc);
  TfixShape s{.height = height,
              .width = width,
              .support = support,
              .level = level,
              .conf_in = u32(static_cast<std::int64_t>(window.layout.conf_in) + beside),
              .moved = u32(static_cast<std::int64_t>(window.layout.moved)),
              .conf_out = u32(static_cast<std::int64_t>(window.layout.conf_out))};
  for (int l = 0; l < kTfixLevels; ++l) {
    const auto i = static_cast<std::size_t>(l);
    const kernels::TfixDims x = kernels::tfix_level(l, height, width);
    const kernels::TfixDims y = kernels::tfix_block_y(l, height, width);
    s.x[i] = u32(static_cast<std::int64_t>(window.layout.x[i]));
    s.y[i] = u32(static_cast<std::int64_t>(window.layout.y[i]));
    s.lh[i] = x.height;
    s.lw[i] = x.width;
    s.yh[i] = y.height;
    s.yw[i] = y.width;
  }
  return s;
}

// --- The encoder ---

Done record_tfix_fused_image(PipelineCache& pipelines, Recorder& recorder, const TfixSize& size,
                             const BufferView& rgb, const BufferView& planes, const TfixFrame& frame) {
  recorder.hold(frame.images);
  const SizePush push{size.height, size.width};
  const std::array constants{size.half ? 1U : 0U};
  const std::array stored{frame.stored(TfixPart::Image)};
  return detail::run_textured(pipelines, recorder, "tfix_fused_image", Precision::F32, constants,
                              std::array{rgb, planes}, {.key = frame.key, .stored = stored, .sampled = {}},
                              detail::bytes_of(push), groups_of(size.width, size.height));
}

Done record_tfix_fused_encoded(PipelineCache& pipelines, Recorder& recorder, const TfixSize& size,
                               const BufferView& planes, const ImageViews& features, const TfixFrame& frame) {
  const SizePush half{size.height / 2, size.width / 2};
  const std::array stored{features.stored};
  return detail::run_textured(pipelines, recorder, "tfix_fused_encoded", Precision::F32, {},
                              std::array{planes}, {.key = frame.key, .stored = stored, .sampled = {}},
                              detail::bytes_of(half), groups_of(half.width, half.height));
}

Done record_tfix_fused_levels(PipelineCache& pipelines, Recorder& recorder, const TfixSize& size,
                              const ImageViews& features, const TfixFrame& frame) {
  recorder.hold(frame.images);
  const std::array stored{frame.stored(TfixPart::Colours4), frame.stored(TfixPart::Traits4),
                          frame.stored(TfixPart::Colours2), frame.stored(TfixPart::Traits2)};
  const std::array sampled{frame.sampled(TfixPart::Image), features.sampled};
  const detail::Textures images{
      .key = frame.key, .stored = stored, .sampled = sampled, .zeros_outside = true};
  for (int level = 0; level < kTfixLevels; ++level) {
    const LevelPush push{size.height, size.width, level};
    const kernels::TfixDims to = kernels::tfix_level(level, size.height, size.width);
    if (auto ok = detail::run_textured(pipelines, recorder, "tfix_fused_levels", Precision::F32, {},
                                       std::array{frame.coarse}, images, detail::bytes_of(push),
                                       groups_of(to.width, to.height), order_of(level));
        !ok)
      return ok;
  }
  return {};
}

// --- The window ---

Done record_tfix_fused_first(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window) {
  const kernels::TfixDims to = kernels::tfix_level(0, window.size.height, window.size.width);
  const std::array constants{window.hwc};
  for (int k = 0; k < kTfixSupports; ++k) {
    const TfixShape push = tfix_shape(window, k, 0);
    const std::array buffers{window.zone, centre_of(window).coarse, support_of(window, k).coarse};
    if (auto ok = detail::run(pipelines, recorder, "tfix_fused_first", Precision::F32, constants, buffers, {},
                              detail::bytes_of(push), groups_of(to.width, to.height), order_of(k));
        !ok)
      return ok;
  }
  return {};
}

Done record_tfix_fused_glue(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window,
                            int block) {
  const kernels::TfixDims to = kernels::tfix_level(block, window.size.height, window.size.width);
  const TfixPart colours = block == 1 ? TfixPart::Colours4 : TfixPart::Colours2;
  const TfixPart traits = block == 1 ? TfixPart::Traits4 : TfixPart::Traits2;
  const TfixFrame& centre = centre_of(window);
  recorder.hold(centre.images);
  const std::array constants{window.hwc};
  for (int k = 0; k < kTfixSupports; ++k) {
    const TfixFrame& support = support_of(window, k);
    recorder.hold(support.images);
    const TfixShape push = tfix_shape(window, k, block);
    const std::array sampled{centre.sampled(colours), centre.sampled(traits), support.sampled(colours),
                             support.sampled(traits)};
    if (auto ok = detail::run_textured(
            pipelines, recorder, "tfix_fused_glue", Precision::F32, constants, std::array{window.zone},
            {.key = centre.key, .stored = {}, .sampled = sampled, .zeros_outside = true},
            detail::bytes_of(push), groups_of(to.width, to.height), order_of(k));
        !ok)
      return ok;
  }
  return {};
}

Done record_tfix_fused_conf(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window,
                            int support) {
  constexpr std::uint32_t kTile = 14;  // the points of a group, tfix_fused_conf.comp
  const kernels::TfixDims to = kernels::tfix_level(2, window.size.height, window.size.width);
  const TfixFrame& centre = centre_of(window);
  const TfixFrame& moved = support_of(window, support);
  recorder.hold(centre.images);
  recorder.hold(moved.images);
  const TfixShape push = tfix_shape(window, support, 2);
  const int supports = kernels::tfix_head_supports(window.size.height, window.size.width, window.hwc);
  const std::array constants{window.hwc};
  // The flow that block 2 was given, from the zone or from an image: any one holds its place otherwise.
  const VkImageView flow =
      window.found != nullptr ? window.found->sampled(2, support).front() : centre.sampled(TfixPart::Traits2);
  const std::array sampled{centre.sampled(TfixPart::Colours2), centre.sampled(TfixPart::Traits2),
                           moved.sampled(TfixPart::Traits2), moved.sampled(TfixPart::Image), flow};
  return detail::run_textured(
      pipelines, recorder, "tfix_fused_conf", Precision::F32, constants, std::array{window.zone},
      {.key = centre.key, .stored = {}, .sampled = sampled, .zeros_outside = true}, detail::bytes_of(push),
      groups_of(to.width, to.height, kTile, kTile), order_of(support % supports));
}

Done record_tfix_fused_blend(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window,
                             const BufferView& rgb, const BufferView& stable, const ImageViews& change) {
  const TfixShape push = tfix_shape(window, 0, 2);
  // Of blocks of two pixels by two.
  const std::array<std::uint32_t, 3> groups = groups_of(window.size.width / 2, window.size.height / 2, 16, 8);
  const std::array constants{window.hwc};
  std::array<VkImageView, kernels::kTfixFrames> sampled{};
  for (std::size_t i = 0; i < sampled.size(); ++i) {
    recorder.hold(window.frames[i].images);
    sampled[i] = window.frames[i].sampled(TfixPart::Image);
  }
  const std::uintptr_t key = window.frames.front().key;
  if (!window.size.half) {
    return detail::run_textured(pipelines, recorder, "tfix_fused_blend", Precision::F32, constants,
                                std::array{window.zone, rgb, stable},
                                {.key = key, .stored = {}, .sampled = sampled, .zeros_outside = true},
                                detail::bytes_of(push), groups);
  }
  const std::array stored{change.stored};
  if (auto ok = detail::run_textured(
          pipelines, recorder, "tfix_fused_blend_half", Precision::F32, constants, std::array{window.zone},
          {.key = key, .stored = stored, .sampled = sampled, .zeros_outside = true}, detail::bytes_of(push),
          groups);
      !ok)
    return ok;
  const SizePush size{window.size.height, window.size.width};
  const std::array enlarged{change.sampled};
  return detail::run_textured(pipelines, recorder, "tfix_fused_carry", Precision::F32, {},
                              std::array{rgb, stable}, {.key = key, .stored = {}, .sampled = enlarged},
                              detail::bytes_of(size), groups_of(size.width, size.height));
}

}  // namespace kirari::gpu::vk
