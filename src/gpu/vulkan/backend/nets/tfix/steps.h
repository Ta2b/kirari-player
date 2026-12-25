// The kernels around the convolutions of fused TemporalFix (kernels/glsl/tfix_fused_*.comp,
// docs/temporalfix.md), recorded one by one: the engines join them to their pieces (fused_engine.h), a test
// runs each alone against kernels/ref/tfix_fused.h.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "gpu/vulkan/backend/nets/tfix/frames.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::vk {

// The network, on images twice larger at half size.
struct TfixSize {
  int height = 0;
  int width = 0;
  bool half = false;
};

// --- The encoder ---

// The image that the network sees, from the working image: in the frame, and at half size in planes for the
// encoder's piece. At full size, the piece reads the working image, and planes only has to be a buffer.
Done record_tfix_fused_image(PipelineCache& pipelines, Recorder& recorder, const TfixSize& size,
                             const BufferView& rgb, const BufferView& planes, const TfixFrame& frame);
// What the piece returned, kTfixTraits planes of half the network's size, in an image of this size in
// float16.
Done record_tfix_fused_encoded(PipelineCache& pipelines, Recorder& recorder, const TfixSize& size,
                               const BufferView& planes, const ImageViews& features, const TfixFrame& frame);
// The three levels of the frame, from its image and from these features.
Done record_tfix_fused_levels(PipelineCache& pipelines, Recorder& recorder, const TfixSize& size,
                              const ImageViews& features, const TfixFrame& frame);

// --- The window ---

class TfixFound;  // nets/tfix/entry.h

struct TfixWindow {
  TfixSize size;
  kernels::TfixLayout layout;
  unsigned hwc = 0;  // the inputs that the pieces read per pixel (kernels::tfix_layout)
  BufferView zone;
  std::array<TfixFrame, kernels::kTfixFrames> frames;
  const TfixFound* found = nullptr;  // under kernels::kTfixOwnEntries
};

// The push block of the kernels of a window (kernels/glsl/tfix_fused.glsl, Shape), for a support and a level.
struct TfixShape {
  std::int32_t height = 0;
  std::int32_t width = 0;
  std::int32_t support = 0;
  std::int32_t level = 0;
  std::array<std::uint32_t, kernels::kTfixLevels> x{};
  std::array<std::uint32_t, kernels::kTfixLevels> y{};
  std::uint32_t conf_in = 0;  // of this support
  std::uint32_t moved = 0;
  std::uint32_t conf_out = 0;
  std::array<std::int32_t, kernels::kTfixLevels> lh{};
  std::array<std::int32_t, kernels::kTfixLevels> lw{};
  std::array<std::int32_t, kernels::kTfixLevels> yh{};
  std::array<std::int32_t, kernels::kTfixLevels> yw{};
};
static_assert(sizeof(TfixShape) == std::size_t{25} * 4);
TfixShape tfix_shape(const TfixWindow& window, int support, int level);

// The input of a block, for the six supports: that of block 0, then those of blocks 1 and 2, from the output
// of the block before.
Done record_tfix_fused_first(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window);
Done record_tfix_fused_glue(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window,
                            int block);
// The input of the confidence head for a support, and what the blend reads again. A head that takes several
// supports at once (kernels::tfix_head_supports) needs them one after the other, from the first one on.
Done record_tfix_fused_conf(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window,
                            int support);
// The stabilized image, from the middle one, both at the working size. change: at half size, an image of the
// network's size in float16.
Done record_tfix_fused_blend(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window,
                             const BufferView& rgb, const BufferView& stable, const ImageViews& change);

}  // namespace kirari::gpu::vk
