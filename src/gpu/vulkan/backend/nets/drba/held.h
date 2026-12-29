// The input of the last block of fused DistilDRBA and its first Conv in one launch
// (shaders/drba_fused_glue_held.comp), for the cards without cooperative matrices whose registers hold the
// weights of a layer (nets/rife/held.h), on packed float16 products and in float16 sums. In two parts, as the
// glues by teams (nets/drba/glue.h).
#pragma once

#include <cstdint>
#include <expected>
#include <optional>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/drba/glue.h"
#include "gpu/vulkan/backend/nets/drba/textures.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

// How the glue is cut on a device.
struct DrbaHeldGlueCut {
  std::uint32_t rounds = 1;   // of sums, from invocation to invocation (shaders/held_stride.glsl)
  std::uint32_t groups = 32;  // that share the rows of the output
};
// For a first Conv of `channels` outputs. Nothing: the device has other glues.
std::optional<DrbaHeldGlueCut> drba_held_glue_cut(const net::Target& target, int channels);

// The weights of a part in the order of the kernel (net/conv_held_stride.h), then the biases and the slope.
// Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> drba_held_glue_weights(const net::ConvHead& head, DrbaGluePart part,
                                                             const DrbaHeldGlueCut& cut);

// A part of the glue of the last block, image 0 of the trio in slot first. Images: writes kept, the sums of
// the images with the biases, laid out as the output. Instant: writes head, the output in Nhwc16.
Done record_drba_fused_glue_held(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                                 DrbaGluePart part, unsigned first, const DrbaGlueBuffers& buffers,
                                 const TakenWeights& weights, const DrbaHeldGlueCut& cut);

}  // namespace kirari::gpu::vk
