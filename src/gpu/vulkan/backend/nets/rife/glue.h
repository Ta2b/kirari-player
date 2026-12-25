// The glue of a block of fused RIFE in one launch, on cooperative matrices
// (shaders/rife_fused_glue_matrix.comp): the input of the block, read through the texture units, and its
// first Conv, which nothing leaves the kernel between.
#pragma once

#include <expected>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/entry.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/rife/textures.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk {

// For the first Conv of block k, of `channels` outputs.
EntryCut rife_glue_cut(const net::Target& target, int k, int channels);

// The weights of the first Conv of a block (entry_weights). The inputs are in the order of the kernel: the
// images, their encodings and the instant, then the attributes, the flow and the mask. Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> rife_glue_weights(const net::ConvHead& head, bool columns);

// The glue of block k, and its first Conv written into head in Nhwc16.
Done record_rife_fused_glue_matrix(PipelineCache& pipelines, Recorder& recorder,
                                   const kernels::RifeFusedPlan& plan, int k, const BufferView& input,
                                   const RifeTextures& textures, unsigned first, const TakenWeights& weights,
                                   const BufferView& head, const EntryCut& cut);

}  // namespace kirari::gpu::vk
