// The end of fused DistilDRBA: what its last block found, a quarter of the images, then the motion of the
// call at their size, or its image.
#pragma once

#include "core/types.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/rife/ends.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

// The flow and the mask that block 2 found (kernels/glsl/drba_fused_found.glsl): a table of each, or twice
// its output, which it stores by phase without matrices.
struct DrbaFound {
  BufferView flows;
  BufferView masks;
  bool phases = false;
};

// The last layer of block 2 on cooperative matrices (shaders/drba_fused_found_matrix.comp), from the features
// left by its body in Nhwc16, into the tables of a network on images of height × width. tail:
// rife_end_weights for the motion.
Done record_drba_fused_found_matrix(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                    const BufferView& feature, const TakenWeights& tail,
                                    const DrbaFound& found, const RifeEndCut& cut);

// The motion: the flow in 4 planes of height × width, the mask in one.
Done record_drba_fused_motion(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                              const DrbaFound& found, const BufferView& flow, const BufferView& mask);
// The image, 3 planes, that this motion gives from the inputs of the network.
Done record_drba_fused_image(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                             const DrbaFound& found, const BufferView& pair01, const BufferView& pair12,
                             const BufferView& image);

}  // namespace kirari::gpu::vk
