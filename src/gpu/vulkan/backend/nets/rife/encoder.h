// The encoder of fused RIFE in one launch, on cooperative matrices (shaders/rife_fused_encode_rows.comp, or
// rife_fused_encode_matrix.comp): the four layers of an image and the texels that the glues sample, instead
// of a piece of the split and rife_fused_pack.comp, which exchange feature maps and an encoding at full
// resolution through buffers.
#pragma once

#include <cstdint>
#include <expected>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/encoder.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/rife/textures.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

// The kernel of a device and how it is cut.
struct RifeEncoderCut {
  EncoderCut strips;
  bool rows =
      false;  // rife_fused_encode_rows.comp (nets/encoder.h); otherwise the older kernel, in float sums
  std::uint32_t split = 1;  // of the older one: subgroups that share the layers of sixteen features, 1 or 2
};
RifeEncoderCut rife_encoder_cut(const net::Target& target);

// The weights in tiles of 16 × 16 halves, [input][output] or in columns. Of the older kernel: two for the
// first layer, whose inputs are the 27 values of its window (row, column, colour), then zeros; nine for each
// of the next two, by taps. Of either: four for the last one, by features, of the outputs of the four pixels
// around a corner. Then the biases of the four layers, 16 values each, and the slope. Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> rife_encoder_weights(const net::ConvEncoder& encoder,
                                                           const RifeEncoderCut& cut);

// An image (3 planes) and its encoding stored into a slot of textures.
Done record_rife_fused_encode(PipelineCache& pipelines, Recorder& recorder, const RifeTextures& textures,
                              unsigned slot, const BufferView& image, const TakenWeights& weights,
                              const RifeEncoderCut& cut);

}  // namespace kirari::gpu::vk
