// The encoder of fused RIFE in one launch, on cooperative matrices (shaders/rife_fused_encode_matrix.comp):
// the four layers of an image and the texels that the glues sample, instead of a piece of the split and
// rife_fused_pack.comp, which exchange feature maps and an encoding at full resolution through buffers.
#pragma once

#include <cstdint>
#include <expected>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/rife/textures.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

// How the kernel is cut on a device.
struct RifeEncoderCut {
  std::uint32_t teams = 8;       // the strips of the image: 16 · teams features wide
  std::uint32_t split = 1;       // subgroups that share the layers of sixteen features: 1 or 2
  std::uint32_t groups = 32;     // that share the image: each makes nine rows more than its own
  bool weights_columns = false;  // the tiles of the weights stored in columns
  net::MatrixForm form = net::MatrixForm::Whole;
};
RifeEncoderCut rife_encoder_cut(const net::Target& target);

// The weights in tiles of 16 × 16 halves, [input][output] or in columns: two for the first layer, whose
// inputs are the 27 values of its window (row, column, colour), then zeros; nine for each of the next two, by
// taps; four for the last one, by features, of the outputs of the four pixels around a corner. Then the
// biases of the four layers, 16 values each, and the slope. Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> rife_encoder_weights(const net::ConvEncoder& encoder, bool columns);

// An image (3 planes) and its encoding stored into a slot of textures.
Done record_rife_fused_encode_matrix(PipelineCache& pipelines, Recorder& recorder,
                                     const RifeTextures& textures, unsigned slot, const BufferView& image,
                                     const TakenWeights& weights, const RifeEncoderCut& cut);

}  // namespace kirari::gpu::vk
