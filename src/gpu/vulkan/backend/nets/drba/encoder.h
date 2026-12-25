// The encoder of fused DistilDRBA in one launch, on cooperative matrices
// (shaders/drba_fused_encode_rows.comp): the four layers of an image reduced to a quarter and the texels that
// the glues sample, instead of a piece of the split and drba_fused_pack.comp, which exchange feature maps and
// an encoding through buffers.
#pragma once

#include <expected>
#include <optional>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/encoder.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

// Nothing on the devices that encoder_cut leaves out.
std::optional<EncoderCut> drba_encoder_cut(const net::Target& target);

// The weights for this cut, sixteen tiles after the common ones for the last layer (nets/encoder.h). Refusal:
// ShapeInvalid.
std::expected<KernelWeights, Refusal> drba_encoder_weights(const net::ConvEncoder& encoder,
                                                           const EncoderCut& cut);

// reduced: the image at a quarter of its size, height × width, in planes. texels: its encoding at this size,
// then at half of it (DrbaTextures::stored_encoding).
Done record_drba_fused_encode(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                              const BufferView& reduced, const TakenWeights& weights,
                              const EncoderTexels& texels, const EncoderCut& cut);

}  // namespace kirari::gpu::vk
