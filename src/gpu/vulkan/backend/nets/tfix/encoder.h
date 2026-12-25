// The encoder of fused TemporalFix in one launch, on cooperative matrices
// (shaders/tfix_fused_encode_rows.comp): its four layers, the texels of the image that the network sees and
// those of its features, instead of a piece of the split and a kernel on each side of it, which exchange
// feature maps through buffers.
#pragma once

#include <expected>
#include <optional>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/encoder.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/tfix/steps.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

// Nothing when no kernel runs on this device or takes these layers: the piece stays.
std::optional<EncoderCut> tfix_encoder_cut(const net::Target& target, const net::ConvTraits& encoder);

// The weights in the tiles that the kernel reads (nets/encoder.h). Of the last layer, a tile per column of
// taps, whose outputs are the four features of the row above that of the inputs, of this row, then of the one
// below. Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> tfix_encoder_weights(const net::ConvTraits& encoder, bool columns);

// The image of the frame, from the working image, and its features in float16, half the network's size.
Done record_tfix_fused_encode(PipelineCache& pipelines, Recorder& recorder, const TfixSize& size,
                              const BufferView& rgb, const ImageViews& features, const TfixFrame& frame,
                              const TakenWeights& weights, const EncoderCut& cut);

}  // namespace kirari::gpu::vk
