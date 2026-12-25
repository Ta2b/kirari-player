// The end of a block of fused RIFE in one launch, on cooperative matrices (shaders/rife_fused_corners.glsl):
// its last layer, a ConvTranspose, then the texels that the glues sample or, for the last block of the motion
// variant, the flow and the mask of the call.
#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string_view>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/rife/textures.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

// How the kernel is cut on a device.
struct RifeEndCut {
  std::uint32_t outs = 1;        // tiles of sixteen outputs of a subgroup
  std::uint32_t split = 1;       // subgroups that share them: 1 or 2
  std::uint32_t shares = 4;      // subgroups, or pairs of them, of a group, each with its own outputs
  std::uint32_t groups = 32;     // that share the image: each reads one row more than its own
  bool weights_columns = false;  // the tiles of the weights stored in columns
  net::MatrixForm form = net::MatrixForm::Whole;
};
// For a last layer of `channels` inputs; motion: the end of the network, otherwise what a glue reads.
RifeEndCut rife_end_cut(const net::Target& target, int channels, bool motion);

// The weights of the last layer of a block in tiles of 16 × 16 halves, [input][output] or in columns, for
// each tile of outputs, feature around a corner and tile of inputs; then sixteen rows of the biases. tail:
// with the outputs of the flow and of the mask alone in the motion variant (kRifeLastYChannels). Refusal:
// ShapeInvalid.
std::expected<KernelWeights, Refusal> rife_end_weights(const net::ConvTail& tail, bool motion, bool columns);

// A kernel of shaders/rife_fused_corners.glsl, and what its launch has of its own.
struct RifeEndLaunch {
  std::string_view shader;   // its first form (net/matrix_form.h)
  bool motion = false;       // five values of a pixel, the flow and the mask, instead of thirteen
  std::uint32_t tables = 0;  // that hold the flows that it samples
  bool add = false;          // the flow adds to the one that the table holds
  std::span<const BufferView> written;
  detail::Textures images;
  int height = 0;  // of the pixels
  int width = 0;
};
// feature: left by the body of the block in Nhwc16.
Done record_rife_end(PipelineCache& pipelines, Recorder& recorder, const RifeEndLaunch& launch,
                     const BufferView& feature, const TakenWeights& weights, const RifeEndCut& cut);

// What a block found, from the features left by its body in Nhwc16, into table.
Done record_rife_fused_tables_matrix(PipelineCache& pipelines, Recorder& recorder, const BlockTable& table,
                                     const BufferView& feature, const TakenWeights& weights,
                                     const RifeEndCut& cut);
// The flow (4 planes) and the mask of the call, from the features of the last block and the tables of the
// others.
Done record_rife_fused_motion_matrix(PipelineCache& pipelines, Recorder& recorder,
                                     const RifeTextures& textures, const BufferView& feature,
                                     const TakenWeights& weights, const BufferView& flow,
                                     const BufferView& mask, const RifeEndCut& cut);

}  // namespace kirari::gpu::vk
