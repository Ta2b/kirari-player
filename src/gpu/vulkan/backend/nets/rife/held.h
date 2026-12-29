// The kernels of fused RIFE for the cards without cooperative matrices whose registers hold the weights of a
// layer from the first row of a group to its last, on packed float16 products and in float16 sums: the glue
// of the last block with its first Conv (shaders/rife_fused_glue_held.comp), and the final ConvTranspose of a
// block or of the encoder with what follows it, the texels that the glues sample or the end of the network
// (shaders/held_corners.glsl, shaders/rife_fused_encoding_held.comp).
#pragma once

#include <cstdint>
#include <expected>
#include <optional>

#include "core/types.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/rife/textures.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk {

// The devices whose measurements took these kernels: NVIDIA's cards without cooperative matrices.
bool rife_holds_weights(const net::Target& target);
// The device as an engine that has them sees it: their float16 sums are not for the strict setting.
net::Target rife_held_target(const net::Target& device, bool strict);
// The same for RIFE, whose last kernel wins on Turing even beside matrices where it makes the image: 0.83 ms
// on a T4, RIFE 4.25 at 1080p, and 1.01 through them.
net::Target rife_target(const DeviceProfile& device, bool subgroup_shuffle, bool strict);

// How the glue is cut on a device.
struct RifeHeldGlueCut {
  std::uint32_t rounds = 1;   // of sums, from invocation to invocation (shaders/held_stride.glsl)
  std::uint32_t groups = 32;  // that share the rows of the output
};
// For a first Conv of `channels` outputs. Nothing: the device plays rife_fused_glue_conv.comp.
std::optional<RifeHeldGlueCut> rife_held_glue_cut(const net::Target& target, int channels);

// The weights of the first Conv in the order of the kernel (net/conv_held_stride.h), its biases and the
// slope. Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> rife_held_glue_weights(const net::ConvHead& head,
                                                             const RifeHeldGlueCut& cut);

// The glue of the last block, and its first Conv written into head in Nhwc16.
Done record_rife_fused_glue_held(PipelineCache& pipelines, Recorder& recorder,
                                 const kernels::RifeFusedPlan& plan, const BufferView& input,
                                 const RifeTextures& textures, unsigned first, const TakenWeights& weights,
                                 const BufferView& head, const RifeHeldGlueCut& cut);

// The channels that the last layer of the encoder takes, and gives.
inline constexpr int kRifeHeldFeatures = 16;
// The groups that share its rows.
std::uint32_t rife_held_encoding_groups(const net::Target& target);
// Its weights in the order of the kernel, [tap (ty, tx)][two channels][pixel (dy, dx)][channel][output], for
// the pixels around a corner between four features; then its biases. Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> rife_held_encoding_weights(const net::ConvTail& tail);
// An image (3 planes) and its encoding, from the features that the encoder's piece left in Nhwc16, into a
// slot of textures.
Done record_rife_fused_encoding_held(PipelineCache& pipelines, Recorder& recorder,
                                     const RifeTextures& textures, unsigned slot, const BufferView& image,
                                     const BufferView& feature, const TakenWeights& weights,
                                     std::uint32_t groups);

// The groups of an end, which share the rows of F: those that make four values of each pixel, half of them
// the flow, the others the next four, and those that make five. end: those of the end of the network, of four
// strips each.
struct RifeHeldEndCut {
  std::uint32_t fours = 32;
  std::uint32_t fives = 32;
  std::uint32_t end = 32;
};
// For F of `channels`. Nothing: the device plays the other kernels.
std::optional<RifeHeldEndCut> rife_held_end_cut(const net::Target& target, int channels);

// The weights of a tail in the order of the kernels: for each group of values (the five of the last block, or
// four, four and five), [four consecutive registers][invocation], of an invocation [tap][channel of its
// eight][value], for the two classes of pixels that it computes; then the biases, [pair of classes][value].
// Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> rife_held_end_weights(const net::ConvTail& tail);

// What a block found, from F left by its body in Nhwc16, into table.
Done record_rife_fused_tables_held(PipelineCache& pipelines, Recorder& recorder, const BlockTable& table,
                                   const BufferView& feature, const TakenWeights& weights,
                                   const RifeHeldEndCut& cut);

struct RifeEnd;  // nets/rife/fused_engine.h
// The channels of F of the last block that the end of the network takes.
inline constexpr int kRifeHeldFinishChannels = 32;
// The end of the network, from F of the last block and the flows of the others; the images warped by bilinear
// blends.
Done record_rife_fused_finish_held(PipelineCache& pipelines, Recorder& recorder, const BufferView& input,
                                   const RifeTextures& textures, const BufferView& feature,
                                   const TakenWeights& weights, const RifeEnd& end,
                                   const RifeHeldEndCut& cut);

}  // namespace kirari::gpu::vk
