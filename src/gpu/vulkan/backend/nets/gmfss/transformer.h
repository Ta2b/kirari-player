// GMFlow's transformer (arXiv 2111.13680) as GmfssFlow plays it: six blocks, each a self-attention, a
// cross-attention and a dense network, with the same weights at both scales. The kernels that every card runs
// (kernels/glsl/gmflow_attention.comp, gmflow_mlp.comp), or those on matrix units (transformer_matrix.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>

#include "core/types.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"

namespace kirari::gpu::vk {

class GmflowTransformer {
 public:
  // What the blocks of a scale write.
  struct Zones {
    BufferView tokens;   // what enters each block, and what the last one leaves
    BufferView turned;   // out of the self-attention
    BufferView message;  // out of the cross-attention
    BufferView keys;     // empty if the kernels keep none
  };
  // Their bytes; the first three zones have the same.
  struct Room {
    VkDeviceSize tokens = 0;
    VkDeviceSize keys = 0;
  };
  // Where the first block of a scale looks for its tokens: the place of each token of an image, the images
  // being stride places apart. The last block leaves them row by row in the image.
  struct Entry {
    BufferView places;
    std::uint32_t stride = 0;
  };

  GmflowTransformer() = default;
  virtual ~GmflowTransformer() = default;
  GmflowTransformer(const GmflowTransformer&) = delete;
  GmflowTransformer& operator=(const GmflowTransformer&) = delete;

  virtual Room room(std::size_t scale) const = 0;
  virtual Entry entry(std::size_t scale) const = 0;
  // The blocks [first, last[ of a scale.
  virtual Done record(Recorder& recorder, PipelineCache& pipelines, std::size_t scale, const Zones& zones,
                      std::size_t first, std::size_t last) const = 0;
};

// By the kernels that every card runs. Refused: those of the allocation.
std::expected<std::unique_ptr<GmflowTransformer>, Refusal> portable_transformer(VkContext& context,
                                                                                MemoryAllocator& memory,
                                                                                const GmflowNet& net,
                                                                                const GmflowScales& scales);

// What the kernels that make the tokens of a scale know of it (gmflow_tokens.comp, gmflow_quarter.comp).
struct EntryPush {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t window_width;
  std::uint32_t window_height;
  std::uint32_t stride;
};
EntryPush entry_push(const GmflowScale& scale, const GmflowTransformer::Entry& entry);

// The features of a scale's images, planes that the backbone left, as the tokens that enter its first block:
// with the positions of a token in its window (flow_weights.h), where entry says (gmflow_tokens.comp).
Done record_entry(Recorder& recorder, PipelineCache& pipelines, const GmflowScale& scale,
                  const GmflowTransformer::Entry& entry, const BufferView& planes,
                  const BufferView& positions, const BufferView& tokens);

}  // namespace kirari::gpu::vk
