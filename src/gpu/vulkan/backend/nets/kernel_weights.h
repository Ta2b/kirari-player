// The weights that a kernel of a fused engine (RIFE, DistilDRBA) takes from a piece of the split: the first
// Conv of a block, that its glue computes, its final ConvTranspose, or the whole encoder.
#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

// The weights of a layer in the order in which a kernel reads them, in float16 (bits), then its biases in
// float (over 16 rows for the matrices, the start of their sums), followed by the kernel's constants.
struct KernelWeights {
  std::vector<std::uint16_t> weights;
  std::vector<float> bias;
};
// The same on the device.
struct TakenWeights {
  std::optional<Buffer> buffer;  // nothing: the piece keeps its own
  VkDeviceSize bias_offset = 0;
  int channels = 0;  // those of the Conv's output, or of F, the input of the ConvTranspose
  BufferView weights() const;
  BufferView bias() const;
};
// Refusal: that of host, those of the allocation and of the upload.
std::expected<TakenWeights, Refusal> take_weights(VkContext& context, MemoryAllocator& memory,
                                                  const std::expected<KernelWeights, Refusal>& host,
                                                  int channels);

}  // namespace kirari::gpu::vk
