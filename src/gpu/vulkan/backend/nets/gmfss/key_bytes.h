// The keys of a block's two attentions in 8 bits (kernels/glsl/gmflow_keys_matrix.comp), for the transformers
// that compare them with matrix units: RTX cards (transformer_matrix.h) and RDNA 4 (transformer_columns.h).
#pragma once

#include <cstddef>
#include <cstdint>

#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/backend/nets/gmfss/tiled_scales.h"
#include "gpu/vulkan/compute/context.h"
#include "kernels/spec/gmflow_windows.h"

namespace kirari::gpu::vk::gmflow {

inline constexpr VkDeviceSize kKeyBytes = VkDeviceSize{272} * 16;  // of a tile: gmflow_matrix.glsl, kKeyLines

inline VkDeviceSize key_bytes(const TiledScale& scale) {
  return scale.rows / kernels::gmflow::kTile * kKeyBytes;
}

// Writes the keys of the tokens cut by windows, about the centre of the block, and zeros in their padding. At
// most `groups` side by side, each taking the tiles that are left.
void write_key_bytes(Chain& chain, const VkContext& context, const TiledWindows& windows,
                     std::uint32_t images, const BufferView& tokens, const BufferView& centre,
                     const BufferView& keys, std::uint32_t groups);

}  // namespace kirari::gpu::vk::gmflow
