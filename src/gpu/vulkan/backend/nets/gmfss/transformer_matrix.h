// GMFlow's transformer (transformer.h) on the matrix units of NVIDIA's cards, by the kernels
// gmflow_*_matrix.comp; the counterpart of nets/gmflow, CUDA backend.
//
// Tokens are compared by tiles of 32, those of a window side by side (kernels/spec/gmflow_windows.h): plain
// and shifted windows do not have the same order, and the dense network that ends a block puts its tokens
// where the next one looks for them. The keys are the tokens themselves in 8 bits; a group keeps to its
// processor and takes tiles of queries one after the other, their keys going round in shared memory.
#pragma once

#include <expected>
#include <memory>

#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/backend/nets/gmfss/transformer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"

namespace kirari::gpu::vk {

// Without DeviceProfile::matrix_lanes, that of transformer_columns.h. Refused: FeatureUnavailable (a card or
// a driver without products for either), ModelMismatch (another hidden layer, or a block whose two attentions
// do not have the same windows), those of the allocation.
std::expected<std::unique_ptr<GmflowTransformer>, Refusal> matrix_transformer(VkContext& context,
                                                                              MemoryAllocator& memory,
                                                                              const DeviceProfile& profile,
                                                                              const GmflowNet& net,
                                                                              const GmflowScales& scales);

}  // namespace kirari::gpu::vk
