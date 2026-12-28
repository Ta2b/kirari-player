// GMFlow's transformer (transformer.h) on the matrix units of the cards whose lanes hold a column of a matrix
// each, those of AMD, by the kernels gmflow_*_columns.comp; NVIDIA's have transformer_matrix.h.
//
// Tokens are compared by tiles of 32, those of a window side by side (tiled_scales.h). The matrices are
// loaded and stored by rows or by columns, as Vulkan defines them: the kernels run on any card with products
// of 16 × 16 × 16 float16 by subgroups of 32 (MatrixColumns). With DeviceProfile::matrix_bytes, queries and
// keys are compared in 8 bits (key_bytes.h).
#pragma once

#include <expected>
#include <memory>

#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/backend/nets/gmfss/transformer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"

namespace kirari::gpu::vk {

// Refused: FeatureUnavailable (a card or a driver without DeviceProfile::matrix_columns), ModelMismatch
// (another hidden layer, or a block whose two attentions do not have the same windows), those of the
// allocation.
std::expected<std::unique_ptr<GmflowTransformer>, Refusal> column_transformer(VkContext& context,
                                                                              MemoryAllocator& memory,
                                                                              const DeviceProfile& profile,
                                                                              const GmflowNet& net,
                                                                              const GmflowScales& scales);

}  // namespace kirari::gpu::vk
