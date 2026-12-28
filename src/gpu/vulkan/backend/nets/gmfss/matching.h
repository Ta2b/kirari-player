// GMFlow's global matching and its propagation of the flow (arXiv 2111.13680) as GmfssFlow plays them, at an
// eighth of the image: each token against all those of the other image, whose places averaged give a
// displacement; then against all those of its own image, whose displacements are averaged. By the kernel that
// every card runs (kernels/glsl/gmflow_global.comp), or by those on matrix units (gmflow_global_matrix.comp,
// gmflow_global_columns.comp).
#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <string_view>
#include <utility>

#include "core/types.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"

namespace kirari::gpu::vk {

class GmflowMatching {
 public:
  // On the matrix units of `matrices`, a card that has them (DeviceProfile::matrix_lanes, matrix_columns);
  // null for the kernel of every card. Refused: FeatureUnavailable (a card or a driver without them), those
  // of the allocation.
  static std::expected<GmflowMatching, Refusal> create(VkContext& context, MemoryAllocator& memory,
                                                       const onnx::GmflowPropagation& propagation,
                                                       const GmflowScale& scale,
                                                       const DeviceProfile* matrices);

  // From the tokens of both images, row by row: for each, the displacement found, then averaged; from a to b,
  // then from b to a.
  Done record(Recorder& recorder, PipelineCache& pipelines, const BufferView& tokens,
              const BufferView& matched, const BufferView& averaged) const;

 private:
  // The kernel on matrix units, and the queries that one of its groups takes. columns: for that of
  // gmflow_columns.glsl, its kColumns.
  struct Units {
    std::string_view shader;
    std::uint32_t queries;
    std::optional<std::uint32_t> columns = std::nullopt;
  };

  GmflowMatching(const VkContext& context, const GmflowScale& scale, std::optional<Units> units,
                 Buffer weights)
      : context_(&context), scale_(scale), units_(units), weights_(std::move(weights)) {}

  const VkContext* context_;
  GmflowScale scale_;
  std::optional<Units> units_;
  Buffer weights_;  // of the propagation
};

// The matching near each token at a quarter of the image: against the tokens within 4 of its place in the
// other image, which the flow has already brought there, and whose displacements averaged correct it.
class GmflowNearMatching {
 public:
  // On the matrix units of `matrices` where their lanes hold columns (gmflow_local_columns.comp); null, or
  // another card: the kernel of every card (gmflow_local.comp).
  GmflowNearMatching(const VkContext& context, const GmflowScale& scale, const DeviceProfile* matrices);

  // tokens: of both images, then of each brought onto the other. weights: gmflow::local_weights, whose
  // propagation the kernel of every card shares.
  Done record(Recorder& recorder, PipelineCache& pipelines, const BufferView& tokens, const BufferView& flow,
              const BufferView& corrected, const BufferView& weights) const;

 private:
  const VkContext* context_;
  GmflowScale scale_;
  std::optional<std::uint32_t> columns_;  // kColumns of gmflow_columns.glsl
};

}  // namespace kirari::gpu::vk
