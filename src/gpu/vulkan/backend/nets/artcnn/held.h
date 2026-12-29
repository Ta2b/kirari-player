// ArtCNN on held weights, for the cards without matrix units: five kernels, whose weights stay in the
// registers of their groups. The luma and the first two layers in one (shaders/artcnn_held_head.comp), the
// three wide layers by Winograd (net/conv_held_wino.h), the last two and the enlarged frame in one
// (shaders/artcnn_held_tail.comp). The graph has nine dispatches, eight of which write their activations.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <vector>

#include "gpu/vulkan/backend/nets/artcnn/plan.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "onnx/artcnn_native.h"

namespace kirari::gpu::vk::artcnn {

class HeldKernels {
 public:
  // The numbers that both ends read (KIRARI_ARTCNN_FRAME, shaders/artcnn_held.glsl).
  struct Numbers {
    std::int32_t height = 0;
    std::int32_t width = 0;
    std::int32_t cut = 0;
    float luma_r = 0.F, luma_g = 0.F, luma_b = 0.F;
    float red = 0.F, blue = 0.F;
    float low = 0.F, high = 1.F;
  };
  static_assert(sizeof(Numbers) == 40);

  // form.held is set. Refusal: those of the allocation and of the pipelines.
  static std::expected<HeldKernels, Refusal> create(VkContext& context, MemoryAllocator& memory,
                                                    PipelineCache& pipelines, const onnx::ArtcnnNative& net,
                                                    const Form& form, const Frame& frame);
  // The five dispatches. numbers.cut: the columns of a piece of the last one.
  std::expected<void, Refusal> record(Recorder& recorder, const VkContext& context, const BufferView& source,
                                      const BufferView& enlarged, Numbers numbers) const;

 private:
  HeldKernels() = default;
  static constexpr std::size_t kWide = 3;
  // In buffers_: the weights of the first kernel and of the last one, those of each wide layer and its bias,
  // the activations, which each layer reads in one and writes in the other, and the skip.
  static constexpr std::size_t kHead = 0, kTail = 1, kLayers = 2, kActs = kLayers + 2 * kWide,
                               kSkip = kActs + 2;
  Form form_;
  std::vector<Buffer> buffers_;
  const Pipeline* first_ = nullptr;
  const Pipeline* layer_ = nullptr;
  const Pipeline* last_ = nullptr;
};

// The weights in the order of the two ends.
std::vector<std::uint32_t> pack_held_head(const onnx::ArtcnnNative& net);
std::vector<std::uint32_t> pack_held_tail(const onnx::ArtcnnNative& net);
// Those of the single kernel (shaders/artcnn_held_whole.comp).
std::vector<std::uint32_t> pack_held_whole(const onnx::ArtcnnNative& net);

}  // namespace kirari::gpu::vk::artcnn
