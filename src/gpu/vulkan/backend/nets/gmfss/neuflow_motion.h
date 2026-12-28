// NeuFlow v2 (arXiv 2408.10161) as the motion of GMFSS's pair (onnx/neuflow_pieces.h): four networks of the
// generic engine, one of which runs at each iteration, and between them the kernels of
// kernels/glsl/neuflow_*.comp. A cell is 8 × 8 pixels of the halved images.
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "core/types.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/nets/gmfss/motion.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

class NeuflowMotion final : public GmfssMotion {
 public:
  struct Networks {
    std::unique_ptr<VulkanEngine> backbone;
    std::unique_ptr<VulkanEngine> coarse;
    std::unique_ptr<VulkanEngine> refine;
    std::unique_ptr<VulkanEngine> mask;
  };
  // For a height × width fusion whose MetricNet reads its input by pixel or in planes. Refused:
  // FeatureUnavailable (without float16 compute), InputMismatch (a network that does not take or give by
  // pixel what our kernels write or read so), those of the allocation and of the recordings.
  static std::expected<std::unique_ptr<NeuflowMotion>, Refusal> create(VkContext& context,
                                                                       MemoryAllocator& memory,
                                                                       PipelineCache& pipelines,
                                                                       Networks networks, int height,
                                                                       int width, bool metric_by_pixel);

  std::string kernels() const override { return "NeuFlow v2"; }
  std::optional<BufferView> normalized() const override { return std::nullopt; }
  Done encode(BackendQueue& queue, const BufferView& half, std::size_t side) override;
  Done record_handover(Recorder& recorder) const override;
  Done estimate(BackendQueue& queue, StageClock* clock) override;
  Done record_motion(Recorder& recorder, PipelineCache& pipelines,
                     const GmfssPairTensors& tensors) const override;
  Done record_metric(Recorder& recorder, PipelineCache& pipelines,
                     const GmfssPairTensors& tensors) const override {
    return steps_.record_metric(recorder, pipelines, tensors);
  }
  const BufferView& metric_input() const override { return steps_.metric_input; }
  const BufferView& metric() const override { return steps_.metric; }

 private:
  // Both images or both directions one after the other.
  struct Zones {
    // From one pair to the next, in planes: at a sixteenth, at an eighth, those of the upsampling.
    std::array<BufferView, 3> images;
    BufferView flow;  // of each cell, FP32 x and y
    BufferView start;
    BufferView features;
    BufferView context;
    BufferView moving;  // what an iteration reads
    BufferView last;    // what it gives
    BufferView mask_input;
    BufferView mask;
  };

  NeuflowMotion(Networks networks, int height, int width) : networks_(std::move(networks)) {
    steps_.height = height;
    steps_.width = width;
  }
  // The work buffer's zones; its size.
  VkDeviceSize lay_out(VkBuffer buffer);
  Done record_look_up(Recorder& recorder, PipelineCache& pipelines, bool first) const;
  Done record_mask_input(Recorder& recorder, PipelineCache& pipelines) const;

  Networks networks_;
  GmfssPairSteps steps_;
  Zones zones_;
  std::optional<Buffer> work_;
  std::unique_ptr<Recording> first_look_up_;
  std::unique_ptr<Recording> look_up_;
  std::unique_ptr<Recording> mask_input_;
};

}  // namespace kirari::gpu::vk
