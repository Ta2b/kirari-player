// GMFlow (arXiv 2111.13680) as the motion of GMFSS's pair: its backbone and its mask, two networks of the
// generic engine, and between them the kernels of GmfssFlow (flow_steps.h).
#pragma once

#include <array>
#include <expected>
#include <memory>
#include <string>
#include <utility>

#include "core/types.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_choice.h"
#include "gpu/vulkan/backend/nets/gmfss/flow_steps.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/backend/nets/gmfss/motion.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

class GmflowMotion final : public GmfssMotion {
 public:
  struct Networks {
    std::unique_ptr<VulkanEngine> backbone;
    std::unique_ptr<VulkanEngine> mask;
  };
  // For a height × width fusion whose MetricNet reads its input by pixel or in planes. Refused: InputMismatch
  // (a backbone that does not write its features by pixel), those of choose_flow and of the recordings.
  static std::expected<std::unique_ptr<GmflowMotion>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DeviceProfile& profile,
      Networks networks, const GmflowNet& net, int height, int width, bool metric_by_pixel);

  std::string kernels() const override { return "GMFlow " + chosen_.kernels; }
  std::optional<BufferView> normalized() const override { return chosen_.flow->normalized(); }
  Done encode(BackendQueue& queue, const BufferView& half, std::size_t side) override;
  Done record_handover(Recorder& recorder) const override { return chosen_.flow->record_handover(recorder); }
  Done estimate(BackendQueue& queue, StageClock* clock) override;
  Done record_motion(Recorder& recorder, PipelineCache& pipelines,
                     const GmfssPairTensors& tensors) const override {
    return chosen_.flow->record_motion(recorder, pipelines, tensors);
  }
  Done record_metric(Recorder& recorder, PipelineCache& pipelines,
                     const GmfssPairTensors& tensors) const override {
    return chosen_.flow->record_metric(recorder, pipelines, tensors);
  }
  const BufferView& metric_input() const override { return chosen_.flow->metric_input(); }
  const BufferView& metric() const override { return chosen_.flow->metric(); }

 private:
  GmflowMotion(Networks networks, ChosenFlow chosen)
      : networks_(std::move(networks)), chosen_(std::move(chosen)) {}

  Networks networks_;
  ChosenFlow chosen_;
  // GmfssFlow::record_flow, whatever the tensors.
  std::array<std::unique_ptr<Recording>, GmfssFlow::kFlowParts> parts_;
};

}  // namespace kirari::gpu::vk
