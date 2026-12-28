// What ties the networks of GMFSS's pair together (onnx/gmfss_pair_pieces.h), by the kernels of
// kernels/glsl/gmflow_*.comp and gmfss_pair_*.comp: GMFlow (arXiv 2111.13680) from the features of its
// backbone to the flow at the fusion's size, transformer (transformer.h), matching and propagation at an
// eighth then at a quarter of it, then what the MetricNet reads and what the pair gives for each level.
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <utility>

#include "core/types.h"
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"
#include "gpu/vulkan/backend/nets/gmfss/matching.h"
#include "gpu/vulkan/backend/nets/gmfss/transformer.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::vk {

class GmfssFlow {
 public:
  // The networks' inputs that their build took by pixel, sixteen channels by sixteen (net/build.h,
  // nhwc_input), written that way instead of in planes.
  struct ByPixel {
    bool mask = false;
    bool metric = false;
  };

  // The weights of net, packed and uploaded, and the work buffer of a height × width fusion. The transformer
  // and the matching at an eighth are those of every card or, `matrices` being the profile of a card that has
  // them (DeviceProfile::matrix_lanes, matrix_columns), those on matrix units. Refused: FeatureUnavailable
  // (without float16 compute), those of gmflow_scales, of both parts and of the allocation.
  static std::expected<std::unique_ptr<GmfssFlow>, Refusal> create(VkContext& context,
                                                                   MemoryAllocator& memory,
                                                                   const GmflowNet& net, int height,
                                                                   int width, ByPixel by_pixel,
                                                                   const DeviceProfile* matrices);
  GmfssFlow(const GmfssFlow&) = delete;
  GmfssFlow& operator=(const GmfssFlow&) = delete;

  // What the networks write or read. One image as GMFlow normalizes it, until the backbone has read it.
  const BufferView& normalized() const { return zones_.normalized; }
  // Both images or both directions one after the other: the features at a quarter and at an eighth, by pixel,
  // kept until they are written again; the input and the output of the mask, those of the MetricNet.
  const BufferView& features_quarter() const { return zones_.features_quarter; }
  const BufferView& features_eighth() const { return zones_.features_eighth; }
  const BufferView& mask_input() const { return zones_.mask_input; }
  const BufferView& mask() const { return zones_.mask; }
  const BufferView& metric_input() const { return zones_.metric_input; }
  const BufferView& metric() const { return zones_.metric; }

  // The pair's own tensors: the halved images, and the motion of each side at each level.
  struct Tensors {
    std::array<BufferView, 2> halves;
    std::array<std::array<BufferView, kernels::kGmfssLevels>, 2> motions;
  };

  // The features of the second image take the place of the first one's: the first of the pair that follows.
  Done record_handover(Recorder& recorder) const;
  // From the features to the input of the mask, in as many submissions: a driver takes a card back when one
  // of them lasts more than two seconds, and the transformer is long on a slow card.
  static constexpr std::size_t kFlowParts = 4;
  Done record_flow(Recorder& recorder, PipelineCache& pipelines, std::size_t part) const;
  // From the mask to the flow of the motions and the input of the MetricNet.
  Done record_motion(Recorder& recorder, PipelineCache& pipelines, const Tensors& tensors) const;
  // From the MetricNet to the metric of the motions.
  Done record_metric(Recorder& recorder, PipelineCache& pipelines, const Tensors& tensors) const;

 private:
  struct Zones {
    BufferView normalized;
    BufferView features_quarter;
    BufferView features_eighth;
    std::array<GmflowTransformer::Zones, 2> tokens;  // of each scale
    std::array<BufferView, 2> flow_eighth;
    std::array<BufferView, 2> flow_quarter;
    BufferView mask_input;
    BufferView mask;
    BufferView fine;  // the flow at the fusion's size
    BufferView metric_input;
    BufferView metric;
  };

  GmfssFlow(int height, int width, const GmflowScales& scales, ByPixel by_pixel,
            std::unique_ptr<GmflowTransformer> transformer, GmflowMatching matching,
            GmflowNearMatching near_matching)
      : height_(height),
        width_(width),
        scales_(scales),
        by_pixel_(by_pixel),
        transformer_(std::move(transformer)),
        matching_(std::move(matching)),
        near_matching_(near_matching) {}
  // The work buffer, its zones laid over one another where they are not alive together; its size.
  VkDeviceSize lay_out(VkBuffer buffer);
  Done take_weights(VkContext& context, MemoryAllocator& memory, const GmflowNet& net);
  Done record_eighth(Recorder& recorder, PipelineCache& pipelines) const;
  Done record_matching(Recorder& recorder, PipelineCache& pipelines) const;
  Done record_refinement(Recorder& recorder, PipelineCache& pipelines) const;

  int height_;
  int width_;
  GmflowScales scales_;
  ByPixel by_pixel_;
  std::unique_ptr<GmflowTransformer> transformer_;
  GmflowMatching matching_;
  GmflowNearMatching near_matching_;
  Zones zones_;
  std::array<BufferView, 2> positions_;  // of a token in its window, at each scale
  BufferView local_;
  std::optional<Buffer> work_;
  std::optional<Buffer> constants_;
};

}  // namespace kirari::gpu::vk
