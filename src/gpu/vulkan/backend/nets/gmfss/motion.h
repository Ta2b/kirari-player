// The network that estimates the motion of GMFSS's pair (pair_engine.h): GMFlow (gmflow_motion.h) or NeuFlow
// v2 (neuflow_motion.h). It keeps what it makes of each image: a pair that follows the last one takes over
// that of the image they share.
#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include "gpu/vulkan/backend/nets/gmfss/pair_steps.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/backend/sched/stage_clock.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"

namespace kirari::gpu::vk {

class GmfssMotion {
 public:
  GmfssMotion() = default;
  GmfssMotion(const GmfssMotion&) = delete;
  GmfssMotion& operator=(const GmfssMotion&) = delete;
  virtual ~GmfssMotion() = default;

  // Which kernels it has, for the log.
  virtual std::string kernels() const = 0;
  // Where the pair writes an image as this network reads it. Nothing: it reads the halved image.
  virtual std::optional<BufferView> normalized() const = 0;
  // The networks of the image `side`, 0 or 1.
  virtual Done encode(BackendQueue& queue, const BufferView& half, std::size_t side) = 0;
  // The features of the second image take the place of the first one's: the first of the pair that follows.
  virtual Done record_handover(Recorder& recorder) const = 0;
  // From the features of both images to what record_motion reads; its steps go to the clock, which may be
  // null.
  virtual Done estimate(BackendQueue& queue, StageClock* clock) = 0;
  // Up to the flow of the motions and the input of the MetricNet, then from the MetricNet to their metric.
  virtual Done record_motion(Recorder& recorder, PipelineCache& pipelines,
                             const GmfssPairTensors& tensors) const = 0;
  virtual Done record_metric(Recorder& recorder, PipelineCache& pipelines,
                             const GmfssPairTensors& tensors) const = 0;
  virtual const BufferView& metric_input() const = 0;
  virtual const BufferView& metric() const = 0;
};

}  // namespace kirari::gpu::vk
