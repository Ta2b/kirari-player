// What the pair of GMFSS does with a motion, whichever network estimated it (motion.h): the input of the
// MetricNet, then the motion of each side at each level of the features (kernels/glsl/gmfss_pair_*.comp).
#pragma once

#include <array>

#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::vk {

// The pair's own tensors: the halved images, and the motion of each side at each level.
struct GmfssPairTensors {
  std::array<BufferView, 2> halves;
  std::array<std::array<BufferView, kernels::kGmfssLevels>, 2> motions;
};

struct GmfssPairSteps {
  int height = 0;  // of the fusion
  int width = 0;
  BufferView fine;  // the flow of each pixel, FP32 x and y, from the first image to the second then back
  BufferView metric_input;
  bool metric_by_pixel = false;  // the MetricNet's input goes by pixel, not in planes
  BufferView metric;

  // The flow of the motions and the input of the MetricNet.
  Done record_motions(Recorder& recorder, PipelineCache& pipelines, const GmfssPairTensors& tensors) const;
  // The metric of the motions.
  Done record_metric(Recorder& recorder, PipelineCache& pipelines, const GmfssPairTensors& tensors) const;
};

}  // namespace kirari::gpu::vk
