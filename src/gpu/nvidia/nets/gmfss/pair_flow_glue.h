// The kernels between the frames of a GMFSS pair and GMFlow, then between GMFlow and the fusion
// (pair_flow_glue.cu): what the exported pair graph did around the flow network.
#pragma once

#include <array>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

// height and width are the fusion dimensions. Frames carries the six FP16 planes at 2h × 2w. half_images
// receives two frames at h × w, and gmflow_images the same at flow_height × flow_width (the fusion, or the
// motion reduced to 720p), stored [2][3][fh][fw] for GMFlow.
cudaError_t launch_gmfss_pair_flow_input(cudaStream_t stream, const void* frames, int height, int width,
                                         void* gmflow_images, const std::array<void*, 2>& half_images,
                                         int flow_height, int flow_width);

// GMFlow flow [2 directions][2 axes][fh][fw] in FP32 at GMFlow's dimensions (flow_height × flow_width),
// brought back to h × w and scaled when it is reduced. For each direction, flows receives the first two FP16
// planes at h × w, h/2 × w/2 and h/4 × w/4. metric_input receives the 14 FP16 planes at h × w expected by the
// MetricNet.
cudaError_t launch_gmfss_pair_flow_output(cudaStream_t stream, const float* flow, int height, int width,
                                          const std::array<const void*, 2>& half_images,
                                          const std::array<void*, 6>& flows, void* metric_input,
                                          int flow_height, int flow_width);

}  // namespace kirari::gpu::cuda
