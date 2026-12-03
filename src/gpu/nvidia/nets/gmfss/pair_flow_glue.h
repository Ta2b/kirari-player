#pragma once

#include <array>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

// height et width sont les dimensions de fusion. Frames porte les six plans FP16 à 2h × 2w.
// half_images reçoit deux images à h × w, et gmflow_images les mêmes, rangées [2][3][h][w] pour GMFlow.
cudaError_t launch_gmfss_pair_flow_input(cudaStream_t stream, const void* frames, int height, int width,
                                         void* gmflow_images, const std::array<void*, 2>& half_images);

// Flot GMFlow [2 directions][2 axes][h][w] en FP32 aux dimensions de GMFlow.
// Pour chaque direction, flows reçoit les deux premiers plans FP16 à h × w, h/2 × w/2 et h/4 × w/4.
// metric_input reçoit les 14 plans FP16 à h × w attendus par le MetricNet.
cudaError_t launch_gmfss_pair_flow_output(cudaStream_t stream, const float* flow, int height, int width,
                                          const std::array<const void*, 2>& half_images,
                                          const std::array<void*, 6>& flows, void* metric_input);

}  // namespace kirari::gpu::cuda
