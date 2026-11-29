// Pont de banc vers le noyau CUDA de Kirari. Les pointeurs et la file viennent de PyTorch.
#include "gpu/cuda/backend/drba_fused_kernels.h"

extern "C" int kirari_distil_finish(int height, int width, int scale, int pitch, const void* head,
                                    const void* pair01, const void* pair12, void* output, void* flow,
                                    void* mask, cudaStream_t stream) {
  using namespace kirari::gpu::cuda;
  const DrbaFinishParams parameters{.height = height,
                                    .width = width,
                                    .upscale = scale,
                                    .y = head,
                                    .pair01 = pair01,
                                    .pair12 = pair12,
                                    .out = output,
                                    .flow = flow,
                                    .mask = mask,
                                    .y_pitch = pitch,
                                    .shared_resize = true};
  return launch_drba_finish(parameters, stream);
}

extern "C" int kirari_distil_glue(int height, int width, int full_height, int full_width, const void* head,
                                  const void* pair01, void* input_x, cudaStream_t stream) {
  using namespace kirari::gpu::cuda;
  const DrbaGlueParams parameters{.height = height,
                                  .width = width,
                                  .y = head,
                                  .pair01 = pair01,
                                  .full_height = full_height,
                                  .full_width = full_width,
                                  .x = input_x};
  return launch_drba_glue(parameters, stream);
}
