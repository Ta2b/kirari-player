// Pont de banc vers le lanceur CUDA utilisé par le lecteur.
#include "gpu/cuda/backend/rife_fused_kernels.h"

extern "C" int rife_finish_native(const void* frames, const void* previous, const void* head, void* output,
                                  void* flow, void* mask, int height, int width, int y_height, int y_width,
                                  int x_pitch, int y_pitch, int left, int top, int right, int bottom,
                                  int motion, int cubic, cudaStream_t stream) {
  kirari::gpu::cuda::FusedFinishParams p;
  p.height = height;
  p.width = width;
  p.input = frames;
  p.x_last = previous;
  p.y_last = head;
  p.y_height = y_height;
  p.y_width = y_width;
  p.x_pitch = x_pitch;
  p.y_pitch = y_pitch;
  p.image = motion ? nullptr : output;
  p.flow = flow;
  p.mask = mask;
  p.cubic = cubic;
  p.window_left = left;
  p.window_top = top;
  p.window_width = right - left;
  p.window_height = bottom - top;
  return kirari::gpu::cuda::launch_fused_finish(p, stream);
}
