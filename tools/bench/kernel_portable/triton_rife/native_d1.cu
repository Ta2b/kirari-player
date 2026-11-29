// Pont du banc D1 vers la fusion CUDA avec sommes FP32.
#include <cstring>

#include "gpu/cuda/backend/rife_native_plan.h"

extern "C" void rife_d1_pack_native(const void* weight, void* packed) {
  using namespace kirari::gpu::cuda::rife_native;
  Dense d;
  d.cout = 16;
  d.cin = 32;
  const auto* first = static_cast<const __half*>(weight);
  d.w.assign(first, first + 16 * 9 * 32);
  const auto words = packed_weights(d, 16);
  std::memcpy(packed, words.data(), words.size() * sizeof(words[0]));
}

extern "C" int rife_d1_native(const void* frames, const void* features_a, const void* features_b,
                              const void* y0, const void* y1, const void* y2, const void* y3,
                              const void* weight, const float* bias, const float* slope, void* flow,
                              void* output, int height, int width, cudaStream_t stream) {
  using namespace kirari::gpu::cuda;
  namespace rn = kirari::gpu::cuda::rife_native;
  FusedGlueParams glue;
  glue.height = height;
  glue.width = width;
  glue.out_height = height;
  glue.out_width = width;
  glue.flows = 4;
  glue.input = frames;
  glue.encode = features_a;
  glue.encode_b = features_b;
  glue.encode_hwc4 = true;
  glue.x = flow;
  glue.x_pitch = kRifeCompactFlowPitch;
  const void* heads[]{y0, y1, y2, y3};
  const int scales[]{8, 8, 4, 2};
  for (int j = 0; j < 4; ++j) {
    const int s = scales[j];
    glue.source[j] = FusedFlowSource{heads[j], height / (2 * s), width / (2 * s), s, 56};
  }
  rn::Params conv;
  conv.in_ld = 32;
  conv.ih = height;
  conv.iw = width;
  conv.out = static_cast<__half*>(output);
  conv.out_ld = 16;
  conv.out_ch = 16;
  conv.oh = height / 2;
  conv.ow = width / 2;
  conv.w = static_cast<const uint4*>(weight);
  conv.bias = bias;
  conv.slope = slope;
  conv.cin = 32;
  const dim3 grid((conv.ow + rn::kTW - 1) / rn::kTW, (conv.oh + rn::kWarps - 1) / rn::kWarps);
  rn::pick_glue(RifeNativeSums::kF32, 4, 1, 16)(grid, rn::glue_smem(scales, 1), stream, conv, glue);
  return cudaGetLastError();
}
