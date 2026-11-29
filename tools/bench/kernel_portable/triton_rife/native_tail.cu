// Témoin de banc, branche native FP32 pour la seconde convolution et la fin RIFE.
#include <cstring>

#include "gpu/cuda/backend/rife_native_plan.h"

namespace rn = kirari::gpu::cuda::rife_native;

extern "C" void rife_tail_pack(const void* input, void* output, int phases, int taps, int cin) {
  rn::Dense d;
  d.phases = phases;
  d.taps = taps;
  d.cin = cin;
  d.cout = 32;
  const auto* first = static_cast<const __half*>(input);
  d.w.assign(first, first + phases * 32 * taps * cin);
  const auto words = rn::packed_weights(d, 32);
  std::memcpy(output, words.data(), words.size() * sizeof(words[0]));
}

extern "C" int rife_second_native(const void* input, const void* weights, const float* bias,
                                 const float* slope, void* output, int h, int w, cudaStream_t stream) {
  rn::Params p;
  p.in = static_cast<const __half*>(input);
  p.out = static_cast<__half*>(output);
  p.in_ld = p.cin = 16;
  p.ih = 2 * h;
  p.iw = 2 * w;
  p.oh = h;
  p.ow = w;
  p.out_ch = p.out_ld = 32;
  p.w = static_cast<const uint4*>(weights);
  p.bias = bias;
  p.slope = slope;
  const dim3 grid((w + rn::kTW - 1) / rn::kTW, (h + rn::kWarps - 1) / rn::kWarps);
  const auto shared = rn::smem_bytes(16, 32, 3, 2, 1);
  rn::conv_kernel<16, 32, 3, 2, 1, rn::In::kNhwc, rn::Out::kNhwc, rn::Acc::kF32>
      <<<grid, rn::kThreads, shared, stream>>>(p);
  return cudaGetLastError();
}

extern "C" int rife_tail_native(const void* input, const void* weights, const float* bias,
                                const void* previous, void* flow, void* mask, int h, int w,
                                cudaStream_t stream) {
  using namespace kirari::gpu::cuda;
  rn::Params p;
  p.in = static_cast<const __half*>(input);
  p.in_ld = p.cin = 32;
  p.ih = p.oh = h;
  p.iw = p.ow = w;
  p.w = static_cast<const uint4*>(weights);
  p.bias = bias;
  FusedFinishParams finish;
  finish.height = h * 4;
  finish.width = w * 4;
  finish.x_last = previous;
  finish.x_pitch = kRifeCompactFlowPitch;
  finish.flow = flow;
  finish.mask = mask;
  const dim3 grid((w + rn::kTW - 1) / rn::kTW, (h + 2 * rn::kWarps - 1) / (2 * rn::kWarps), 4);
  const auto shared = rn::smem_bytes(32, 32, 2, 1, 2);
  rn::pick_finish(RifeNativeSums::kF32, 32, 2, false)(grid, shared, stream, p, finish);
  return cudaGetLastError();
}
