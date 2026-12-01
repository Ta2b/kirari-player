// Pont de mesure vers les convolutions CUDA FP32 des premiers blocs RIFE.
#include <cstring>

#include "gpu/cuda/backend/rife_native_plan.h"

namespace rn = kirari::gpu::cuda::rife_native;
using kirari::gpu::cuda::RifeNativeSums;

extern "C" void rife_ifblock_pack(const void* input, void* output, int phases, int taps, int cin, int cout) {
  rn::Dense d;
  d.phases = phases;
  d.taps = taps;
  d.cin = cin;
  d.cout = cout;
  const auto* first = static_cast<const __half*>(input);
  d.w.assign(first, first + phases * cout * taps * cin);
  const auto words = rn::packed_weights(d, 32);
  std::memcpy(output, words.data(), words.size() * sizeof(words[0]));
}

extern "C" int rife_ifblock_entry(const void* frames, const void* a, const void* b, void* x,
                                  int height, int width, int reduce, cudaStream_t stream) {
  const kirari::gpu::cuda::FusedEntryParams params{
      .height = height, .width = width, .reduce = reduce, .out_height = height / reduce,
      .out_width = width / reduce, .input = frames, .encode = a, .encode_b = b, .x = x,
      .x_pitch = 16, .encode_hwc4 = true};
  return kirari::gpu::cuda::launch_fused_entry(params, stream);
}

extern "C" int rife_ifblock_conv(const void* x, const void* weights, const float* bias,
                                 const float* slope, void* y, int h, int w, int cin, int cout,
                                 int stage, cudaStream_t stream) {
  const bool head = stage == 3;
  const bool strided = stage < 2;
  const auto kind = head ? rn::Kind::kPhase : strided ? rn::Kind::kHalf : rn::Kind::kSame;
  const int stride = strided ? 2 : 1;
  const int rows = strided ? 1 : 2;
  const int kc = cin == 16 ? 16 : !strided && cin % 64 == 0 ? 64 : 32;
  const auto launch = rn::pick_for(RifeNativeSums::kF32, kind, kc, 32, rows);
  if (!launch) return cudaErrorInvalidValue;
  rn::Params p;
  p.in = static_cast<const __half*>(x);
  p.in_ld = p.cin = cin;
  p.ih = h * stride;
  p.iw = w * stride;
  p.out = static_cast<__half*>(y);
  p.oh = h;
  p.ow = w;
  p.out_ld = p.out_ch = head ? 56 : cout;
  p.w = static_cast<const uint4*>(weights);
  p.bias = bias;
  p.slope = head ? nullptr : slope;
  p.skip = stage == 2 ? p.in : nullptr;
  p.skip_ld = cin;
  p.tiles = cout / 32;
  const int tile_h = rn::kWarps * rows;
  const dim3 grid((w + rn::kTW - 1) / rn::kTW, (h + tile_h - 1) / tile_h,
                  (head ? 4 : 1) * (cout / 32));
  launch(grid, rn::smem_bytes(kc, 32, head ? 2 : 3, stride, rows), stream, p);
  return cudaGetLastError();
}
