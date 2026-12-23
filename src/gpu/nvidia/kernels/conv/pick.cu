// The kernels of the native convolutions that a network's plan or the tuning at load time can choose
// (kernels/conv/plan.h): one conv_kernel instance per shape that a network asks for (slice, tile, rows per
// warp), in FP32 sums. At stride 1, two rows per warp; at stride 2 and from the frame, one. The native GMFSS
// (nets/gmfss/conv_plan.cu) takes the same ones, the PixelShuffle of its GridNet's tail (kShuffle: slice of
// 64, its 64 inputs) and the inputs in groups of eight channels (pick_blocked8).
#include <cstddef>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/plan.h"

namespace kirari::gpu::cuda::conv_native {
namespace {

template <int Kc, int CT, int KH, int S, int Rows, In I, Out O>
void launch_one(dim3 grid, int smem, cudaStream_t stream, const Params& p) {
  conv_kernel<Kc, CT, KH, S, Rows, I, O, Acc::kF32>
      <<<grid, kThreads, static_cast<std::size_t>(smem), stream>>>(p);
}

template <int Kc, int KH, int S, int Rows, In I, Out O>
Launch by_tile(int ct) {
  if (ct == 16) return launch_one<Kc, 16, KH, S, Rows, I, O>;
  if (ct == 32) return launch_one<Kc, 32, KH, S, Rows, I, O>;
  return nullptr;
}

// Stride 1 (3 × 3, or 2 × 2 of a transpose phase): two rows per warp.
template <int Kc, int KH, Out O, In I = In::kNhwc>
Launch by_rows(int rows, int ct) {
  return rows == 2 ? by_tile<Kc, KH, 1, 2, I, O>(ct) : nullptr;
}

}  // namespace

Launch pick_for(Kind kind, int kc, int ct, int rows) {
  switch (kind) {
    case Kind::kSame:
      if (kc == 16) return by_rows<16, 3, Out::kNhwc>(rows, ct);
      return kc == 32 ? by_rows<32, 3, Out::kNhwc>(rows, ct) : nullptr;
    case Kind::kHalf:
      return kc == 16 && rows == 1 ? by_tile<16, 3, 2, 1, In::kNhwc, Out::kNhwc>(ct) : nullptr;
    case Kind::kImage:
      return kc == 16 && rows == 1 ? by_tile<16, 3, 2, 1, In::kImage, Out::kNhwc>(ct) : nullptr;
    case Kind::kPhase:
      return kc == 16 ? by_rows<16, 2, Out::kPhase>(rows, ct) : nullptr;
    case Kind::kShuffle:
      return kc == 64 ? by_rows<64, 3, Out::kPhase>(rows, ct) : nullptr;
  }
  return nullptr;
}

Launch pick_blocked8(const Config& cfg) {
  return cfg.kc == 16 ? by_rows<16, 3, Out::kNhwc, In::kBlocked8>(cfg.rows, cfg.ct) : nullptr;
}

}  // namespace kirari::gpu::cuda::conv_native
