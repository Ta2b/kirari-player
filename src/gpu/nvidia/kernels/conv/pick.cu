// The kernels of the native convolutions that a network's plan or the tuning at load time can choose
// (kernels/conv/plan.h): one conv_kernel instance per shape (slice, tile, rows per warp), in FP32 sums. At
// stride 1, two rows per warp; at stride 2 and from the frame, one. The native GMFSS
// (nets/gmfss/conv_plan.cu) takes the same ones, the PixelShuffle of its GridNet's tail (kShuffle: slice of
// 64, its 64 inputs) and the inputs in groups of eight channels (pick_blocked8).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/nets/rife/plan.h"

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
      if (kc == 32) return by_rows<32, 3, Out::kNhwc>(rows, ct);
      if (kc == 64) return by_rows<64, 3, Out::kNhwc>(rows, ct);
      return nullptr;
    case Kind::kHalf:
      if (rows != 1) return nullptr;
      if (kc == 16) return by_tile<16, 3, 2, 1, In::kNhwc, Out::kNhwc>(ct);
      if (kc == 32) return by_tile<32, 3, 2, 1, In::kNhwc, Out::kNhwc>(ct);
      return nullptr;
    case Kind::kImage:
      return kc == 16 && rows == 1 ? by_tile<16, 3, 2, 1, In::kImage, Out::kNhwc>(ct) : nullptr;
    case Kind::kPhase:
      if (kc == 16) return by_rows<16, 2, Out::kPhase>(rows, ct);
      if (kc == 32) return by_rows<32, 2, Out::kPhase>(rows, ct);
      if (kc == 64) return by_rows<64, 2, Out::kPhase>(rows, ct);
      return nullptr;
    case Kind::kShuffle:
      return kc == 64 ? by_rows<64, 3, Out::kPhase>(rows, ct) : nullptr;
  }
  return nullptr;
}

Launch pick_resident_residual() {
  return resident::launch<2, Acc::kF32>;
}

Launch pick_blocked8(const Config& cfg) {
  constexpr auto I = In::kBlocked8;
  if (cfg.kc == 16) return by_rows<16, 3, Out::kNhwc, I>(cfg.rows, cfg.ct);
  if (cfg.kc == 32) return by_rows<32, 3, Out::kNhwc, I>(cfg.rows, cfg.ct);
  if (cfg.kc == 64) return by_rows<64, 3, Out::kNhwc, I>(cfg.rows, cfg.ct);
  return nullptr;
}

std::vector<Config> configs(Kind kind, const Extent& extent, int sms) {
  std::vector<Config> out;
  const int taps = kernel_size(kind) * kernel_size(kind);
  const bool split = kind != Kind::kImage;
  for (const int kc : {64, 32, 16})
    for (const int ct : {32, 16})
      for (const int rows : {2, 1}) {
        Config cfg{.kc = kc, .ct = ct, .rows = rows, .ksplit = 1};
        if (extent.cin % kc != 0 || extent.cout % ct != 0 || pick_for(kind, kc, ct, rows) == nullptr)
          continue;
        out.push_back(cfg);
        const int th = kWarps * rows;
        const long blocks = static_cast<long>((extent.ow + kTW - 1) / kTW) * ((extent.oh + th - 1) / th) *
                            extent.phases * (extent.cout / ct);
        const long want = 2L * sms;
        if (!split || blocks >= want) continue;
        cfg.ksplit = static_cast<int>(
            std::min((want + blocks - 1) / blocks, static_cast<long>(extent.cin / kc) * taps));
        if (cfg.ksplit > 1) out.push_back(cfg);
      }
  return out;
}

void launch_reduce(bool phase, int width, cudaStream_t stream, const Params& p) {
  const long count = static_cast<long>(p.oh) * p.ow * (width / 8);
  const auto blocks = static_cast<unsigned>((count + 255) / 256);
  if (phase)
    reduce_kernel<Out::kPhase><<<blocks, 256, 0, stream>>>(p, width);
  else
    reduce_kernel<Out::kNhwc><<<blocks, 256, 0, stream>>>(p, width);
}

}  // namespace kirari::gpu::cuda::conv_native
