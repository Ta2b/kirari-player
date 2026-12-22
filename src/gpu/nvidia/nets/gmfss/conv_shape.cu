// The fixed shapes of the convolutions of GMFSS's native networks (nets/gmfss/plan.cuh), apart from their
// planning (nets/gmfss/conv_plan.cu): in FP32 sums, the reference shape (the simplest, without split K), or
// the wide tile of the layers that the fixed plan's mask marks (ConvNet::select_plan). No shape is measured
// at load time.
#include <cstdint>
#include <string>

#include "gpu/nvidia/nets/gmfss/plan.cuh"

namespace kirari::gpu::cuda::gmfss_plan {
namespace {

using cn::Kind;

template <int Kc, int KH, int Step, cn::In Input, cn::Out Output>
void launch(dim3 blocks, int smem, cudaStream_t stream, const cn::Params& p) {
  cn::conv_kernel<Kc, 64, KH, Step, 1, Input, Output, cn::Acc::kF32>
      <<<blocks, cn::kThreads, static_cast<std::size_t>(smem), stream>>>(p);
}

cn::Launch pick_fixed64(cn::Kind kind, int kc, bool blocked8) {
  if (blocked8) {
    return kind == cn::Kind::kSame && kc == 16 ? launch<16, 3, 1, cn::In::kBlocked8, cn::Out::kNhwc>
                                               : nullptr;
  }
  switch (kind) {
    case cn::Kind::kSame:
      return kc == 16 ? launch<16, 3, 1, cn::In::kNhwc, cn::Out::kNhwc> : nullptr;
    case cn::Kind::kHalf:
      return kc == 16 ? launch<16, 3, 2, cn::In::kNhwc, cn::Out::kNhwc> : nullptr;
    case cn::Kind::kPhase:
      return kc == 16 ? launch<16, 2, 1, cn::In::kNhwc, cn::Out::kPhase> : nullptr;
    case cn::Kind::kShuffle:
      return kc == 64 ? launch<64, 3, 1, cn::In::kNhwc, cn::Out::kPhase> : nullptr;
    case cn::Kind::kImage:
    case cn::Kind::kPlanes4:
      return nullptr;
  }
  return nullptr;
}

// Shape cfg (tiled, never streamed) of a convolution, over all its output rows: launch, grid, shared memory.
Shape shape_for(const Layer& layer, const cn::Config& cfg, bool fixed64 = false) {
  Shape s;
  s.cfg = cfg;
  if (fixed64)
    s.launch = pick_fixed64(layer.kind, cfg.kc, layer.blocked8);
  else if (layer.blocked8)
    s.launch = cn::pick_blocked8(cfg);
  else
    s.launch = cn::pick_for(layer.kind, cfg.kc, cfg.ct, cfg.rows);
  const int th = cn::kWarps * cfg.rows, tiles = (layer.oh + th - 1) / th;
  s.grid = dim3(static_cast<unsigned>((layer.ow + cn::kTW - 1) / cn::kTW), static_cast<unsigned>(tiles),
                static_cast<unsigned>(layer.phases * (layer.cout / cfg.ct)));
  s.smem = cn::smem_bytes(cfg.kc, cfg.ct, cn::kernel_size(layer.kind), cn::stride_of(layer.kind), cfg.rows);
  return s;
}

}  // namespace

bool ConvNet::tune_fixed(std::uint64_t wide_mask, Layer& layer, std::string& error) {
  // The reference shape of each kind, without splitting K or measuring the GPU.
  cn::Config cfg{
      .kc = layer.kind == Kind::kShuffle ? 64 : 16, .ct = 16, .rows = cn::stride_of(layer.kind) == 2 ? 1 : 2};
  Shape& best = layer.shape;
  if (wide_mask != 0 && layer.cout % 32 == 0) {
    const auto index = static_cast<std::size_t>(&layer - layers_.data());
    if (layer.cout % 64 == 0 && ((wide_mask >> index) & 1U) != 0) {
      auto wide = cfg;
      wide.ct = 64;
      wide.rows = 1;
      best = shape_for(layer, wide, true);
      if (layer.cin % wide.kc == 0 && best.launch != nullptr && best.smem <= 48 * 1024) return true;
    }
    auto wide = cfg;
    wide.ct = 32;
    best = shape_for(layer, wide);
    if (layer.cin % wide.kc == 0 && best.launch != nullptr && best.smem <= 48 * 1024) return true;
  }
  best = shape_for(layer, cfg);
  if (layer.cin % cfg.kc == 0 && layer.cout % cfg.ct == 0 && best.launch != nullptr) return true;
  error = "no fixed shape";
  return false;
}

}  // namespace kirari::gpu::cuda::gmfss_plan
