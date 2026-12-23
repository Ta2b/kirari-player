// The fixed shapes of the convolutions of GMFSS's native networks (nets/gmfss/plan.cuh), apart from their
// planning (nets/gmfss/conv_plan.cu), in FP32 sums. No shape is measured at load time.
#include <cstdint>
#include <string>

#include "gpu/nvidia/nets/gmfss/plan.cuh"

namespace kirari::gpu::cuda::gmfss_plan {
namespace {

using cn::Kind;

constexpr int kDefaultSmem = 48 * 1024;  // what a launch gets without asking for more

template <int Kc, int KH, int Step, cn::In Input, cn::Out Output>
void launch(dim3 blocks, int smem, cudaStream_t stream, const cn::Params& p) {
  cn::conv_kernel<Kc, 64, KH, Step, 1, Input, Output, cn::Acc::kF32>
      <<<blocks, cn::kThreads, static_cast<std::size_t>(smem), stream>>>(p);
}

// The tile of 64 outputs, one row per warp.
cn::Launch pick_wide(cn::Kind kind, int kc, bool blocked8) {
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
Shape shape_for(const Layer& layer, const cn::Config& cfg) {
  Shape s;
  s.cfg = cfg;
  if (cfg.ct == 64)
    s.launch = pick_wide(layer.kind, cfg.kc, layer.blocked8);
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

// The widest tile of outputs that divides the layer's: a block then reads its inputs once for the most
// outputs. Every layer of the three networks gains from it at every size (docs/engines.md, "Shapes of
// GMFSS").
bool ConvNet::pick_shape(Layer& layer, std::string& error) const {
  const int kc = layer.kind == Kind::kShuffle ? 64 : 16;
  const int rows = cn::stride_of(layer.kind) == 2 ? 1 : 2;
  for (const cn::Config cfg :
       {cn::Config{.kc = kc, .ct = 64, .rows = 1}, cn::Config{.kc = kc, .ct = 32, .rows = rows},
        cn::Config{.kc = kc, .ct = 16, .rows = rows}}) {
    if (layer.cin % cfg.kc != 0 || layer.cout % cfg.ct != 0) continue;
    layer.shape = shape_for(layer, cfg);
    if (layer.shape.launch != nullptr && layer.shape.smem <= kDefaultSmem) return true;
  }
  error = "no fixed shape";
  return false;
}

}  // namespace kirari::gpu::cuda::gmfss_plan
