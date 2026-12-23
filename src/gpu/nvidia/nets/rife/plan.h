// Sections: End of RIFE; Layers.
//
// What the networks of the RIFE family add to the common plan of the convolutions (kernels/conv/plan.h): the
// last layer of RIFE, which carries the end, and the layers as the network (nets/rife/net.cu) launches them.
// Read by nvcc only (C++20).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/bench.h"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "gpu/nvidia/nets/rife/net.h"

// --- End of RIFE ---

namespace kirari::gpu::cuda::rife_native {

// The common convolution engine (kernels/conv), which native RIFE completes.
using namespace conv_native;

// The last layer of the last block (the transposed), end included (nets/rife/finish.cu): only the channels of
// the block's flow and mask, then the end of the network in its epilogue instead of writing Y. For a block of
// kFinishChannels channels, those of both networks; FP32 sums, weights packed for a tile of 32.
inline constexpr int kFinishChannels = 32;
void launch_finish(cudaStream_t stream, const Params& p, const FusedFinishParams& f);

}  // namespace kirari::gpu::cuda::rife_native

// --- Layers ---

// A native RIFE layer as the network (nets/rife/net.cu) launches it, and its launch for the bench that tunes
// its shape at load time (kernels/conv/bench.h). Read by nvcc only (C++20).

namespace kirari::gpu::cuda::rife_native {

struct Layer {
  Kind kind = Kind::kSame;
  Config cfg;
  Launch launch = nullptr;
  int phases = 1, cout = 16, tiles = 1;  // cout: padded to 16, tiles = cout / cfg.ct
  int ih = 0, iw = 0, oh = 0, ow = 0;
  int in_ld = 0, out_ld = 0, out_ch = 0, cin = 0;
  int in_gap = 0, out_gap = 0;  // beside a chain: Params::in_gap, out_gap
  bool residual = false;
  bool activation = false;
  DeviceBuffer w, bias, slope;
  dim3 grid;
  int smem = 0;
  // The last layer of the last block, end included (launch_finish): its tiles of 32 per phase (0: the layer
  // writes Y) and its weights stored for them.
  int finish_tiles = 0;
  DeviceBuffer finish_w;
  // Not a layer but all the residual ones of the block (null otherwise): nothing above serves.
  std::unique_ptr<residual::Chain> chain;

  std::int64_t in_bytes() const { return std::int64_t{ih} * iw * (in_ld == 0 ? 3 : in_ld) * 2; }
  std::int64_t out_bytes() const {
    const std::int64_t cells = std::int64_t{oh} * ow;
    return (kind == Kind::kPhase ? 4 : 1) * cells * out_ld * 2;
  }
  std::int64_t partial_bytes() const {
    return cfg.ksplit > 1 ? align256(std::int64_t{cfg.ksplit} * oh * ow * phases * cout * 4) : 0;
  }
};

inline bool can_reside(const Layer& layer, const Config& cfg) {
  const int channels = layer.cin;
  return layer.kind == Kind::kSame && cfg.rows == 2 && layer.residual && layer.activation && channels == 32 &&
         layer.cout == channels && layer.in_ld == channels && layer.out_ld == channels &&
         layer.out_ch == channels && layer.phases == 1 && layer.ih == layer.oh && layer.iw == layer.ow &&
         cfg.kc == 32 && cfg.ct == channels && cfg.ksplit == 1;
}

// The shape cfg for this layer: launch, grid, shared memory; false if no kernel does it.
inline bool shape(Layer& layer, const Config& cfg) {
  if (cfg.resident_residual && !can_reside(layer, cfg)) return false;
  const Launch launch =
      cfg.resident_residual ? pick_resident_residual() : pick_for(layer.kind, cfg.kc, cfg.ct, cfg.rows);
  if (launch == nullptr || layer.cin % cfg.kc != 0 || layer.cout % cfg.ct != 0) return false;
  layer.cfg = cfg;
  layer.launch = launch;
  layer.tiles = layer.cout / cfg.ct;
  const int th = kWarps * cfg.rows;
  const int tiles_y = (layer.oh + th - 1) / th;
  layer.grid = dim3(static_cast<unsigned>((layer.ow + kTW - 1) / kTW), static_cast<unsigned>(tiles_y),
                    static_cast<unsigned>(layer.phases * layer.tiles * cfg.ksplit));
  layer.smem = smem_bytes(cfg.kc, cfg.ct, kernel_size(layer.kind), stride_of(layer.kind), cfg.rows);
  return true;
}

// The parameters of a launch: from from to to, weights w (stored for the tile of the set shape).
inline Params params(const Layer& layer, const __half* from, __half* to, float* partial, const void* w) {
  Params p;
  p.in = from;
  p.in_ld = layer.in_ld;
  p.in_plane = static_cast<long>(layer.ih) * layer.iw;
  p.ih = layer.ih;
  p.iw = layer.iw;
  p.out = to;
  p.out_ld = layer.out_ld;
  p.out_ch = layer.out_ch;
  p.oh = layer.oh;
  p.ow = layer.ow;
  p.w = static_cast<const uint4*>(w);
  p.bias = layer.bias.as<const float>();
  p.slope = layer.activation ? layer.slope.as<const float>() : nullptr;
  p.skip = layer.residual ? from : nullptr;
  p.skip_ld = layer.in_ld;
  p.cin = layer.cin;
  p.tiles = layer.tiles;
  p.ksplit = layer.cfg.ksplit;
  p.partial = layer.cfg.ksplit > 1 ? partial : nullptr;
  p.in_gap = layer.in_gap;
  p.out_gap = layer.out_gap;
  return p;
}

inline void enqueue(const Layer& layer, cudaStream_t stream, const Params& p) {
  layer.launch(layer.grid, layer.smem, stream, p);
  if (layer.cfg.ksplit > 1) launch_reduce(layer.kind == Kind::kPhase, layer.phases * layer.cout, stream, p);
}

// Does end f suit the kernel of layer: the full resolution of its output (four times the grid of a phase)?
inline bool finish_fits(const Layer& layer, const FusedFinishParams& f) {
  return layer.finish_tiles > 0 && f.height == 4 * layer.oh && f.width == 4 * layer.ow;
}

// The launch of a layer for the bench (kernels/conv/bench.h), of the set shape (shape), weights w. Every
// shape the bench keeps returns the same bits as the reference: the tuning chooses the speed, never the
// image. layer must live as long as the launch.
inline Bench::Shot bench_shot(const Layer& layer, const void* w) {
  return Bench::Shot{
      .in_bytes = layer.in_bytes(),
      .out_bytes = layer.out_bytes(),
      .partial_bytes = layer.partial_bytes(),
      .enqueue = [&layer, w](cudaStream_t stream, const __half* in, __half* out, float* partial) {
        enqueue(layer, stream, params(layer, in, out, partial, w));
      }};
}

}  // namespace kirari::gpu::cuda::rife_native
