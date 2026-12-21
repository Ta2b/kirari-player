// Sections: RIFE glue and end; Layers.
//
// What is specific to native RIFE around the common plan of the convolutions (kernels/conv/plan.h): the first
// layer of a block that redoes the glue on the fly, the last one that carries the end, and the layers as the
// network (nets/rife/net.cu) launches them. Read by nvcc only (C++20).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/bench.h"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/kernels/conv/stream.h"
#include "gpu/nvidia/nets/rife/kernels.h"
#include "gpu/nvidia/nets/rife/net.h"

// --- RIFE glue and end ---

namespace kirari::gpu::cuda::rife_native {

// The common convolution engine (kernels/conv), which native RIFE completes.
using namespace conv_native;

// The first layer of the last block at full resolution (d = 1), or of the one before at half (d = 2): a 3 × 3
// convolution with stride 2 on the 28 channels of X (32 stored), which nets/rife/glue.cu computes on the fly
// instead of reading them (the glue, nets/rife/fused.cuh). The input tile of one row per warp is 65 × 9
// pixels of X, 65d × 9d full-resolution points; the gathering of each source (the Y of an earlier block, of
// scale scale) takes at most glue_capacity(scale, d) pixels of Y there. Over len + 1 full-resolution points,
// the upscaled Z covers at most ⌈len / scale⌉ + 2 points (coarse_span), the Y half of that rounded up, plus
// one.
__host__ __device__ constexpr int glue_span(int len, int scale) {
  const int z = (len + scale - 1) / scale + 1;
  return (z + 1) / 2 + 1;
}
__host__ __device__ constexpr int glue_capacity(int scale, int reduce) {
  return glue_span(65 * reduce - 1, scale) * glue_span(9 * reduce - 1, scale);
}
using GlueLaunch = void (*)(dim3 grid, int smem, cudaStream_t stream, const Params& p,
                            const FusedGlueParams& g);
// The kernel of this first layer: flows earlier blocks, reduction reduce (the last block of 4.25 or of the
// lite after 4 or 3 flows, d = 1; the one before after 3 or 2, d = 2), a tile of ct outputs (16 or 32, the
// whole layer); null otherwise. Its grid: (⌈ow / 32⌉, ⌈oh / 4⌉, 1).
GlueLaunch pick_glue(ConvSums sums, int flows, int reduce, int ct);
// D2 in FP16 on Ada: sources that are multiples of 4 share texels per 2×2 square.
GlueLaunch pick_d2_taps(std::span<const int> scales);
// D2 in direct FP32 CUDA: fixed plans of the Lite (8, 4) and of 4.25 (8, 8, 4).
GlueLaunch pick_d2_direct32(std::span<const int> scales);
// These two D1 splits at 1080p keep FP32 sums, with known scales and steps.
GlueLaunch pick_d1_direct32(std::span<const int> scales);
// Its shared memory bytes, for sources of scales scales (the last carries 52 channels).
int glue_smem(std::span<const int> scales, int reduce);
// D1 in FP16 on Ada: the narrow tile separates the flow and the warp in the same CUDA block.
inline constexpr int kStagedGlueWidth = 16;
// The fixed scales are only kept for the measured plans and the per-pixel stored encoding.
GlueLaunch pick_staged_glue(std::span<const int> scales);
int staged_glue_smem(std::span<const int> scales);

// The last layer of the last block (the transposed), end included (nets/rife/finish.cu): only its first tile
// of 32 channels (the block's flow and the mask are there), then fused_finish in its epilogue instead of
// writing Y. The kernel of slice kc and of rows rows per warp, for head sums (f16 or f32, one row per warp in
// f16 only); null otherwise. Its grid: (⌈ow / 32⌉, ⌈oh / (4 · rows)⌉, 4); its parameters those of the layer,
// weights stored for a tile of 32, without splitting K.
using FinishLaunch = void (*)(dim3 grid, int smem, cudaStream_t stream, const Params& p,
                              const FusedFinishParams& f);
// shared_phases: the four phases in one CTA (finish_four), requested with FP32 sums only for RIFE 4.22 lite
// at 1920 × 1088 on a 60-SM Ada card (net.cu, finish_layer).
FinishLaunch pick_finish(ConvSums sums, int kc, int rows, bool shared_phases = false);

}  // namespace kirari::gpu::cuda::rife_native

// --- Layers ---

// A native RIFE layer as the network (nets/rife/net.cu) launches it, and its launch for the bench that tunes
// its shape at load time (kernels/conv/bench.h). Read by nvcc only (C++20).

namespace kirari::gpu::cuda::rife_native {

struct Layer {
  Kind kind = Kind::kSame;
  ConvSums sums = ConvSums::kF16;
  Config cfg;
  Launch launch = nullptr;
  int phases = 1, cout = 16, tiles = 1;  // cout: padded to 16, tiles = cout / cfg.ct
  int ih = 0, iw = 0, oh = 0, ow = 0;
  int in_ld = 0, out_ld = 0, out_ch = 0, cin = 0;
  bool residual = false;
  bool activation = false;
  int rejected = 0;  // shapes discarded when tuning: output different from the reference
  DeviceBuffer w, bias, slope;
  dim3 grid;
  int smem = 0;
  // The first layer of the last block at full resolution or of the one before at half, input computed on the
  // fly (pick_glue): its kernel (null otherwise), its weights stored for a tile of the whole layer, its grid,
  // its shared memory, the scales of the glue sources that size it and the reduction of its X.
  GlueLaunch glue = nullptr;
  DeviceBuffer glue_w;
  dim3 glue_grid;
  int glue_smem = 0;
  std::vector<int> glue_scales;
  int glue_reduce = 1;
  GlueLaunch staged_glue = nullptr;
  dim3 staged_glue_grid;
  int staged_glue_smem = 0;
  bool stage_motion = false;
  // The last layer of the last block, end included (pick_finish): its kernel (null otherwise), its weights
  // stored for a tile of 32, its tiles of 32 per phase, its grid and its shared memory.
  FinishLaunch finish = nullptr;
  DeviceBuffer finish_w;
  int finish_tiles = 0;
  dim3 finish_grid;
  int finish_smem = 0;

  std::int64_t in_bytes() const { return std::int64_t{ih} * iw * (in_ld == 0 ? 3 : in_ld) * 2; }
  std::int64_t out_bytes() const {
    const std::int64_t cells = std::int64_t{oh} * ow;
    if (kind == Kind::kPlanes4) return 16 * cells * 2;
    return (kind == Kind::kPhase ? 4 : 1) * cells * out_ld * 2;
  }
  std::int64_t partial_bytes() const {
    return cfg.ksplit > 1 ? align256(std::int64_t{cfg.ksplit} * oh * ow * phases * cout * 4) : 0;
  }
};

// Streaming only changes the schedule of the 3 × 3 ResConv on 64 channels, outside phases and transposed
// borders.
inline bool can_stream(const Layer& layer) {
  return layer.kind == Kind::kSame && layer.residual && layer.cin == 64 && layer.cout == 64 &&
         layer.phases == 1 && layer.ih == layer.oh && layer.iw == layer.ow;
}

inline bool can_reside(const Layer& layer, const Config& cfg) {
  const int channels = layer.cin;
  const bool sums_fit =
      (layer.sums == ConvSums::kF16 && cfg.rows == 1) || (layer.sums == ConvSums::kF32 && cfg.rows == 2);
  return layer.kind == Kind::kSame && sums_fit && layer.residual && layer.activation && channels == 32 &&
         layer.cout == channels && layer.in_ld == channels && layer.out_ld == channels &&
         layer.out_ch == channels && layer.phases == 1 && layer.ih == layer.oh && layer.iw == layer.ow &&
         cfg.kc == 32 && cfg.ct == channels && cfg.ksplit == 1 && !cfg.ahead && cfg.bands == 0 &&
         !cfg.compact_encoder;
}

// The shape cfg for this layer: launch, grid, shared memory; false if no kernel does it.
inline bool shape(Layer& layer, const Config& cfg) {
  const bool stream = cfg.bands > 0;
  if (stream && !can_stream(layer)) return false;
  if (cfg.resident_residual && !can_reside(layer, cfg)) return false;
  const Launch launch = cfg.resident_residual ? pick_resident_residual(layer.sums)
                        : cfg.compact_encoder ? pick_compact_encoder(layer.sums, layer.kind, cfg)
                        : stream              ? pick_stream(layer.sums, layer.kind, cfg)
                                 : pick_for(layer.sums, layer.kind, cfg.kc, cfg.ct, cfg.rows, cfg.ahead);
  if (launch == nullptr || layer.cin % cfg.kc != 0 || layer.cout % cfg.ct != 0) return false;
  layer.cfg = cfg;
  layer.launch = launch;
  layer.tiles = layer.cout / cfg.ct;
  const int th = kWarps * cfg.rows;
  const int tiles_y = (layer.oh + th - 1) / th;
  const int grid_y = stream ? conv_stream::strips_for(tiles_y, cfg.bands) : tiles_y;
  layer.grid = dim3(static_cast<unsigned>((layer.ow + kTW - 1) / kTW), static_cast<unsigned>(grid_y),
                    static_cast<unsigned>(layer.phases * layer.tiles * cfg.ksplit));
  if (cfg.compact_encoder && layer.kind == Kind::kImage) {
    using Input = Geometry<3, 2, 1>;
    layer.smem = std::max(Input::kIR * Input::kIC * static_cast<int>(sizeof(uint2)),
                          th * kTW * (cfg.ct + 8) * static_cast<int>(sizeof(__half)));
  } else {
    layer.smem = stream
                     ? conv_stream::smem_bytes(cfg.kc, cfg.rows)
                     : smem_bytes(cfg.kc, cfg.ct, kernel_size(layer.kind), stride_of(layer.kind), cfg.rows);
  }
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
  p.out_plane = 4L * layer.oh * layer.ow;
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
  return p;
}

inline void enqueue(const Layer& layer, cudaStream_t stream, const Params& p) {
  layer.launch(layer.grid, layer.smem, stream, p);
  if (layer.cfg.ksplit > 1) launch_reduce(layer.kind == Kind::kPhase, layer.phases * layer.cout, stream, p);
}

// Does glue g suit the computed-input kernel of layer: same reduction, X at the size of the layer's input and
// the frame d times larger, X with pitch 32 or compact flow at full resolution, sources at the expected
// scales, stored with pitch 56?
inline bool glue_fits(const Layer& layer, const FusedGlueParams& g) {
  const int d = layer.glue_reduce;
  const bool valid_pitch = g.x_pitch == 32 || (d == 1 && g.x_pitch == kRifeCompactFlowPitch);
  if (layer.glue == nullptr || g.reduce != d || !valid_pitch || g.out_height != layer.ih ||
      g.out_width != layer.iw || g.height != d * layer.ih || g.width != d * layer.iw ||
      g.flows != static_cast<int>(layer.glue_scales.size()))
    return false;
  for (int j = 0; j < g.flows; ++j)
    if (g.source[j].scale != layer.glue_scales[static_cast<std::size_t>(j)] || g.source[j].pitch != 56)
      return false;
  return true;
}

// Does end f suit the kernel of layer: the full resolution of its output (Z, twice Y, itself twice the grid
// of each phase)?
inline bool finish_fits(const Layer& layer, const FusedFinishParams& f) {
  return layer.finish != nullptr && f.height == 4 * layer.oh && f.width == 4 * layer.ow &&
         (f.x_pitch == 0 || f.x_pitch == 32 || f.x_pitch == kRifeCompactFlowPitch);
}

// The launch of a layer for the bench (kernels/conv/bench.h), of the set shape (shape), weights w. Every
// shape the bench keeps returns the same bits as the reference: the tuning chooses the speed, never the
// image. The compiled presets of the reference card are not benched, and those that split K do not return the
// reference's bits (nets/rife/engine.cpp). layer must live as long as the launch.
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
