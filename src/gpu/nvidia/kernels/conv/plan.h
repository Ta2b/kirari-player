// The plan of the native convolutions, shared by RIFE, DistilDRBA, TemporalFix and GMFSS: the ways to launch
// a layer (Kind), the shape a tuning chooses for each (Config), the kernel of each shape
// (kernels/conv/pick.cu) and the layout of the weights in FP16 (kernels/conv/weights.cu). The prologues and
// epilogues specific to a network (RIFE's glue and end) stay in their network (nets/rife/plan.h). Read by
// nvcc only (C++20).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <span>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/stream.h"
#include "gpu/nvidia/kernels/conv/sums.h"

namespace kirari::gpu::cuda::conv_native {

// The ways to launch a layer.
enum class Kind : std::uint8_t {
  kSame,     // 3 × 3, stride 1
  kHalf,     // 3 × 3, stride 2
  kImage,    // 3 × 3, stride 2, from the three planes of a frame (first layer of the encoder)
  kPhase,    // 4 × 4 transposed with stride 2, one phase per blockIdx.z, output per pixel
  kPlanes4,  // encoder transposed, 3 × 3 at the 16 outputs phase · 4 + c, output in four planes
  kShuffle,  // native GMFSS (nets/gmfss/plan.cuh): 3 × 3 with stride 1 followed by PixelShuffle(2), by phases
};

// The shape of a layer: slice of the input channels (kc), tile of the output channels (ct), rows per warp
// (rows: the pixel tile is 4 · rows rows by 32 columns), parts of K (ksplit), weights of the whole next tap
// loaded during the current tap (ahead), at the cost of a second set of registers. bands: the streaming shape
// (kernels/conv/stream.cuh), at most bands bands per block; 0, the tile of conv_kernel.
struct Config {
  int kc = 16;
  int ct = 16;
  int rows = 2;
  int ksplit = 1;
  bool ahead = false;
  int bands = 0;
  bool compact_encoder = false;
  bool resident_residual = false;
};

constexpr int kernel_size(Kind kind) {
  return kind == Kind::kPhase ? 2 : 3;
}
constexpr int stride_of(Kind kind) {
  return kind == Kind::kHalf || kind == Kind::kImage ? 2 : 1;
}

using Launch = void (*)(dim3 grid, int smem, cudaStream_t stream, const Params& p);

// What bounds the shapes of a layer: input and output channels (padded to 16), output grid, phases (4 for a
// block transposed).
struct Extent {
  int cin = 16;
  int cout = 16;
  int oh = 0;
  int ow = 0;
  int phases = 1;
};

// The kernel of this shape, or null if it does not exist: 64-column tile except with f16 sums (its 128 f32
// accumulator registers spill), one row per warp in f32 or with stride 2 (not built), weights ahead only with
// stride 1 (kSame), slice of 32 or 64, except f32: the ResConv of the blocks, where the weights of a wide
// layer come from L2.
Launch pick_for(ConvSums sums, Kind kind, int kc, int ct, int rows, bool ahead = false);
// ResConv K32 and C32: one row per warp with FP16 sums, two with FP32 sums. See can_reside for the interface.
Launch pick_resident_residual(ConvSums sums);
// Exact encoder shapes: RGB without padding in shared memory, transposed without zero taps.
Launch pick_compact_encoder(ConvSums sums, Kind kind, const Config& cfg);
// The first three convolutions of the GridNet can read the planes of groups of eight channels.
Launch pick_blocked8(ConvSums sums, const Config& cfg);
// The shapes to try when tuning: every slice, tile, height and ahead that a kernel does, each without
// splitting K, and split enough for two waves on sms multiprocessors when its grid makes fewer (the coarse
// blocks, 30 × 17 pixels at 1/32 of 1080p), at most one part per tap and slice. Neither the encoder nor a
// layer read from the frame splits K: at full size, their grid already fills the card.
std::vector<Config> configs(ConvSums sums, Kind kind, const Extent& extent, int sms);
// The streaming shape (Config::bands > 0): its kernel, or null if it does not exist (3 × 3 with stride 1,
// slice of 64 and one row per warp; tile of 64 with f16 sums, of 32 with f16 or mixed sums); its shapes to
// try, when the whole input fits in one slice (bands per block: conv_stream::band_counts). Native GMFSS and
// the ResConv 64 of native RIFE add them to those of configs.
Launch pick_stream(ConvSums sums, Kind kind, const Config& cfg);
std::vector<Config> stream_configs(ConvSums sums, Kind kind, const Extent& extent, int sms);
const char* sums_name(ConvSums sums);
// The end of a layer with K split (reduce_kernel), width: channels of the z grid.
void launch_reduce(bool phase, int width, cudaStream_t stream, const Params& p);

// The weights of a layer in FP16, [phase][cout][tap][cin] (cout and cin padded to 16 with zeros), the beta of
// a folded residual (w · s, b · s), and its biases [phase][cout]. A single phase except for a block
// transposed; the encoder's transposed as 16 outputs phase · 4 + c over 9 taps.
struct Dense {
  int phases = 1;
  int cout = 0;
  int taps = 9;
  int cin = 0;
  std::vector<__half> w;
  std::vector<float> bias;
};
Dense dense_weights(const RifeNativeConv& conv, Kind kind, int cin);
// The weights stored in the order of the mma B fragments for a tile of ct outputs: one package per phase and
// per tile.
std::vector<std::uint32_t> packed_weights(const Dense& dense, int ct);

}  // namespace kirari::gpu::cuda::conv_native
