// The plan of the native convolutions, shared by TemporalFix, GMFSS and ArtCNN: the ways to launch a layer
// (Kind), its shape (Config), the kernel of each shape (kernels/conv/pick.cu) and the layout of the weights
// in FP16 (kernels/conv/weights.cu). The layers that do more than a convolution stay in their network. Read
// by nvcc only (C++20).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <span>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda::conv_native {

// Where the next tensor of a zone can start.
constexpr std::int64_t align256(std::int64_t bytes) {
  return (bytes + 255) / 256 * 256;
}

// The ways to launch a layer.
enum class Kind : std::uint8_t {
  kSame,     // 3 × 3, stride 1
  kHalf,     // 3 × 3, stride 2
  kImage,    // 3 × 3, stride 2, from the three planes of a frame (first layer of the encoder)
  kPhase,    // 4 × 4 transposed with stride 2, one phase per blockIdx.z, output per pixel
  kShuffle,  // native GMFSS (nets/gmfss/plan.cuh): 3 × 3 with stride 1 followed by PixelShuffle(2), by phases
};

// The shape of a layer: slice of the input channels (kc), tile of the output channels (ct), rows per warp
// (rows: the pixel tile is 4 · rows rows by 32 columns).
struct Config {
  int kc = 16;
  int ct = 16;
  int rows = 2;
};

constexpr int kernel_size(Kind kind) {
  return kind == Kind::kPhase ? 2 : 3;
}
constexpr int stride_of(Kind kind) {
  return kind == Kind::kHalf || kind == Kind::kImage ? 2 : 1;
}

using Launch = void (*)(dim3 grid, int smem, cudaStream_t stream, const Params& p);

// The kernel of this shape in FP32 sums, or null if it does not exist: no 64-column tile (its 128 accumulator
// registers spill), two rows per warp at stride 1, one at stride 2.
Launch pick_for(Kind kind, int kc, int ct, int rows);
// The first three convolutions of the GridNet can read the planes of groups of eight channels.
Launch pick_blocked8(const Config& cfg);

// The weights of a layer in FP16, [phase][cout][tap][cin] (cout and cin padded to 16 with zeros), the beta of
// a folded residual (w · s, b · s), and its biases [phase][cout]. A single phase except for a block
// transposed.
struct Dense {
  int phases = 1;
  int cout = 0;
  int taps = 9;
  int cin = 0;
  std::vector<__half> w;
  std::vector<float> bias;

  // The bits of a weight of the first phase.
  std::uint32_t bits(int output, int tap, int input) const {
    return __half_as_ushort(w[static_cast<std::size_t>((output * taps + tap) * cin + input)]);
  }
};
Dense dense_weights(const RifeNativeConv& conv, Kind kind, int cin);
// The weights stored in the order of the mma B fragments for a tile of ct outputs: one package per phase and
// per tile.
std::vector<std::uint32_t> packed_weights(const Dense& dense, int ct);

}  // namespace kirari::gpu::cuda::conv_native
