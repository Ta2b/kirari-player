// The weights of the native convolutions in FP16 (kernels/conv/weights.cu), shared by the networks whose
// kernels read them in the order of the mma's B fragments. Read by nvcc only (C++20).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda::conv_native {

// Where the next tensor of a zone can start.
constexpr std::int64_t align256(std::int64_t bytes) {
  return (bytes + 255) / 256 * 256;
}

// The weights of a layer in FP16, [cout][tap][cin] (cout and cin padded to 16 with zeros), the beta of a
// folded residual (w · s, b · s), and its biases.
struct Dense {
  int cout = 0;
  int taps = 9;
  int cin = 0;
  std::vector<__half> w;
  std::vector<float> bias;

  std::uint32_t bits(int output, int tap, int input) const {
    return __half_as_ushort(w[static_cast<std::size_t>((output * taps + tap) * cin + input)]);
  }
};
Dense dense_weights(const RifeNativeConv& conv, int cin);
// The weights stored in the order of the mma B fragments for a tile of ct outputs: one package per tile.
std::vector<std::uint32_t> packed_weights(const Dense& dense, int ct);

}  // namespace kirari::gpu::cuda::conv_native
