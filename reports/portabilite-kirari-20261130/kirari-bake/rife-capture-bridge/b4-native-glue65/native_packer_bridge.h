#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kirari::gpu::cuda {
struct RifeNativeConv;
}

namespace glue65 {
struct NativePacket {
  std::vector<std::uint32_t> weights;
  std::vector<float> bias;
};

NativePacket archived_packet(const kirari::gpu::cuda::RifeNativeConv& conv, int padded_cin);
std::size_t archived_params_weight_offset();
}  // namespace glue65
