#include "native_packer_bridge.h"

#include "gpu/cuda/backend/rife_native_plan.h"

namespace glue65 {
NativePacket archived_packet(const kirari::gpu::cuda::RifeNativeConv& conv, int padded_cin) {
  namespace rn = kirari::gpu::cuda::rife_native;
  auto dense = rn::dense_weights(conv, rn::Kind::kHalf, padded_cin);
  return {rn::packed_weights(dense, dense.cout), std::move(dense.bias)};
}

std::size_t archived_params_weight_offset() {
  using Params = kirari::gpu::cuda::rife_native::Params;
  static_assert(sizeof(Params) == 128);
  static_assert(offsetof(Params, bias) == 72 && offsetof(Params, slope) == 80);
  return offsetof(Params, w);
}
}  // namespace glue65
