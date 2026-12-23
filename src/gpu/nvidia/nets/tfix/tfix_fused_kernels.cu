// The inputs of TemporalFix's blocks (kernels/spec/tfix_fused.h): X0, then the glue of X1 and X2. Reference:
// tools/temporalfix/fused_reference.py.
#include "gpu/nvidia/nets/tfix/tfix_glue.cuh"

namespace kirari::gpu::cuda {
namespace {

constexpr int kTile = 16;

// X0: one thread per point of level 8 and per support (blockIdx.z).
__global__ void first_kernel(TfixShape s) {
  const int k = static_cast<int>(blockIdx.z);
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= s.lw[0] || y >= s.lh[0]) return;
  const long long plane = static_cast<long long>(s.lh[0]) * s.lw[0];
  const long long at = static_cast<long long>(y) * s.lw[0] + x;
  const auto* center = static_cast<const __half*>(s.table->frames[kernels::kTfixCenter].coarse) + at;
  const auto* support = static_cast<const __half*>(s.table->frames[tfix::frame_of(k)].coarse) + at;
  __half o[kernels::kTfixX0];
#pragma unroll
  for (int c = 0; c < kernels::kTfixImage; ++c) {
    o[c] = center[c * plane];
    o[3 + c] = support[c * plane];
  }
#pragma unroll
  for (int c = 0; c < kernels::kTfixTraits; ++c) {
    o[6 + c] = center[(3 + c) * plane];
    o[10 + c] = support[(3 + c) * plane];
  }
  o[14] = __float2half_rn(tfix::kTimes[k]);
  tfix::store_point(reinterpret_cast<uint4*>(s.x[0]) + (k * plane + at) * 2, o);  // sixteen channels
}

// X_level (1 or 2): one thread per point of the level and per support (blockIdx.z).
__global__ void glue_kernel(TfixShape s, int level) {
  const int k = static_cast<int>(blockIdx.z);
  const int dh = s.lh[level];
  const int dw = s.lw[level];
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= dw || y >= dh) return;
  __half o[kernels::kTfixX];
  tfix::glue_point(s, level, k, x, y, o);
  const long long at = (static_cast<long long>(k) * dh + y) * dw + x;
  tfix::store_point(reinterpret_cast<uint4*>(s.x[level]) + at * 4, o);  // thirty-two channels
}

dim3 grid_for(int width, int height) {
  return {static_cast<unsigned>((width + kTile - 1) / kTile),
          static_cast<unsigned>((height + kTile - 1) / kTile), kernels::kTfixSupports};
}

}  // namespace

tfix::LastFlow TfixShape::last_flow() const {
  constexpr int kLast = kernels::kTfixLevels - 1;
  tfix::LastFlow f;
  f.table = reinterpret_cast<const char*>(y[kLast]);
  f.table_height = yh[kLast];
  f.table_width = yw[kLast];
  f.given = reinterpret_cast<const char*>(flow[kLast]);
  f.step = flow_ld[kLast] * 2;
  f.height = lh[kLast];
  f.width = lw[kLast];
  return f;
}

TfixZone tfix_zone(int height, int width, const TfixGlued& glued, void* zone) {
  constexpr int kFlowAt = 24;  // its channel in the input of a block
  TfixZone z;
  const auto take = [&](std::int64_t halves) {
    auto* const at = reinterpret_cast<__half*>(reinterpret_cast<std::uintptr_t>(zone) + z.bytes);
    z.bytes += kernels::tfix_align(static_cast<std::size_t>(halves)) * 2U;
    return at;
  };
  TfixShape& s = z.shape;
  z.table = reinterpret_cast<tfix::Table*>(take(sizeof(tfix::Table) / 2));
  s.table = z.table;
  for (int b = 0; b < kernels::kTfixLevels; ++b) {
    const kernels::TfixDims x = kernels::tfix_block_x(b, height, width),
                            y = kernels::tfix_block_y(b, height, width);
    s.lh[b] = x.height;
    s.lw[b] = x.width;
    s.yh[b] = y.height;
    s.yw[b] = y.width;
    const bool alone = b > 0 && glued[static_cast<std::size_t>(b)];
    const int ld = alone ? 2 : kernels::tfix_in_ld(x.channels, true);
    s.x[b] = take(std::int64_t{kernels::kTfixSupports} * ld * x.plane());
    s.flow[b] = alone ? s.x[b] : s.x[b] + kFlowAt;
    s.flow_ld[b] = ld;
    s.y[b] = take(std::int64_t{kernels::kTfixSupports} * TfixShape::kOut * y.plane());
  }
  s.confidence = take(kernels::kTfixSupports * kernels::tfix_level(2, height, width, 1).plane());
  return z;
}

cudaError_t launch_tfix_first(const TfixShape& shape, cudaStream_t stream) {
  first_kernel<<<grid_for(shape.lw[0], shape.lh[0]), dim3(kTile, kTile), 0, stream>>>(shape);
  return cudaGetLastError();
}

cudaError_t launch_tfix_glue(const TfixShape& shape, int level, cudaStream_t stream) {
  if (level < 1 || level > 2) return cudaErrorInvalidValue;
  glue_kernel<<<grid_for(shape.lw[level], shape.lh[level]), dim3(kTile, kTile), 0, stream>>>(shape, level);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
