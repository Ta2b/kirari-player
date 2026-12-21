// Fused TemporalFix (kernels/spec/tfix_fused.h): the fused encoder (2 × 2 mean, pyramid) and the blocks'
// inputs (X0, then the glue of X1 and X2). The confidence head and the blend: tfix_blend_kernels.cu.
// Reference for each step: tools/temporalfix/fused_reference.py.
#include "gpu/nvidia/nets/tfix/tfix_glue.cuh"

namespace kirari::gpu::cuda {
namespace {

using tfix::Axis;
using tfix::half_ptr;

constexpr int kTile = 16;

__constant__ int kSupportFrame[kernels::kTfixSupports] = {0, 1, 2, 4, 5, 6};
__constant__ float kTime[kernels::kTfixSupports] = {-1.0F,           -0.66650390625F, -0.333251953125F,
                                                    0.333251953125F, 0.66650390625F,  1.0F};

__global__ void pool_kernel(const __half* rgb, __half* image, int height, int width) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= width || y >= height) return;
  const int w2 = 2 * width;
  const long long plane2 = 4LL * height * width;
  const long long plane = static_cast<long long>(height) * width;
  for (int c = 0; c < kernels::kTfixImage; ++c) {
    const __half* p = rgb + c * plane2 + static_cast<long long>(2 * y) * w2 + 2 * x;
    const float sum = __half2float(p[0]) + __half2float(p[1]) + __half2float(p[w2]) + __half2float(p[w2 + 1]);
    image[c * plane + static_cast<long long>(y) * width + x] = __float2half_rn(0.25F * sum);
  }
}

// The 5 × 5 blur (zero borders) of a plane at the two rows y0, y0 + dy and two columns x0, x0 + dx, then the
// bilinear blend of the four: the read of a level point.
__device__ float blurred_sample(const __half* plane, int height, int width, const Axis& ax, const Axis& ay) {
  constexpr float kBinomial[5] = {1.0F / 16, 4.0F / 16, 6.0F / 16, 4.0F / 16, 1.0F / 16};
  float rows[6][2];
#pragma unroll
  for (int r = 0; r < 6; ++r) {
    const int y = ay.i0 - 2 + r;
    float patch[6];
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      const int x = ax.i0 - 2 + c;
      patch[c] = (y >= 0 && y < height && x >= 0 && x < width) ? tfix::at(plane, y, x, width) : 0.0F;
    }
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      float sum = 0.0F;
#pragma unroll
      for (int k = 0; k < 5; ++k) sum += kBinomial[k] * patch[d + k];
      rows[r][d] = sum;
    }
  }
  float v[2][2];
#pragma unroll
  for (int d = 0; d < 2; ++d) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float sum = 0.0F;
#pragma unroll
      for (int k = 0; k < 5; ++k) sum += kBinomial[k] * rows[d + k][e];
      v[d][e] = sum;
    }
  }
  const int dx = ax.i1 - ax.i0;
  const int dy = ay.i1 - ay.i0;
  return warp::lerp2(v[0][0], v[0][dx], v[dy][0], v[dy][dx], ax, ay);
}

// One thread per point of a level (blockIdx.z), the seven channels.
__global__ void pyramid_kernel(const __half* image, const __half* traits, __half* packed, int height,
                               int width, unsigned long long off0, unsigned long long off1,
                               unsigned long long off2) {
  const int level = static_cast<int>(blockIdx.z);
  const int s = 8 >> level;
  const int lh = (height + s - 1) / s;
  const int lw = (width + s - 1) / s;
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= lw || y >= lh) return;
  const Axis ax = tfix::resize_axis(x, width, lw);
  const Axis ay = tfix::resize_axis(y, height, lh);
  const unsigned long long offset = level == 0 ? off0 : (level == 1 ? off1 : off2);
  __half* out = packed + offset;
  const long long plane = static_cast<long long>(height) * width;
  const long long lplane = static_cast<long long>(lh) * lw;
  for (int c = 0; c < kernels::kTfixPyramid; ++c) {
    const __half* src =
        c < kernels::kTfixImage ? image + c * plane : traits + (c - kernels::kTfixImage) * plane;
    out[c * lplane + static_cast<long long>(y) * lw + x] =
        __float2half_rn(blurred_sample(src, height, width, ax, ay));
  }
}

// X0: one thread per point of level 8 and per support (blockIdx.z).
__global__ void first_kernel(TfixShape s) {
  const int k = static_cast<int>(blockIdx.z);
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= s.lw[0] || y >= s.lh[0]) return;
  const long long plane = static_cast<long long>(s.lh[0]) * s.lw[0];
  const long long at = static_cast<long long>(y) * s.lw[0] + x;
  const __half* center = tfix::pyramid(s, kernels::kTfixCenter, 0);
  const __half* support = tfix::pyramid(s, kSupportFrame[k], 0);
  const tfix::View out = tfix::view(s, s.x[0], s.xld[0], plane, k);
  __half o[kernels::kTfixX0];
#pragma unroll
  for (int c = 0; c < kernels::kTfixImage; ++c) {
    o[c] = center[c * plane + at];
    o[3 + c] = support[c * plane + at];
  }
#pragma unroll
  for (int c = 0; c < kernels::kTfixTraits; ++c) {
    o[6 + c] = center[(3 + c) * plane + at];
    o[10 + c] = support[(3 + c) * plane + at];
  }
  o[14] = __float2half_rn(kTime[k]);
  tfix::store_point(out, at, o);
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
  tfix::glue_point(s, level, k, kSupportFrame[k], kTime[k], x, y, o);
  const long long plane = static_cast<long long>(dh) * dw;
  tfix::store_point(tfix::view(s, s.x[level], s.xld[level], plane, k), static_cast<long long>(y) * dw + x, o);
}

dim3 grid_for(int width, int height, int z) {
  return {static_cast<unsigned>((width + kTile - 1) / kTile),
          static_cast<unsigned>((height + kTile - 1) / kTile), static_cast<unsigned>(z)};
}

}  // namespace

TfixShape tfix_shape(int height, int width, bool half, void* zone, bool native,
                     kernels::TfixCompact compact) {
  if (!native) compact = {};
  const kernels::TfixPacked packed = kernels::tfix_packed(height, width, half);
  const kernels::TfixLayout layout = kernels::tfix_layout(height, width, half, native, 0, compact);
  TfixShape s;
  s.height = height;
  s.width = width;
  s.half = half;
  s.image = packed.image;
  s.traits = packed.traits;
  for (int l = 0; l < kernels::kTfixLevels; ++l) {
    const auto i = static_cast<std::size_t>(l);
    s.pyramid[l] = packed.pyramid[i];
    s.x[l] = layout.x[i];
    s.y[l] = layout.y[i];
  }
  for (int l = 0; l < kernels::kTfixLevels; ++l) {
    const kernels::TfixDims level = kernels::tfix_level(l, height, width);
    const kernels::TfixDims y = kernels::tfix_block_y(l, height, width);
    s.lh[l] = level.height;
    s.lw[l] = level.width;
    s.yh[l] = y.height;
    s.yw[l] = y.width;
  }
  s.native = native;
  for (int b = 0; b < kernels::kTfixLevels; ++b)
    s.xld[b] = kernels::tfix_in_ld(b == 0 ? kernels::kTfixX0 : kernels::kTfixX, native);
  s.yld = kernels::tfix_out_ld(kernels::kTfixY, native);
  s.flow_compact = compact.flow2;
  s.flow1_compact = compact.flow1;
  s.conf_ld = compact.flow2 ? kernels::kTfixHeadCompactLd : kernels::tfix_in_ld(kernels::kTfixConf, native);
  s.conf_out_ld = kernels::tfix_out_ld(1, native);
  s.conf_in = layout.conf_in;
  s.mask_half = layout.mask_half;
  s.conf_out = layout.conf_out;
  s.net_out = layout.net_out;
  s.zone = zone;
  s.table = reinterpret_cast<const TfixTable*>(static_cast<std::byte*>(zone) + layout.table * 2U);
  return s;
}

cudaError_t launch_tfix_pool(const void* rgb, void* packed, int height, int width, cudaStream_t stream) {
  const kernels::TfixPacked p = kernels::tfix_packed(height, width, true);
  pool_kernel<<<grid_for(width, height, 1), dim3(kTile, kTile), 0, stream>>>(
      static_cast<const __half*>(rgb), static_cast<__half*>(packed) + p.image, height, width);
  return cudaGetLastError();
}

cudaError_t launch_tfix_pyramid(const void* image, void* packed, int height, int width, bool half,
                                cudaStream_t stream) {
  const kernels::TfixPacked p = kernels::tfix_packed(height, width, half);
  auto* out = static_cast<__half*>(packed);
  const __half* source = half ? out + p.image : static_cast<const __half*>(image);
  const kernels::TfixDims l2 = kernels::tfix_level(2, height, width);
  pyramid_kernel<<<grid_for(l2.width, l2.height, kernels::kTfixLevels), dim3(kTile, kTile), 0, stream>>>(
      source, out + p.traits, out, height, width, p.pyramid[0], p.pyramid[1], p.pyramid[2]);
  return cudaGetLastError();
}

cudaError_t launch_tfix_first(const TfixShape& shape, cudaStream_t stream) {
  const kernels::TfixDims l = kernels::tfix_level(0, shape.height, shape.width);
  first_kernel<<<grid_for(l.width, l.height, kernels::kTfixSupports), dim3(kTile, kTile), 0, stream>>>(shape);
  return cudaGetLastError();
}

cudaError_t launch_tfix_glue(const TfixShape& shape, int level, cudaStream_t stream) {
  if (level < 1 || level > 2) return cudaErrorInvalidValue;
  const kernels::TfixDims l = kernels::tfix_level(level, shape.height, shape.width);
  glue_kernel<<<grid_for(l.width, l.height, kernels::kTfixSupports), dim3(kTile, kTile), 0, stream>>>(shape,
                                                                                                      level);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
