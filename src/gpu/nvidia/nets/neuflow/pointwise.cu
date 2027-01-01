// The 1 × 1 convolutions of the native NeuFlow (nets/neuflow/pointwise.h).
// On sm_80+, runs a dedicated INT8 IMMA.16832.S8 kernel with per-output-channel quantized weights and
// per-pixel per-k64-slice dynamic activation quantization. Keeps the FP16 backbone kernel on sm_75.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/gmflow/backbone.cuh"
#include "gpu/nvidia/nets/neuflow/pointwise.h"

namespace kirari::gpu::cuda::neuflow {
namespace {

namespace gb = gmflow_backbone;
namespace cn = conv_native;

constexpr int kTile = 64;  // inputs of a slice, outputs of a block
constexpr int kRows = 1;
constexpr int kHigh = gb::kWarps * kRows;
using G = cn::Geometry<1, 1, kRows>;
constexpr int kStride = (kTile + 8) * static_cast<int>(sizeof(__half));
constexpr int kShared = std::max(G::kIR * G::kIC * kStride, kHigh* gb::kTW* kStride + gb::kReduceBytes);
static_assert(kShared <= 48 * 1024);

// --- INT8 (sm_80+) ---

constexpr int kInt8Pix = 128;      // pixels per block (8 warps × 16 pixels)
constexpr int kInt8Threads = 256;  // 8 warps
constexpr int kInt8XStageBytes = kInt8Pix * kTile * static_cast<int>(sizeof(__half));  // 16 KB
constexpr int kInt8WStageBytes = 2 * 4 * 32 * static_cast<int>(sizeof(uint4));        // 4 KB
constexpr int kInt8Shared = 2 * (kInt8XStageBytes + kInt8WStageBytes);                 // 40 KB
static_assert(kInt8Shared <= 48 * 1024);

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ std::uint32_t as_u32(__half2 v) {
  return *reinterpret_cast<const std::uint32_t*>(&v);
}
__device__ __forceinline__ __half2 as_h2(std::uint32_t v) {
  return *reinterpret_cast<const __half2*>(&v);
}
__device__ __forceinline__ uint2 lds64(std::uint32_t addr) {
  uint2 r;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(addr));
  return r;
}
__device__ __forceinline__ std::uint32_t quant4_half2(uint2 v, __half2 inv) {
  const __half2 bias = __float2half2_rn(1536.F);
  const std::uint32_t a = as_u32(__hfma2(as_h2(v.x), inv, bias));
  const std::uint32_t b = as_u32(__hfma2(as_h2(v.y), inv, bias));
  return __byte_perm(a, b, 0x6420);
}
__device__ __forceinline__ std::uint32_t swiz_byte(int row, int chunk) {
  return static_cast<std::uint32_t>(row * 128 + ((chunk ^ (row & 7)) << 4));
}

// Each block handles 128 pixels × 64 outputs, stepping through cin in slices of 64 channels.
__global__ void __launch_bounds__(kInt8Threads, 1)
    pointwise_int8_kernel(const __half* __restrict__ in, __half* __restrict__ out,
                          const uint4* __restrict__ w, const float* __restrict__ w_scale,
                          const float* __restrict__ bias, int cin, int cout, int pixels) {
  extern __shared__ __align__(128) unsigned char smem[];
  const std::uint32_t x_base = ptx::smem_u32(smem);
  const std::uint32_t w_base = x_base + 2U * kInt8XStageBytes;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int p0 = static_cast<int>(blockIdx.x) * kInt8Pix;
  const int oc0 = static_cast<int>(blockIdx.y) * kTile;
  const int k_slices = cin / kTile;
  const uint4* const w_oc = w + static_cast<std::size_t>(blockIdx.y) * (k_slices * kInt8Threads);

  const auto issue_load = [&](int s, int stage) {
    const std::uint32_t xs = x_base + static_cast<std::uint32_t>(stage * kInt8XStageBytes);
    const std::uint32_t ws = w_base + static_cast<std::uint32_t>(stage * kInt8WStageBytes);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = i * kInt8Threads + tid;
      const int row = idx >> 3, chunk = idx & 7;
      const int pix = p0 + row;
      const bool ok = pix < pixels;
      const __half* const src =
          in + static_cast<std::size_t>(ok ? pix : 0) * cin + s * kTile + chunk * 8;
      ptx::cp_async16(xs + swiz_byte(row, chunk), src, ok);
    }
    ptx::cp_async16(ws + static_cast<std::uint32_t>(tid * 16),
                    w_oc + static_cast<std::size_t>(s) * kInt8Threads + tid, true);
    ptx::cp_async_commit();
  };

  // Accumulate in FP32 across k64 slices: [n16][n8][m_row 0=g, 1=g+8][col_pair 0=2t, 1=2t+1].
  float facc[4][2][2][2];
#pragma unroll
  for (int n = 0; n < 4; ++n)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int p = 0; p < 2; ++p) facc[n][j][r][p] = 0.F;

  issue_load(0, 0);
  if (k_slices > 1) issue_load(1, 1);

  for (int s = 0; s < k_slices; ++s) {
    const int stage = s & 1;
    if (s + 1 < k_slices)
      ptx::cp_async_wait<1>();
    else
      ptx::cp_async_wait<0>();
    __syncthreads();

    const std::uint32_t xs = x_base + static_cast<std::uint32_t>(stage * kInt8XStageBytes);
    const std::uint32_t ws = w_base + static_cast<std::uint32_t>(stage * kInt8WStageBytes);

    // Load 4 k16 chunks per row (16 halves each, covering all 64 channels of the slice).
    uint2 x_raw[2][4];
    __half2 top[2] = {__float2half2_rn(0.F), __float2half2_rn(0.F)};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = warp * 16 + r * 8 + g;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const int k0 = kc * 16 + t * 4;
        const std::uint32_t addr = xs + swiz_byte(row, k0 >> 3) + static_cast<std::uint32_t>((k0 & 4) * 2);
        const uint2 v = lds64(addr);
        x_raw[r][kc] = v;
        top[r] = __hmax2(top[r], as_h2(v.x & 0x7fff7fffU));
        top[r] = __hmax2(top[r], as_h2(v.y & 0x7fff7fffU));
      }
    }
    float sx[2];
    __half2 inv_x[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float2 tf = __half22float2(top[r]);
      const float peak = fmaxf(ptx::quad_max(fmaxf(tf.x, tf.y)), 1.F / 256.F);
      const float inv = 126.5F * ptx::inverse_fast(peak);
      sx[r] = peak * (1.F / 126.5F);
      inv_x[r] = __float2half2_rn(inv);
    }

    const std::uint32_t a0[4] = {quant4_half2(x_raw[0][0], inv_x[0]), quant4_half2(x_raw[1][0], inv_x[1]),
                                 quant4_half2(x_raw[0][1], inv_x[0]), quant4_half2(x_raw[1][1], inv_x[1])};
    const std::uint32_t a1[4] = {quant4_half2(x_raw[0][2], inv_x[0]), quant4_half2(x_raw[1][2], inv_x[1]),
                                 quant4_half2(x_raw[0][3], inv_x[0]), quant4_half2(x_raw[1][3], inv_x[1])};

#pragma unroll
    for (int n16 = 0; n16 < 4; ++n16) {
      const uint4 b0 = ptx::lds128(ws + static_cast<std::uint32_t>((n16 * 32 + lane) * 16));
      const uint4 b1 = ptx::lds128(ws + static_cast<std::uint32_t>((4 * 32 + n16 * 32 + lane) * 16));
      std::uint32_t acc0[4] = {0U, 0U, 0U, 0U};
      std::uint32_t acc1[4] = {0U, 0U, 0U, 0U};
      ptx::mma_s8(acc0, a0, b0.x, b0.y);
      ptx::mma_s8(acc0, a1, b1.x, b1.y);
      ptx::mma_s8(acc1, a0, b0.z, b0.w);
      ptx::mma_s8(acc1, a1, b1.z, b1.w);
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        facc[n16][0][0][p] = fmaf(static_cast<float>(static_cast<int>(acc0[p])), sx[0], facc[n16][0][0][p]);
        facc[n16][0][1][p] =
            fmaf(static_cast<float>(static_cast<int>(acc0[2 + p])), sx[1], facc[n16][0][1][p]);
        facc[n16][1][0][p] = fmaf(static_cast<float>(static_cast<int>(acc1[p])), sx[0], facc[n16][1][0][p]);
        facc[n16][1][1][p] =
            fmaf(static_cast<float>(static_cast<int>(acc1[2 + p])), sx[1], facc[n16][1][1][p]);
      }
    }
    if (s + 2 < k_slices) {
      // Wait for all warps to finish reading stage before overwriting it with slice s + 2.
      __syncthreads();
      issue_load(s + 2, stage);
    }
  }

  // Reuse stage 0 of X_smem as a coalesced FP16 epilogue staging buffer (128 × 64 halves = 16 KB).
  __syncthreads();
#pragma unroll
  for (int n16 = 0; n16 < 4; ++n16)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c = n16 * 16 + j * 8 + t * 2;
      const float ws0 = __ldg(w_scale + oc0 + c);
      const float ws1 = __ldg(w_scale + oc0 + c + 1);
      const float b0 = __ldg(bias + oc0 + c);
      const float b1 = __ldg(bias + oc0 + c + 1);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int row = warp * 16 + r * 8 + g;
        const __half2 y = ptx::to_half2(fmaf(facc[n16][j][r][0], ws0, b0), fmaf(facc[n16][j][r][1], ws1, b1));
        const std::uint32_t addr =
            x_base + swiz_byte(row, c >> 3) + static_cast<std::uint32_t>((c & 6) * 2);
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(addr), "r"(as_u32(y)) : "memory");
      }
    }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = i * kInt8Threads + tid;
    const int row = idx >> 3, chunk = idx & 7;
    const int pix = p0 + row;
    if (pix < pixels) {
      const uint4 v = ptx::lds128(x_base + swiz_byte(row, chunk));
      *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(pix) * cout + oc0 + chunk * 8) = v;
    }
  }
}
#endif

}  // namespace

bool Pointwise::build(const onnx::GmflowConv& conv, int height, int width, cudaStream_t stream,
                      std::string& error) {
  const auto count = static_cast<std::size_t>(conv.cin) * static_cast<std::size_t>(conv.cout);
  if (conv.kernel != 1 || conv.cin % kTile != 0 || conv.cout % kTile != 0 || conv.weights.size() != count ||
      conv.bias.size() != static_cast<std::size_t>(conv.cout) || height < 1 || width < 1) {
    error = "1 × 1 convolution";
    return false;
  }
  cin_ = conv.cin, cout_ = conv.cout, height_ = height, width_ = width;
  int device = 0, major = 0;
  if (cudaGetDevice(&device) == cudaSuccess &&
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess) {
    int8_ = major >= 8;
  } else {
    static_cast<void>(cudaGetLastError());
    int8_ = false;
  }
  cudaError_t result = cudaSuccess;
  if (int8_) {
    std::vector<float> w_scale(static_cast<std::size_t>(conv.cout), 1.F);
    for (int o = 0; o < conv.cout; ++o) {
      float peak = 0.F;
      for (int c = 0; c < conv.cin; ++c)
        peak = std::max(peak, std::abs(conv.weights[static_cast<std::size_t>(o) * conv.cin + c]));
      w_scale[static_cast<std::size_t>(o)] = peak > 0.F ? (peak / 127.F) : 1.F;
    }
    const auto q8 = [&](int o, int c) -> std::uint32_t {
      const float v = conv.weights[static_cast<std::size_t>(o) * conv.cin + c] /
                      w_scale[static_cast<std::size_t>(o)];
      return static_cast<std::uint8_t>(std::clamp(static_cast<long>(std::lround(v)), -127L, 127L));
    };
    const auto pack4 = [&](int o, int k0) -> std::uint32_t {
      return q8(o, k0) | (q8(o, k0 + 1) << 8U) | (q8(o, k0 + 2) << 16U) | (q8(o, k0 + 3) << 24U);
    };
    const int k_slices = conv.cin / kTile, oc_tiles = conv.cout / kTile;
    std::vector<std::uint32_t> packed;
    packed.reserve(static_cast<std::size_t>(oc_tiles) * k_slices * kInt8Threads * 4);
    for (int oc = 0; oc < oc_tiles; ++oc)
      for (int s = 0; s < k_slices; ++s)
        for (int k32 = 0; k32 < 2; ++k32)
          for (int n16 = 0; n16 < 4; ++n16)
            for (int lane = 0; lane < 32; ++lane) {
              const int g = lane >> 2, t = lane & 3;
              const int o0 = oc * kTile + n16 * 16 + g, o1 = o0 + 8;
              const int k0 = s * kTile + k32 * 32 + t * 4;
              packed.push_back(pack4(o0, k0));
              packed.push_back(pack4(o0, k0 + 16));
              packed.push_back(pack4(o1, k0));
              packed.push_back(pack4(o1, k0 + 16));
            }
    result = weights_.upload(packed.data(), packed.size() * sizeof(std::uint32_t), stream);
    if (result == cudaSuccess)
      result = w_scale_.upload(w_scale.data(), w_scale.size() * sizeof(float), stream);
  } else {
    cn::Dense dense{.cout = conv.cout, .taps = 1, .cin = conv.cin, .w = {}, .bias = {}};
    dense.w.reserve(count);
    for (const float w : conv.weights) dense.w.push_back(__float2half_rn(w));
    const std::vector<std::uint32_t> packed = cn::packed_weights(dense, kTile);
    result = weights_.upload(packed.data(), packed.size() * sizeof(std::uint32_t), stream);
  }
  if (result == cudaSuccess)
    result = bias_.upload(conv.bias.data(), conv.bias.size() * sizeof(float), stream);
  if (result == cudaSuccess) return true;
  static_cast<void>(cudaGetLastError());
  error = std::string("weights: ") + cudaGetErrorString(result);
  return false;
}

cudaError_t Pointwise::run(cudaStream_t stream, const void* in, void* out) const {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  if (int8_) {
    const int pixels = height_ * width_;
    const dim3 grid(static_cast<unsigned>((pixels + kInt8Pix - 1) / kInt8Pix),
                    static_cast<unsigned>(cout_ / kTile));
    pointwise_int8_kernel<<<grid, kInt8Threads, kInt8Shared, stream>>>(
        static_cast<const __half*>(in), static_cast<__half*>(out), weights_.as<const uint4>(),
        w_scale_.as<const float>(), bias_.as<const float>(), cin_, cout_, pixels);
    return cudaGetLastError();
  }
#endif
  const gb::Params params{.in = static_cast<const __half*>(in),
                          .in_ld = cin_,
                          .ih = height_,
                          .iw = width_,
                          .out = static_cast<__half*>(out),
                          .out_ld = cout_,
                          .oh = height_,
                          .ow = width_,
                          .w = weights_.as<const uint4>(),
                          .bias = bias_.as<const float>(),
                          .cin = cin_};
  const dim3 grid(static_cast<unsigned>((width_ + gb::kTW - 1) / gb::kTW),
                  static_cast<unsigned>((height_ + kHigh - 1) / kHigh), static_cast<unsigned>(cout_ / kTile));
  gb::conv_kernel<kTile, kTile, 1, 1, kRows, gb::In::kPlain, gb::Acc::kF16>
      <<<grid, gb::kThreads, kShared, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::neuflow
