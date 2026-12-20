// The fused confidence head of native TemporalFix (tfix_head.h). Layer by layer, its two middle activations
// (32 channels at half the network's size, six supports) were written then read back: 200 of the window's 390
// MB at half size (docs/temporalfix.md). Here, a block computes a tile of 16 × 8 output points: the input,
// halo of three points included, is copied once into shared memory; the first convolution draws 20 × 12
// points from it, the second 18 × 10 (in the input's buffer, read to the end before), the last the 16 × 8.
// Outside the image, the middle activations are zero, like the next convolution's border.
//
// The first two go through the Tensor Cores (mma m16n8k16, f16, mixed or f32 sums like
// kernels/conv/conv.cuh): an m16 fragment is sixteen consecutive output points, the tile's rows put end to
// end; ldmatrix takes one address per row, the tap shifting each one. The weights are packed in the order of
// the B fragments: one uint2 per lane, per tap, half-K and tile of eight outputs. The last (one channel) runs
// on the CUDA cores, one thread per point, f32 sums, like single_kernel.
//
// At the compact stride (TfixShape::flow_compact), the input arrives at stride 24: its channels 24 to 31 (the
// support's time, then the zero padding) do not depend on the point, and the head writes them itself into its
// tile. A quarter less of the input's 199 MB to write then read back at full size 1080p; the tile keeps the
// same halves.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/nets/tfix/tfix_head.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda {
namespace {

namespace cn = conv_native;

constexpr int kC = 32;           // channels of the input (25 padded) and of the middle
constexpr int kStride = kC + 8;  // point stride in shared memory: ldmatrix rows on distinct banks
constexpr int kTW = 16;
constexpr int kTH = 8;
// Eight warps: two blocks of 45 KB per SM on Ada, sixteen warps to cover the wait for ldmatrix and the
// weights (four only left eight, and the head took 36 % of playback's GPU time).
constexpr int kWarps = 8;
constexpr int kThreads = 32 * kWarps;
constexpr int kLastLanes = kThreads / (kTW * kTH);  // threads per point of the last convolution
static_assert(kLastLanes == 2, "two threads per output point for the last convolution");
constexpr int kInW = kTW + 6;
constexpr int kInH = kTH + 6;
constexpr int kM1W = kTW + 4;
constexpr int kM1H = kTH + 4;
constexpr int kM2W = kTW + 2;
constexpr int kM2H = kTH + 2;
constexpr int kNt = kC / 8;                              // n8 tiles of a layer
constexpr int kFragWords = 9 * 2 * kNt * 32;             // packed uint2 of a layer
constexpr int kCompactLd = kernels::kTfixHeadCompactLd;  // the input without the time or the padding
// The time of each support (kernels::kTfixTime), channel 24 of the input that conf_kernel used to write. In
// constant memory: a parameter array read at a variable index went through the stack.
__constant__ float kTimes[kernels::kTfixSupports] = {-1.0F,           -0.66650390625F, -0.333251953125F,
                                                     0.333251953125F, 0.66650390625F,  1.0F};

struct HeadParams {
  const __half* in = nullptr;
  __half* out = nullptr;
  const uint2* w1 = nullptr;  // [tap][half-K][n8 tile][lane]
  const uint2* w2 = nullptr;
  const float* bias1 = nullptr;
  const float* bias2 = nullptr;
  const float* slope1 = nullptr;
  const float* slope2 = nullptr;
  const float* w3 = nullptr;  // [tap][channel]
  float bias3 = 0.F;
  int h = 0, w = 0;
};

__device__ __forceinline__ __half2 activated(float2 v, float2 bias, float2 slope) {
  // Like kernels/conv/conv.cuh: the sum and the bias rounded to f16, then the activation.
  const float2 r = __half22float2(__floats2half2_rn(v.x + bias.x, v.y + bias.y));
  return __floats2half2_rn(r.x < 0.F ? r.x * slope.x : r.x, r.y < 0.F ? r.y * slope.y : r.y);
}

// A 3 × 3 convolution from 32 to 32 channels, activation included, from src (IW points wide) to dst (OW ×
// OH); (gx0, gy0): the image point of dst's first point. Each warp takes two m16 fragments at a time.
template <cn::Acc A, int IW, int OW, int OH>
__device__ __forceinline__ void conv(const __half* src, __half* dst, const uint2* w, const float* bias,
                                     const float* slope, int gx0, int gy0, int h, int width) {
  constexpr int kM = OW * OH;
  constexpr int kF = (kM + 15) / 16;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int g = lane >> 2;
  const int q = lane & 3;
  const std::uint32_t base = cn::smem_u32(src);
  for (int f0 = 2 * warp; f0 < kF; f0 += 2 * kWarps) {
    std::uint32_t row[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int pix = min((f0 + m) * 16 + (lane & 15), kM - 1);
      row[m] =
          base + static_cast<std::uint32_t>((((pix / OW) * IW + pix % OW) * kStride + (lane >> 4) * 8) * 2);
    }
    cn::Frag<A> acc[2][kNt];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int nt = 0; nt < kNt; ++nt) acc[m][nt].clear();
#pragma unroll 1
    for (int tap = 0; tap < 9; ++tap) {
      const auto shift = static_cast<std::uint32_t>(((tap / 3) * IW + tap % 3) * kStride * 2);
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        uint2 b[kNt];
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) b[nt] = __ldg(w + ((tap * 2 + kc) * kNt + nt) * 32 + lane);
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          std::uint32_t a[4];
          cn::ldmatrix4(a, row[m] + shift + static_cast<std::uint32_t>(kc * 32));
#pragma unroll
          for (int nt = 0; nt < kNt; ++nt) acc[m][nt].mma(a, b[nt].x, b[nt].y);
        }
      }
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) acc[m][nt].promote();
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int pix = (f0 + m) * 16 + g + 8 * hh;
        if (pix >= kM) continue;
        const int gx = gx0 + pix % OW;
        const int gy = gy0 + pix / OW;
        const bool inside = gx >= 0 && gx < width && gy >= 0 && gy < h;
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
          const int n = nt * 8 + 2 * q;
          const __half2 v =
              inside ? activated(acc[m][nt].pair(hh), __ldg(reinterpret_cast<const float2*>(bias + n)),
                                 __ldg(reinterpret_cast<const float2*>(slope + n)))
                     : __float2half2_rn(0.F);
          *reinterpret_cast<__half2*>(dst + pix * kStride + n) = v;
        }
      }
  }
}

// Compact: the input at stride 24, the time channel and the zeros set here, as conf_kernel used to write
// them.
template <cn::Acc A, bool Compact = false>
__global__ void __launch_bounds__(kThreads, 2) head_kernel(HeadParams p) {
  __shared__ __align__(16) __half big[kInW * kInH * kStride];  // the input, then the second activation
  __shared__ __align__(16) __half mid[kM1W * kM1H * kStride];
  __shared__ float last[9 * kC];
  const int tid = static_cast<int>(threadIdx.x);
  const int tx0 = static_cast<int>(blockIdx.x) * kTW;
  const int ty0 = static_cast<int>(blockIdx.y) * kTH;
  const long plane = static_cast<long>(p.h) * p.w;
  constexpr int kLd = Compact ? kCompactLd : kC;
  const __half* in = p.in + static_cast<long>(blockIdx.z) * plane * kLd;
  for (int i = tid; i < 9 * kC; i += kThreads) last[i] = p.w3[i];
  for (int i = tid; i < kInW * kInH * 4; i += kThreads) {
    const int point = i >> 2;
    const int part = i & 3;
    const int gx = tx0 - 3 + point % kInW;
    const int gy = ty0 - 3 + point / kInW;
    const bool ok = gx >= 0 && gx < p.w && gy >= 0 && gy < p.h;
    if constexpr (Compact) {
      if (part == kCompactLd / 8) {
        // Outside the image, the halo stays zero, time included.
        const __half2 tail = __halves2half2(ok ? __float2half_rn(kTimes[blockIdx.z]) : __float2half_rn(0.F),
                                            __float2half_rn(0.F));
        *reinterpret_cast<uint4*>(big + point * kStride + kCompactLd) =
            make_uint4(*reinterpret_cast<const std::uint32_t*>(&tail), 0U, 0U, 0U);
        continue;
      }
    }
    const __half* from = ok ? in + (static_cast<long>(gy) * p.w + gx) * kLd + part * 8 : in;
    cn::cp_async16(cn::smem_u32(big + point * kStride + part * 8), from, ok);
  }
  cn::cp_async_wait_all();
  __syncthreads();
  conv<A, kInW, kM1W, kM1H>(big, mid, p.w1, p.bias1, p.slope1, tx0 - 2, ty0 - 2, p.h, p.w);
  __syncthreads();
  conv<A, kM1W, kM2W, kM2H>(mid, big, p.w2, p.bias2, p.slope2, tx0 - 1, ty0 - 1, p.h, p.w);
  __syncthreads();

  // Two threads per point, sixteen channels each; the two sums meet by a lane exchange.
  const int point = tid / kLastLanes;
  const int side = tid % kLastLanes;
  const int ox = point % kTW;
  const int oy = point / kTW;
  const int gx = tx0 + ox;
  const int gy = ty0 + oy;
  float sum = 0.F;
#pragma unroll 1
  for (int tap = 0; tap < 9; ++tap) {
    const __half* at = big + ((oy + tap / 3) * kM2W + ox + tap % 3) * kStride + side * 16;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const uint4 v = *reinterpret_cast<const uint4*>(at + part * 8);
      const auto* pairs = reinterpret_cast<const __half2*>(&v);
      const float* t = last + tap * kC + side * 16 + part * 8;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(pairs[j]);
        sum += f.x * t[2 * j] + f.y * t[2 * j + 1];
      }
    }
  }
  sum += __shfl_xor_sync(0xFFFFFFFFU, sum, 1);
  if (side != 0 || gx >= p.w || gy >= p.h) return;
  const __half2 zero = __float2half2_rn(0.F);
  uint4 out;
  auto* pairs = reinterpret_cast<__half2*>(&out);
  pairs[0] = __halves2half2(__float2half_rn(sum + p.bias3), __float2half_rn(0.F));
  pairs[1] = zero;
  pairs[2] = zero;
  pairs[3] = zero;
  *reinterpret_cast<uint4*>(
      p.out + (static_cast<long>(blockIdx.z) * plane + static_cast<long>(gy) * p.w + gx) * 8) = out;
}

// Weight (output o, tap, channel c) of a convolution, zero in the channel padding.
float weight(const RifeNativeConv& conv, int o, int tap, int c) {
  if (o >= conv.cout || c >= conv.cin) return 0.F;
  return conv.weights[(static_cast<std::size_t>(o) * 9 + tap) * static_cast<std::size_t>(conv.cin) + c];
}

std::uint32_t half_pair(float lo, float hi) {
  const __half2 v = __halves2half2(__float2half_rn(lo), __float2half_rn(hi));
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));  // GCC 16 refuses the reinterpret_cast (strict aliasing)
  return bits;
}

// The B fragments of a layer of 32 outputs: b0 at channels 2q and 2q + 1 of the half-K, b1 eight further,
// output lane / 4 of the tile.
std::vector<uint2> packed(const RifeNativeConv& conv) {
  std::vector<uint2> out(kFragWords);
  for (int tap = 0; tap < 9; ++tap)
    for (int kc = 0; kc < 2; ++kc)
      for (int nt = 0; nt < kNt; ++nt)
        for (int lane = 0; lane < 32; ++lane) {
          const int n = nt * 8 + lane / 4;
          const int k = kc * 16 + (lane % 4) * 2;
          out[static_cast<std::size_t>(((tap * 2 + kc) * kNt + nt) * 32 + lane)] = {
              half_pair(weight(conv, n, tap, k), weight(conv, n, tap, k + 1)),
              half_pair(weight(conv, n, tap, k + 8), weight(conv, n, tap, k + 9))};
        }
  return out;
}

// A stride-1 3 × 3 convolution, without residual, from cin channels (at most 32) to cout, activated or not.
bool shaped(const RifeNativeConv& conv, int cin_min, int cout, bool activation) {
  return !conv.transposed && conv.stride == 1 && conv.scale.empty() && conv.cin >= cin_min &&
         conv.cin <= kC && conv.cout == cout && conv.slope.empty() != activation &&
         (!activation || conv.slope.size() == static_cast<std::size_t>(cout)) &&
         conv.weights.size() == static_cast<std::size_t>(cout) * 9 * static_cast<std::size_t>(conv.cin) &&
         conv.bias.size() == static_cast<std::size_t>(cout);
}

class Head final : public TfixHead {
 public:
  explicit Head(ConvSums sums) : sums_(sums) {}

  template <class T>
  static bool send(DeviceBuffer& to, const std::vector<T>& host, std::string& error) {
    const cudaError_t e = to.upload(host.data(), host.size() * sizeof(T));
    if (e != cudaSuccess) error = std::string("fused head: weight upload: ") + cudaGetErrorString(e);
    return e == cudaSuccess;
  }

  bool build(const RifeNativePiece& head, std::string& error) {
    const RifeNativeConv& last_conv = head[2];
    std::vector<float> taps(static_cast<std::size_t>(9) * kC);
    for (int tap = 0; tap < 9; ++tap)
      for (int c = 0; c < kC; ++c)
        taps[static_cast<std::size_t>(tap) * kC + c] = weight(last_conv, 0, tap, c);
    bias3_ = last_conv.bias[0];
    return send(w1_, packed(head[0]), error) && send(w2_, packed(head[1]), error) &&
           send(bias1_, head[0].bias, error) && send(bias2_, head[1].bias, error) &&
           send(slope1_, head[0].slope, error) && send(slope2_, head[1].slope, error) &&
           send(w3_, taps, error);
  }

  cudaError_t run(cudaStream_t stream, const void* in, void* out, int h, int w, int batch,
                  int in_ld) const override {
    if ((in_ld != kC && in_ld != kCompactLd) || (in_ld == kCompactLd && sums_ != ConvSums::kF16) ||
        batch > kernels::kTfixSupports)
      return cudaErrorInvalidValue;
    HeadParams p;
    p.in = static_cast<const __half*>(in);
    p.out = static_cast<__half*>(out);
    p.w1 = w1_.as<uint2>();
    p.w2 = w2_.as<uint2>();
    p.bias1 = bias1_.as<float>();
    p.bias2 = bias2_.as<float>();
    p.slope1 = slope1_.as<float>();
    p.slope2 = slope2_.as<float>();
    p.w3 = w3_.as<float>();
    p.bias3 = bias3_;
    p.h = h;
    p.w = w;
    const dim3 grid(static_cast<unsigned>((w + kTW - 1) / kTW), static_cast<unsigned>((h + kTH - 1) / kTH),
                    static_cast<unsigned>(batch));
    switch (sums_) {
      case ConvSums::kF16:
        if (in_ld == kCompactLd)
          head_kernel<cn::Acc::kF16, true><<<grid, kThreads, 0, stream>>>(p);
        else
          head_kernel<cn::Acc::kF16><<<grid, kThreads, 0, stream>>>(p);
        break;
      case ConvSums::kMixed:
        head_kernel<cn::Acc::kMixed><<<grid, kThreads, 0, stream>>>(p);
        break;
      case ConvSums::kF32:
        head_kernel<cn::Acc::kF32><<<grid, kThreads, 0, stream>>>(p);
        break;
    }
    return cudaGetLastError();
  }

 private:
  ConvSums sums_;
  DeviceBuffer w1_, w2_, bias1_, bias2_, slope1_, slope2_, w3_;
  float bias3_ = 0.F;
};

}  // namespace

std::unique_ptr<TfixHead> TfixHead::create(const RifeNativePiece& head, ConvSums sums, std::string& error) {
  if (head.size() != 3 || !shaped(head[0], 17, kC, true) || !shaped(head[1], kC, kC, true) ||
      !shaped(head[2], kC, 1, false)) {
    error = "head: neither 25 → 32, 32 → 32 activated, nor 32 → 1";
    return nullptr;
  }
  auto out = std::make_unique<Head>(sums);
  if (!out->build(head, error)) return nullptr;
  return out;
}

}  // namespace kirari::gpu::cuda
