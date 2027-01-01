// CUDA port of frame_stats.comp (io/stats_kernels.h): same points, same bins, same sums; only the
// floating-point sums add up in another order (fixed under KIRARI_AB_ORDERED_REDUCTIONS).
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/io/ordered_sum.cuh"
#include "gpu/nvidia/io/stats_kernels.h"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "kernels/spec/color.h"
#include "kernels/spec/frame_stats.h"
#include "kernels/spec/transfer.h"

namespace kirari::gpu::cuda {
namespace {

namespace fs = kernels::frame_stats;

constexpr int kThreads = 256;
constexpr unsigned kGw = fs::kGridW;
constexpr unsigned kGh = fs::kGridH;
constexpr unsigned kLumaBins = fs::kLumaBins;
constexpr unsigned kLinearBins = fs::kLinearBins;
constexpr unsigned kZoneSide = fs::kZones;
constexpr unsigned kZoneCount = kZoneSide * kZoneSide;
// Offsets in FrameCounts, in 4-byte words.
constexpr unsigned kAtLuma = 0;
constexpr unsigned kAtMaxrgb = kAtLuma + kLumaBins;
constexpr unsigned kAtI = kAtMaxrgb + kLinearBins;
constexpr unsigned kAtZoneSum = kAtI + kLinearBins;
constexpr unsigned kAtZoneCount = kAtZoneSum + kZoneCount;
constexpr unsigned kAtPoints = kAtZoneCount + kZoneCount;
constexpr unsigned kAtSums = kAtPoints + 4;
constexpr unsigned kAtFrame = kAtSums + 5;
constexpr unsigned kSums = 5 + kZoneCount;
static_assert((kAtFrame + 4) * 4 == sizeof(kernels::FrameCounts));

constexpr float kPqM1 = kernels::pq::kM1;
constexpr float kPqM2 = kernels::pq::kM2;
constexpr float kPqC1 = kernels::pq::kC1;
constexpr float kPqC2 = kernels::pq::kC2;
constexpr float kPqC3 = kernels::pq::kC3;
constexpr float kPqPeak = kernels::pq::kPeakNits;
constexpr float kHlgA = kernels::hlg::kA;
constexpr float kHlgB = kernels::hlg::kB;
constexpr float kHlgC = kernels::hlg::kC;
constexpr float kHlgGamma = kernels::hlg::kGammaAt1000;
constexpr float kBt1886Gamma = kernels::bt1886::kGamma;
constexpr float kKr709 = kernels::coefficients(kernels::Matrix::Bt709).kr;
constexpr float kKb709 = kernels::coefficients(kernels::Matrix::Bt709).kb;
constexpr float kKr2020 = kernels::coefficients(kernels::Matrix::Bt2020Ncl).kr;
constexpr float kKb2020 = kernels::coefficients(kernels::Matrix::Bt2020Ncl).kb;
#define KIRARI_M(r, c) static_cast<float>(kernels::kBt709ToBt2020.at(r, c))
constexpr float kM00 = KIRARI_M(0, 0), kM01 = KIRARI_M(0, 1), kM02 = KIRARI_M(0, 2);
constexpr float kM10 = KIRARI_M(1, 0), kM11 = KIRARI_M(1, 1), kM12 = KIRARI_M(1, 2);
constexpr float kM20 = KIRARI_M(2, 0), kM21 = KIRARI_M(2, 1), kM22 = KIRARI_M(2, 2);
#undef KIRARI_M

struct Rgb {
  float r, g, b;
};

__device__ float unit(float v) {
  return v > 0.0F ? fminf(v, 1.0F) : 0.0F;  // NaN included
}

__device__ float sample(const FrameStatsParams& p, unsigned i) {
  if (p.fp16) return __half2float(static_cast<const __half*>(p.rgb)[i]);
  return static_cast<const float*>(p.rgb)[i];
}

__device__ Rgb encoded(const FrameStatsParams& p, unsigned gx, unsigned gy) {
  const unsigned w = static_cast<unsigned>(p.width);
  const unsigned h = static_cast<unsigned>(p.height);
  const unsigned sx = min((2U * gx + 1U) * w / (2U * kGw), w - 1U);
  const unsigned sy = min((2U * gy + 1U) * h / (2U * kGh), h - 1U);
  const unsigned plane = w * h;
  const unsigned i = sy * w + sx;
  return {unit(sample(p, i)), unit(sample(p, plane + i)), unit(sample(p, 2U * plane + i))};
}

__device__ float luma_of(Rgb e) {
  return __fadd_rn(__fadd_rn(__fmul_rn(0.2126F, e.r), __fmul_rn(0.7152F, e.g)), __fmul_rn(0.0722F, e.b));
}

__device__ __forceinline__ float fast_pow(float x, float e) {
  return x > 0.0F ? ptx::exp2_fast(e * ptx::log2_fast(x)) : 0.0F;
}

__device__ float pq_eotf(float signal) {
  const float p = fast_pow(fminf(fmaxf(signal, 0.0F), 1.0F), 1.0F / kPqM2);
  return fast_pow(fmaxf(p - kPqC1, 0.0F) / (kPqC2 - kPqC3 * p), 1.0F / kPqM1) * kPqPeak;
}

__device__ float pq_inverse_eotf(float nits) {
  const float ym = fast_pow(fminf(fmaxf(nits, 0.0F), kPqPeak) / kPqPeak, kPqM1);
  return fast_pow((kPqC1 + kPqC2 * ym) / (1.0F + kPqC3 * ym), kPqM2);
}

__device__ float hlg_inverse_oetf(float v) {
  if (v <= 0.5F) return v * v * (1.0F / 3.0F);
  constexpr float kLog2E = 1.442695041F;
  return (ptx::exp2_fast(kLog2E * ((v - kHlgC) / kHlgA)) + kHlgB) * (1.0F / 12.0F);
}

// frame_nits: the signal in cd/m², in the source's primaries.
__device__ Rgb nits_of(Rgb e, int transfer) {
  if (transfer == 1) return {pq_eotf(e.r), pq_eotf(e.g), pq_eotf(e.b)};
  if (transfer == 2) {
    const Rgb s{hlg_inverse_oetf(e.r), hlg_inverse_oetf(e.g), hlg_inverse_oetf(e.b)};
    const float ys = kKr2020 * s.r + (1.0F - kKr2020 - kKb2020) * s.g + kKb2020 * s.b;
    const float gain = ys > 0.0F ? fs::kHlgPeakNits * fast_pow(ys, kHlgGamma - 1.0F) : 0.0F;
    return {gain * s.r, gain * s.g, gain * s.b};
  }
  return {fast_pow(e.r, kBt1886Gamma) * fs::kSdrWhiteNits, fast_pow(e.g, kBt1886Gamma) * fs::kSdrWhiteNits,
          fast_pow(e.b, kBt1886Gamma) * fs::kSdrWhiteNits};
}

__device__ float maxrgb_of(Rgb n) {
  return fmaxf(fmaxf(n.r, n.g), n.b);
}

__device__ float ictcp_i(Rgb n) {
  const float l = (1688.0F * n.r + 2146.0F * n.g + 262.0F * n.b) / 4096.0F;
  const float m = (683.0F * n.r + 2951.0F * n.g + 462.0F * n.b) / 4096.0F;
  return 0.5F * pq_inverse_eotf(l) + 0.5F * pq_inverse_eotf(m);
}

__device__ unsigned bin_of(float v, unsigned bins) {
  return min(static_cast<unsigned>(unit(v) * static_cast<float>(bins)), bins - 1U);
}

__device__ bool is_skin(Rgb e) {
  if (!(e.r > e.g && e.g > e.b && e.r >= fs::kSkinMinRed)) return false;
  const float span = e.r - e.b;
  const float hue = (e.g - e.b) / span;
  const float sat = span / e.r;
  return hue >= fs::kSkinHueLo && hue <= fs::kSkinHueHi && sat >= fs::kSkinSatLo && sat <= fs::kSkinSatHi;
}

// Point (gx, gy) of the frame [x0, x1) × [y0, y1): bright and clearly brighter than its eight neighbours
// (clamped to the frame). Returns (bright, isolated) flags for warp-ballot counting.
__device__ void bright_flags_at(const float* grid, unsigned gx, unsigned gy, unsigned x0, unsigned y0,
                                unsigned x1, unsigned y1, bool& bright, bool& isolated) {
  const float maxrgb = grid[gy * kGw + gx];
  if (!(maxrgb > fs::kBrightNits)) {
    bright = false;
    isolated = false;
    return;
  }
  bright = true;
  float around = 0.0F;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      if (dx == 0 && dy == 0) continue;
      const int nx = min(max(static_cast<int>(gx) + dx, static_cast<int>(x0)), static_cast<int>(x1) - 1);
      const int ny = min(max(static_cast<int>(gy) + dy, static_cast<int>(y0)), static_cast<int>(y1) - 1);
      around += grid[static_cast<unsigned>(ny) * kGw + static_cast<unsigned>(nx)];
    }
  }
  isolated = maxrgb >= fs::kIsolatedRatio * (around / 8.0F);
}

// The grid's work: one point per thread, over kBlocks blocks, instead of a single block that went through it
// alone (one SM out of the whole card). Two passes: the first traces the frame (maximum lumas per column and
// per row) and keeps the encoded RGB, luma, linear nits and maxRGB of each point; the second counts and sums
// inside the frame without recomputing powf/sampling.
constexpr unsigned kPoints = kGw * kGh;
constexpr unsigned kBlocks = (kPoints + kThreads - 1U) / kThreads;
constexpr unsigned kWarps = kThreads / 32U;
static_assert(kGw % 32U == 0U && kThreads % 32U == 0U);

// The working memory, after the counts (FrameCounts) in the same device buffer.
struct Scratch {
  unsigned column_max[kGw];
  unsigned row_max[kGh];
  float maxrgb_grid[kPoints];      // the maxRGB in cd/m² of each point
  float4 enc_luma[kPoints];        // {e.r, e.g, e.b, luma}
  float4 nits_rgb[kPoints];        // {n.r, n.g, n.b, 0}
  float partials[kBlocks][kSums];  // the sums of each block (FrameStatsParams::ordered)
};
constexpr std::size_t kScratchAt = (sizeof(kernels::FrameCounts) + 255U) / 256U * 256U;

__device__ Scratch& scratch_of(const FrameStatsParams& p) {
  return *reinterpret_cast<Scratch*>(static_cast<std::byte*>(p.counts) + kScratchAt);
}

// First pass: luma of each column and row (a positive float compares like its bits), and the encoded/nits
// values of each point, which the second pass reads back directly.
__global__ void __launch_bounds__(kThreads) frame_stats_trace(FrameStatsParams p) {
  const unsigned q = blockIdx.x * kThreads + threadIdx.x;
  if (q >= kPoints) return;
  Scratch& scratch = scratch_of(p);
  const unsigned gx = q % kGw;
  const unsigned gy = q / kGw;
  const Rgb e = encoded(p, gx, gy);
  const float luma = luma_of(e);
  const unsigned bits = __float_as_uint(luma);
  atomicMax(&scratch.column_max[gx], bits);
  // kGw is a multiple of 32: all lanes in a warp share the same row gy.
  unsigned row_bits = bits;
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) row_bits = max(row_bits, __shfl_xor_sync(0xffffffffU, row_bits, m));
  if ((threadIdx.x & 31U) == 0U) atomicMax(&scratch.row_max[gy], row_bits);
  const Rgb n = nits_of(e, p.transfer);
  scratch.enc_luma[q] = make_float4(e.r, e.g, e.b, luma);
  scratch.nits_rgb[q] = make_float4(n.r, n.g, n.b, 0.0F);
  scratch.maxrgb_grid[q] = maxrgb_of(n);
}

// The frame without the black bars, from the maximum lumas: each block recomputes it (two hundred reads), the
// first writes it.
__device__ void frame_bounds(const Scratch& scratch, unsigned* frame) {
  unsigned x0 = 0U, x1 = kGw, y0 = 0U, y1 = kGh;
  while (x0 < kGw && __uint_as_float(scratch.column_max[x0]) < fs::kBarLuma) ++x0;
  while (x1 > x0 && __uint_as_float(scratch.column_max[x1 - 1U]) < fs::kBarLuma) --x1;
  while (y0 < kGh && __uint_as_float(scratch.row_max[y0]) < fs::kBarLuma) ++y0;
  while (y1 > y0 && __uint_as_float(scratch.row_max[y1 - 1U]) < fs::kBarLuma) --y1;
  if (x1 - x0 < kGw / 4U || y1 - y0 < kGh / 4U) {
    x0 = 0U, x1 = kGw, y0 = 0U, y1 = kGh;
  }
  frame[0] = x0, frame[1] = x1, frame[2] = y0, frame[3] = y1;
}

// Second pass: the point of rank q of the frame for each thread; the block's histograms and counts in shared
// memory, then added to the frame's counts (reset to zero before the first pass). A block's counts, in shared
// memory.
struct BlockCounts {
  unsigned frame[4];
  unsigned hist_luma[kLumaBins];
  unsigned hist_maxrgb[kLinearBins];
  unsigned hist_i[kLinearBins];
  unsigned zone_count[kZoneCount];
  unsigned tallies[4];
};

// Second pass: the point of rank q of the frame for each thread; histograms in shared memory, tallies via
// warp ballots, and floating sums via warp shuffles + one single barrier before writing to FrameCounts.
__global__ void __launch_bounds__(kThreads) frame_stats_count(FrameStatsParams p) {
  __shared__ BlockCounts c;
  __shared__ float warp_partials[kSums][kWarps];
  const Scratch& scratch = scratch_of(p);
  const unsigned tid = threadIdx.x;
  const unsigned warp = tid >> 5U;
  const unsigned lane = tid & 31U;
  for (unsigned i = tid; i < kLumaBins; i += kThreads) c.hist_luma[i] = 0U;
  for (unsigned i = tid; i < kLinearBins; i += kThreads) {
    c.hist_maxrgb[i] = 0U;
    c.hist_i[i] = 0U;
  }
  if (tid < kZoneCount) c.zone_count[tid] = 0U;
  if (tid < 4U) c.tallies[tid] = 0U;
  if (tid == 0U) frame_bounds(scratch, c.frame);
  __syncthreads();

  const unsigned x0 = c.frame[0], x1 = c.frame[1], y0 = c.frame[2], y1 = c.frame[3];
  const unsigned fw = x1 - x0, fh = y1 - y0;
  const unsigned q = blockIdx.x * kThreads + tid;
  const bool active = q < fw * fh;

  float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F, s4 = 0.0F, luma = 0.0F;
  unsigned zone = kZoneCount;
  bool bright = false, isolated = false, skin = false;

  if (active) {
    const unsigned gx = x0 + q % fw;
    const unsigned gy = y0 + q / fw;
    const unsigned idx = gy * kGw + gx;
    const float4 el = scratch.enc_luma[idx];
    const float4 nr = scratch.nits_rgb[idx];
    const Rgb e{el.x, el.y, el.z};
    luma = el.w;
    const Rgb n{nr.x, nr.y, nr.z};
    const float maxrgb = scratch.maxrgb_grid[idx];
    const bool sdr = p.transfer == 0;
    const float kr = sdr ? kKr709 : kKr2020;
    const float kb = sdr ? kKb709 : kKb2020;
    const Rgb n2020 = sdr ? Rgb{kM00 * n.r + kM01 * n.g + kM02 * n.b, kM10 * n.r + kM11 * n.g + kM12 * n.b,
                                kM20 * n.r + kM21 * n.g + kM22 * n.b}
                          : n;
    atomicAdd(&c.hist_luma[bin_of(luma, kLumaBins)], 1U);
    const float code = p.transfer == 1 ? fmaxf(fmaxf(e.r, e.g), e.b) : pq_inverse_eotf(maxrgb);
    atomicAdd(&c.hist_maxrgb[bin_of(code, kLinearBins)], 1U);
    atomicAdd(&c.hist_i[bin_of(ictcp_i(n2020), kLinearBins)], 1U);
    zone = ((gy - y0) * kZoneSide / fh) * kZoneSide + (gx - x0) * kZoneSide / fw;
    skin = is_skin(e);
    s0 = luma;
    s1 = fmaxf(0.0F, e.b - fmaxf(e.r, e.g));
    s2 = fmaxf(fmaxf(e.r, e.g), e.b) - fminf(fminf(e.r, e.g), e.b);
    s3 = kr * n.r + (1.0F - kr - kb) * n.g + kb * n.b;
    s4 = maxrgb;
    bright_flags_at(scratch.maxrgb_grid, gx, gy, x0, y0, x1, y1, bright, isolated);
  }

  const unsigned b0 = __ballot_sync(0xffffffffU, active);
  const unsigned b1 = __ballot_sync(0xffffffffU, bright);
  const unsigned b2 = __ballot_sync(0xffffffffU, isolated);
  const unsigned b3 = __ballot_sync(0xffffffffU, skin);
  if (lane == 0U) {
    if (b0 != 0U) atomicAdd(&c.tallies[0], static_cast<unsigned>(__popc(b0)));
    if (b1 != 0U) atomicAdd(&c.tallies[1], static_cast<unsigned>(__popc(b1)));
    if (b2 != 0U) atomicAdd(&c.tallies[2], static_cast<unsigned>(__popc(b2)));
    if (b3 != 0U) atomicAdd(&c.tallies[3], static_cast<unsigned>(__popc(b3)));
  }

  // Warp-level reductions for all 21 sums, then one single barrier.
  const float w0 = ptx::warp_sum_down(s0);
  const float w1 = ptx::warp_sum_down(s1);
  const float w2 = ptx::warp_sum_down(s2);
  const float w3 = ptx::warp_sum_down(s3);
  const float w4 = ptx::warp_sum_down(s4);
  if (lane == 0U) {
    warp_partials[0][warp] = w0;
    warp_partials[1][warp] = w1;
    warp_partials[2][warp] = w2;
    warp_partials[3][warp] = w3;
    warp_partials[4][warp] = w4;
  }
#pragma unroll
  for (unsigned z = 0U; z < kZoneCount; ++z) {
    const bool in_zone = zone == z;
    const float wz = ptx::warp_sum_down(in_zone ? luma : 0.0F);
    const unsigned zmask = __ballot_sync(0xffffffffU, in_zone);
    if (lane == 0U) {
      warp_partials[5U + z][warp] = wz;
      if (zmask != 0U) atomicAdd(&c.zone_count[z], static_cast<unsigned>(__popc(zmask)));
    }
  }
  __syncthreads();

  auto* out = static_cast<unsigned*>(p.counts);
  auto* out_sums = reinterpret_cast<float*>(out);
  if (tid < kSums) {
    float total = 0.0F;
#pragma unroll
    for (unsigned w = 0U; w < kWarps; ++w) total += warp_partials[tid][w];
    if (p.ordered)
      scratch_of(p).partials[blockIdx.x][tid] = total;
    else if (total != 0.0F)
      atomicAdd(&out_sums[tid < 5U ? kAtSums + tid : kAtZoneSum + (tid - 5U)], total);
  }
  const auto add = [](unsigned* to, unsigned v) {
    if (v != 0U) atomicAdd(to, v);
  };
  for (unsigned i = tid; i < kLumaBins; i += kThreads) add(&out[kAtLuma + i], c.hist_luma[i]);
  for (unsigned i = tid; i < kLinearBins; i += kThreads) {
    add(&out[kAtMaxrgb + i], c.hist_maxrgb[i]);
    add(&out[kAtI + i], c.hist_i[i]);
  }
  if (tid < kZoneCount) add(&out[kAtZoneCount + tid], c.zone_count[tid]);
  if (tid < 4U) add(&out[kAtPoints + tid], c.tallies[tid]);
  if (blockIdx.x == 0U && tid < 4U) out[kAtFrame + tid] = c.frame[tid];
}

// Under FrameStatsParams::ordered: one block per sum, the shares of the frame_stats_count blocks in their
// order.
constexpr unsigned kSumThreads = 64;

__global__ void __launch_bounds__(kSumThreads) frame_stats_sums(FrameStatsParams p) {
  const unsigned s = blockIdx.x;
  const double sum = ordered_sum<kSumThreads>(&scratch_of(p).partials[0][s], kBlocks, kSums);
  if (threadIdx.x == 0U)
    reinterpret_cast<float*>(p.counts)[s < 5U ? kAtSums + s : kAtZoneSum + (s - 5U)] =
        static_cast<float>(sum);
}

}  // namespace

std::size_t frame_stats_device_bytes() {
  return kScratchAt + sizeof(Scratch);
}

cudaError_t launch_frame_stats(const FrameStatsParams& params, cudaStream_t stream) {
  // Counts, sums and maximum lumas start again from zero (the maxRGB grid is rewritten entirely).
  const std::size_t zeroed = kScratchAt + offsetof(Scratch, maxrgb_grid);
  if (cudaError_t e = cudaMemsetAsync(params.counts, 0, zeroed, stream); e != cudaSuccess) return e;
  frame_stats_trace<<<kBlocks, kThreads, 0, stream>>>(params);
  frame_stats_count<<<kBlocks, kThreads, 0, stream>>>(params);
  if (params.ordered) frame_stats_sums<<<kSums, kSumThreads, 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
