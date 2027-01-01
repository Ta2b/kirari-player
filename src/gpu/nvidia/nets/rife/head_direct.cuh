// Sections: Geometry; Block; Weights.
//
// The kernel of the heads (nets/rife/head.h) of the coarse blocks, at 96, 128 and 192 inputs, whose outputs
// go to the tables: the products of a transposed 4 × 4 of stride 2 as they are. Winograd (nets/rife/head.cuh)
// would take fewer, but round more, where the network amplifies it.
//
// A pixel gives four outputs, one for each parity of their row and of their column, a phase: each reads a
// square of 2 × 2 pixels around it. A warp keeps in registers the weights of eight channels of the outputs
// at the four phases, for all the inputs or for half of them: two warps then add their sums.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/kernels/count.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/rife/head.cuh"

namespace kirari::gpu::cuda::rife::head::direct {

// --- Geometry ---

inline constexpr int kAcross = 16, kSpan = kAcross + 2;  // pixels of a strip: the rows of an mma; those read
inline constexpr int kWarps = 8, kThreads = kWarps * 32;
inline constexpr int kPhases = 4, kProducts = 16;  // of the four phases, for sixteen inputs
// What a warp gives, eight channels: the features of a texel out of four, then the flow of two texels, then
// the mask of four.
inline constexpr int kFeatures = 4, kFlows = 2, kKinds = kFeatures + kFlows + 1;

// Parts: of the inputs, one per warp.
template <int Cin, Acc A, int Parts>
struct Shape {
  static constexpr int kParts = Parts;
  static constexpr int kMine = Cin / 16 / kParts;  // sixteens of inputs of a warp
  static constexpr int kSlices = kParts;           // of the outputs: the features, then the rest
  // Shared memory: rows of pixels by eighths of channels, what the warps make, the counts, the biases.
  static constexpr int kPieces = Cin / 8, kPiece = kSpan * 16, kRow = kPieces * kPiece, kBuffers = 4;
  static constexpr int kSum = A == Acc::kF16 ? 4 : 8;  // two of them
  static constexpr int kOutputs = kBuffers * kRow, kOutput = kPhases * kAcross * 4 * kSum;
  static constexpr int kCounts = kOutputs + kWarps * kOutput, kStarts = kCounts + 64;
  static constexpr int kStart = 4 * 8, kShared = kStarts + kWarps * kStart;
  static constexpr int kRounds = (kSpan * kPieces + kThreads - 1) / kThreads;
};

inline void cut(Params& p, int height, int width) {
  p.height = height;
  p.width = width;
  p.rows = height;
  p.units = height * ((width + kAcross - 1) / kAcross);
  p.by_rows = residual::inverse(height);
  p.by_items = residual::inverse(height + 2);
}

// --- Block ---

template <int Cin, Acc A, int Parts>
struct Worker {
  using S = Shape<Cin, A, Parts>;
  const Params& p;
  const std::uint32_t base;
  const int thread;
  int kind, part;
  int start = 0, items = 0;

  __device__ __forceinline__ Worker(const Params& params, unsigned char* raw)
      : p(params), base(ptx::smem_u32(raw)), thread(static_cast<int>(threadIdx.x)) {
    const int warp = thread >> 5;
    const int block = static_cast<int>(blockIdx.x), blocks = static_cast<int>(gridDim.x);
    const int slice = S::kSlices == 1 || block < p.end[0] ? 0 : 1;
    kind = S::kParts == 1 ? warp : slice * kFeatures + warp / 2;
    part = S::kParts == 1 ? 0 : warp % 2;
    const auto rank = static_cast<unsigned>(slice == 0 ? block : block - p.end[0]);
    const auto of = static_cast<unsigned>(S::kSlices == 1 ? blocks
                                          : slice == 0    ? p.end[0]
                                                          : blocks - p.end[0]);
    const auto all = static_cast<unsigned>(p.units);
    const int first = static_cast<int>(rank * all / of), end = static_cast<int>((rank + 1) * all / of);
    if (end > first) {
      start = first + 2 * over(first, p.by_rows);
      items = end - 1 + 2 * over(end - 1, p.by_rows) + 3 - start;
    }
  }
  // An item brings the row of pixels below those whose outputs it makes. The first two of the block, and of
  // each strip, make none.
  struct Item {
    int strip, y;
  };
  __device__ __forceinline__ Item item(int t) const {
    const int n = start + t, strip = over(n, p.by_items);
    return {strip, n - strip * (p.height + 2) - 2};
  }

  // What does not change, at the item t: all that comes from it is then found again rather than kept, since
  // the weights leave no register for that.
  __device__ __forceinline__ int fresh(int v, int t) const {
    return v + static_cast<int>(static_cast<unsigned>(t) & p.zero);
  }

  // --- Pixels ---

  __device__ __forceinline__ static unsigned slot(int t) { return static_cast<unsigned>(t) % S::kBuffers; }
  __device__ __forceinline__ static int uses(int t) {
    return static_cast<int>(static_cast<unsigned>(t) / S::kBuffers);
  }
  __device__ __forceinline__ std::uint32_t row(int t) const {
    return base + slot(t) * static_cast<unsigned>(S::kRow);
  }
  __device__ __forceinline__ Count count(unsigned at) const { return Count(base + S::kCounts + at * 4); }
  __device__ __forceinline__ Count brought(int t) const { return count(slot(t)); }
  __device__ __forceinline__ Count finished(int t) const { return count(4 + slot(t)); }
  __device__ __forceinline__ Count given(int from) const { return count(static_cast<unsigned>(8 + from)); }

  using Pixels = uint4[S::kRounds];
  __device__ __forceinline__ void ask(int t, Pixels& v) const {
    const Item of = item(t);
    const char* const from =
        p.in + (static_cast<long>(of.y + 1) * p.row + (of.strip * kAcross - 1) * (2 * Cin) + thread * 16);
#pragma unroll
    for (int n = 0; n < S::kRounds; ++n)
      if (n * kThreads + thread < kSpan * S::kPieces)
        v[n] = __ldg(reinterpret_cast<const uint4*>(from + n * kThreads * 16));
  }
  __device__ __forceinline__ void put(int t, const Pixels& v) const {
#pragma unroll
    for (int n = 0; n < S::kRounds; ++n) {
      const int i = n * kThreads + fresh(thread, t), x = i / S::kPieces, q = i - x * S::kPieces;
      if (i < kSpan * S::kPieces)
        ptx::sts128(row(t) + static_cast<std::uint32_t>(q * S::kPiece + x * 16), v[n]);
    }
  }

  // --- Products ---

  using Held = uint2[S::kMine][kProducts];
  // What the sums of a lane start from, the biases of its two outputs: they are in shared memory, where the
  // lanes of the same outputs find them.
  __device__ __forceinline__ std::uint32_t start_of(int id) const {
    return base + static_cast<std::uint32_t>(S::kStarts + (id >> 5) * S::kStart + (id & 3) * 8);
  }
  __device__ __forceinline__ void weights(Held& b) const {
    constexpr int kLoads = S::kMine * kProducts / 2;
    const uint4* const from = p.w + ((kind * S::kParts + part) * (kLoads + 1) * 32 + (thread & 31));
#pragma unroll
    for (int n = 0; n < kLoads; ++n) {
      const uint4 v = __ldg(from + n * 32);
      const int i = 2 * n / kProducts, product = 2 * n % kProducts;
      b[i][product] = {v.x, v.y};
      b[i][product + 1] = {v.z, v.w};
    }
    if ((thread & 31) < 4) {
      const unsigned bias = __ldg(reinterpret_cast<const unsigned*>(from + kLoads * 32));
      const float2 wide = ptx::unpack_half2(bias);
      if (A == Acc::kF16)
        sts64(start_of(thread), bias, bias);
      else
        sts64(start_of(thread), __float_as_uint(wide.x), __float_as_uint(wide.y));
    }
    __syncwarp();
  }
  using Sums = Frag<A>[kPhases];
  __device__ __forceinline__ static void begin(Frag<A>& sum, uint2 start) {
    if constexpr (A == Acc::kF16) {
      sum.r[0] = start.x;
      sum.r[1] = start.y;
    } else {
      sum.r[0] = sum.r[2] = __uint_as_float(start.x);
      sum.r[1] = sum.r[3] = __uint_as_float(start.y);
    }
  }
  __device__ __forceinline__ void multiply(int t, const Held& b, Sums& sum) const {
    const int id = fresh(thread, t), lane = id & 31;
    const uint2 start = resident::lds64_words(start_of(id));
    const auto mine =
        static_cast<std::uint32_t>((part * S::kMine * 2 + (lane >> 4)) * S::kPiece + (lane & 15) * 16);
    const std::uint32_t at[3] = {row(t - 2) + mine, row(t - 1) + mine, row(t) + mine};
#pragma unroll
    for (int f = 0; f < kPhases; ++f) begin(sum[f], start);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    if constexpr (A == Acc::kF32) {
      int n_base = 0;
#pragma unroll
      for (int tap = 0; tap < 9; ++tap) {
        const int r = tap / 3, c = tap % 3;
        std::uint32_t part[kPhases][2] = {};
#pragma unroll
        for (int i = 0; i < S::kMine; ++i) {
          std::uint32_t a[4];
          ptx::ldmatrix4(a, at[r] + static_cast<std::uint32_t>(2 * i * S::kPiece + c * 16));
          int n = n_base;
#pragma unroll
          for (int f = 0; f < kPhases; ++f)
            if (reads(f, r, c)) {
              ptx::mma_f16(part[f], a, b[i][n].x, b[i][n].y);
              ++n;
            }
        }
#pragma unroll
        for (int f = 0; f < kPhases; ++f)
          if (reads(f, r, c)) {
            const float2 lo = ptx::unpack_half2(part[f][0]), hi = ptx::unpack_half2(part[f][1]);
            sum[f].r[0] += lo.x;
            sum[f].r[1] += lo.y;
            sum[f].r[2] += hi.x;
            sum[f].r[3] += hi.y;
            ++n_base;
          }
      }
    } else {
#pragma unroll
      for (int i = 0; i < S::kMine; ++i) {
        int n = 0;
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
          const int r = tap / 3, c = tap % 3;
          std::uint32_t a[4];
          ptx::ldmatrix4(a, at[r] + static_cast<std::uint32_t>(2 * i * S::kPiece + c * 16));
#pragma unroll
          for (int f = 0; f < kPhases; ++f)
            if (reads(f, r, c)) {
              sum[f].mma(a, b[i][n].x, b[i][n].y);
              ++n;
            }
        }
      }
    }
#else
#pragma unroll
    for (int i = 0; i < S::kMine; ++i) {
      int n = 0;
#pragma unroll
      for (int tap = 0; tap < 9; ++tap) {
        const int r = tap / 3, c = tap % 3;
        std::uint32_t a[4];
        ptx::ldmatrix4(a, at[r] + static_cast<std::uint32_t>(2 * i * S::kPiece + c * 16));
#pragma unroll
        for (int f = 0; f < kPhases; ++f)
          if (reads(f, r, c)) {
            sum[f].mma(a, b[i][n].x, b[i][n].y);
            ++n;
          }
      }
    }
#endif
  }
  // Whether a phase reads the neighbour (r, c) out of 3 × 3.
  __host__ __device__ static constexpr bool reads(int phase, int r, int c) {
    const int y = r - phase / 2, x = c - phase % 2;
    return (y == 0 || y == 1) && (x == 0 || x == 1);
  }

  // --- Outputs ---

  // Of a warp: by phase, then by pixel and by column of the phase, four words, of which a lane has one for
  // two pixels.
  using Sum = std::conditional_t<A == Acc::kF16, Eight, Wide>;
  __device__ __forceinline__ std::uint32_t outputs(int of) const {
    return base + static_cast<std::uint32_t>(S::kOutputs + of * S::kOutput);
  }
  __device__ __forceinline__ void give(int t, const Sums& sum, int py) const {
    const int id = fresh(thread, t), lane = id & 31;
    const std::uint32_t to =
        outputs(id >> 5) +
        static_cast<std::uint32_t>((py * (kAcross * 8) + (lane >> 2) * 8 + (lane & 3)) * S::kSum);
#pragma unroll
    for (int px = 0; px < 2; ++px)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const std::uint32_t at = to + static_cast<std::uint32_t>((px * 4 + h * 64) * S::kSum);
        const Frag<A>& v = sum[py * 2 + px];
        if constexpr (A == Acc::kF16)
          asm volatile("st.shared.u32 [%0], %1;" ::"r"(at), "r"(v.r[h]) : "memory");
        else
          sts64(at, __float_as_uint(v.r[2 * h]), __float_as_uint(v.r[2 * h + 1]));
      }
  }
  __device__ __forceinline__ static Sum taken(std::uint32_t at) {
    if constexpr (A == Acc::kF16) {
      return eight(ptx::lds128(at));
    } else {
      const uint4 a = ptx::lds128(at), b = ptx::lds128(at + 16);
      return {{__uint_as_float(a.x), __uint_as_float(a.y), __uint_as_float(a.z), __uint_as_float(a.w),
               __uint_as_float(b.x), __uint_as_float(b.y), __uint_as_float(b.z), __uint_as_float(b.w)}};
    }
  }
  // The two rows of texels of a parity of the rows of outputs. A lane has a pixel and a parity of the
  // columns.
  __device__ __forceinline__ void write(int t, const Item& of, int py) const {
    const int id = fresh(thread, t), lane = id & 31, warp = id >> 5, what = fresh(kind, t);
    const auto from = static_cast<std::uint32_t>((py * (kAcross * 8) + lane * 4) * S::kSum);
    Sum v = taken(outputs(warp) + from);
    if (S::kParts == 2) v = v + taken(outputs(warp ^ 1) + from);
    const int x = of.strip * kAcross + (lane >> 1);
    if (x >= p.width) return;
    // The first of the two texels, in the first of the two rows.
    const int across = 4 * p.width, at = (4 * of.y + 2 * py) * across + 4 * x + 2 * (lane & 1);
    if (what < kFeatures) {
      static_cast<uint4*>(p.features)[at + what / 2 * across + what % 2] = words(as<Eight>(v));
    } else if (what < kFeatures + kFlows) {
      auto* const to =
          reinterpret_cast<uint4*>(static_cast<uint2*>(p.flow) + (at + (what - kFeatures) * across));
      if (p.add) v = as<Sum>(as<Wide>(v) + as<Wide>(eight(*to)));
      *to = words(as<Eight>(v));
    } else {
      const Eight m = as<Eight>(v);
      auto* const to = reinterpret_cast<std::uint32_t*>(static_cast<__half*>(p.mask) + at);
      to[0] = as_word(m.a.a);
      to[across / 2] = as_word(m.b.a);
    }
  }

  __device__ __forceinline__ void run() const {
    if (items == 0) return;
    const bool busy = kind < kKinds;
    Held b;
    Pixels v;
    ask(0, v);
    if (busy) weights(b);
    int made = 0;
#pragma unroll 1
    for (int t = 0; t < items; ++t) {
      finished(t).wait(uses(t) * kThreads);
      put(t, v);
      brought(t).done();
      if (t + 1 < items) ask(t + 1, v);
      const Item of = item(t);
      if (t >= 2 && of.y >= 0 && busy) {
        brought(t).wait((uses(t) + 1) * kThreads);
        Sums sum;
        multiply(t, b, sum);
        give(t, sum, 0);
        give(t, sum, 1);
        if (S::kParts == 1) {
          __syncwarp();
          write(t, of, 0);
          write(t, of, 1);
        } else {
          const int warp = fresh(thread, t) >> 5;
          given(warp).done();
          ++made;
          given(warp ^ 1).wait(made * 32);
          write(t, of, part);
        }
      }
      if (t >= 2) finished(t - 2).done();
    }
  }
};

// A: the sums of the tensor cores. Throws: with what p.dead holds to throw away.
template <int Cin, Acc A, int Parts, bool Throws>
__global__ void __launch_bounds__(kThreads, 1) head(const Params p) {
  extern __shared__ __align__(128) unsigned char raw[];
  if constexpr (Throws) discard(p.dead);
  using W = Worker<Cin, A, Parts>;
  const W worker(p, raw);
  if (threadIdx.x < 4)
    ptx::sts128(worker.base + W::S::kCounts + threadIdx.x * 16, make_uint4(0U, 0U, 0U, 0U));
  __syncthreads();
  worker.run();
}

// --- Weights ---

// As pack() of head.cuh.
template <int Cin, int Parts, class Weight, class Bias>
std::vector<std::uint32_t> pack(const Weight& weight, const Bias& bias) {
  using S = Shape<Cin, Acc::kF16, Parts>;  // the sums do not matter here
  const auto half = [](float v) -> std::uint32_t { return __half_as_ushort(__float2half_rn(v)); };
  // The output of the column g of a kind, −1 when there is none: 4z + 2 (row & 1) + (column & 1).
  const auto output = [](int kind, int g) {
    if (kind < kFeatures) return 4 * (5 + g) + kind;
    if (kind < kFeatures + kFlows) return 4 * (g % 4) + 2 * (kind - kFeatures) + g / 4;
    return g % 4 < 2 ? 4 * 4 + 2 * (g / 4) + g % 4 : -1;
  };
  // The products in the order of the kernel.
  struct Tap {
    int y, x;  // of the 4 × 4: 3 − p for the first of the two pixels, 1 − p for the second
  };
  std::vector<Tap> taps;
  for (int i = 0; i < 9 * kPhases; ++i) {
    const int phase = i % kPhases, r = i / kPhases / 3, c = i / kPhases % 3;
    if (Worker<Cin, Acc::kF16, Parts>::reads(phase, r, c))
      taps.push_back({3 + phase / 2 - 2 * r, 3 + phase % 2 - 2 * c});
  }
  constexpr int kLoads = S::kMine * kProducts / 2;
  std::vector<std::uint32_t> to;
  for (int warp = 0; warp < kKinds * S::kParts; ++warp) {
    const int kind = warp / S::kParts, part = warp % S::kParts;
    for (int i = 0; i < kLoads * 32 * 4; ++i) {
      const int product = i / 128 * 2 + i % 4 / 2, lane = i / 4 % 32, o = output(kind, lane / 4);
      const int c = (part * S::kMine + product / kProducts) * 16 + 2 * (lane % 4) + i % 2 * 8;
      const Tap tap = taps[static_cast<std::size_t>(product % kProducts)];
      to.push_back(o < 0 ? 0U
                         : half(weight(o, tap.y, tap.x, c)) | half(weight(o, tap.y, tap.x, c + 1)) << 16U);
    }
    // The biases go with the first part.
    const auto start = [&](int g) {
      return part == 0 && output(kind, g) >= 0 ? half(bias(output(kind, g))) : 0U;
    };
    for (int i = 0; i < 32 * 4; ++i)
      to.push_back(i % 4 == 0 ? start(i / 4 % 4 * 2) | start(i / 4 % 4 * 2 + 1) << 16U : 0U);
  }
  return to;
}

}  // namespace kirari::gpu::cuda::rife::head::direct
