// Sections: Geometry; Parameters; Block; Weights.
//
// The kernel of the second convolutions (kernels/conv/down.h): 3 × 3 of stride 2 from Cin channels to
// 2 · Cin, and its activation.
//
// Every warp keeps in registers the weights of a few outputs for all the inputs, and makes these outputs
// whole: no sum goes from a warp to another. A team of warps makes all the outputs of a slice. A block goes
// down strips of sixteen pixels, and its teams take the rows in turn; each brings in the pixels of its next
// row, in a ring that they all read, during the products of the one it is at.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda::down {

using conv_native::Acc;
using conv_native::Frag;
using resident::as_half2;
using resident::as_word;
using residual::Count;
using residual::over;

// --- Geometry ---

inline constexpr int kAcross = 16;  // output pixels: the rows of an mma

// A: the sums of the tensor cores.
template <int Cin, Acc A>
struct Shape {
  static constexpr int kInputs = Cin / 16;  // of sixteen channels
  // Eight outputs each: those of a warp, and those of a slice.
  static constexpr int kMine = Cin == 16 ? 4 : Cin <= 48 ? 2 : 1;
  static constexpr int kSlices = Cin <= 32 ? 1 : Cin == 48 ? 2 : 4, kEights = Cin / 4 / kSlices;
  static constexpr int kTeam = kEights / kMine;
  // Sixteen warps have 128 registers per thread, twelve have 168: four sums in f32 do not fit in the first.
  static constexpr int kWarps = Cin % 3 == 0 || (kMine == 4 && A != Acc::kF16) ? 12 : 16;
  static constexpr int kTeams = kWarps / kTeam, kThreads = kWarps * 32;
  static_assert(kTeam * kTeams == kWarps);
  static constexpr int kWeights = kMine * kInputs * 9;  // fragments of a warp
  static constexpr int kChains = kMine == 1 ? 2 : 1;    // of an eight: what one waits for, the other hides

  // Shared memory. A row of pixels: its odd columns, −1 to 31, then the even ones, each by eighths of
  // channels.
  static constexpr int kPieces = Cin / 8, kPiece = (kAcross + 1) * 16;
  static constexpr int kParity = kPieces * kPiece, kRow = 2 * kParity;
  static constexpr int kOut = kAcross * 2 * 16;  // what a warp writes, by two eights
  // The rows of the ring, each of an output: an even row of pixels, then an odd one. With two for each team
  // and one more, a team can bring its next row while the others end theirs. An RTX 20 has less memory: there
  // some bring it after their products.
  static constexpr int ring(bool turing) {
    constexpr int kMost = (64 * 1024 - kWarps * kOut - 256) / (2 * kRow);
    return turing && kMost < 2 * kTeams + 1 ? kMost : 2 * kTeams + 1;
  }
  static_assert(ring(true) >= kTeams + 2);
  static constexpr int shared(bool turing) { return ring(turing) * (2 * kRow + 8) + kWarps * kOut; }
};

// --- Parameters ---

struct Params {
  const char* in = nullptr;  // the pixel (0, 0): halves by pixel
  char* out = nullptr;
  int in_row = 0, out_row = 0;  // bytes
  int height = 0, width = 0;    // of the output; the input has twice as many
  const uint4* w = nullptr;     // pack
  int units = 0;                // the rows of the strips, one strip after the other
  unsigned by_rows = 0;         // residual::inverse of the height
  float slope = 1.F;            // at most 1
  unsigned zero = 0;            // always: the compiler does not know it
};
inline void cut(Params& p, int height, int width) {
  p.height = height;
  p.width = width;
  p.units = height * ((width + kAcross - 1) / kAcross);
  p.by_rows = residual::inverse(height);
}

// --- Block ---

template <int Cin, Acc A>
struct Worker {
  using S = Shape<Cin, A>;
  static constexpr int kPixel = Cin * 2, kOutPixel = Cin * 4, kRing = S::ring(resident::kTuring);
  static constexpr bool kEarly = kRing >= 2 * S::kTeams;  // brings the next row before the products end
  static constexpr int kOuts = kRing * 2 * S::kRow, kCounts = kOuts + S::kWarps * S::kOut;
  const Params& p;
  const std::uint32_t base;
  const int warp, lane, team, member, slice;
  int first = 0, units = 0;  // those of the block

  __device__ __forceinline__ Worker(const Params& params, unsigned char* raw)
      : p(params),
        base(ptx::smem_u32(raw)),
        warp(static_cast<int>(threadIdx.x) >> 5),
        lane(static_cast<int>(threadIdx.x) & 31),
        team(warp / S::kTeam),
        member(warp % S::kTeam),
        slice(static_cast<int>(blockIdx.x) % S::kSlices) {
    const unsigned blocks = gridDim.x / S::kSlices, rank = blockIdx.x / S::kSlices;
    const auto all = static_cast<unsigned>(p.units);
    first = static_cast<int>(rank * all / blocks);
    units = static_cast<int>((rank + 1) * all / blocks) - first;
  }
  struct Unit {
    int strip, y;
  };
  __device__ __forceinline__ Unit unit(int u) const {
    const int strip = over(first + u, p.by_rows);
    return {strip, first + u - strip * p.height};
  }

  // --- The ring: the row u + 1 is the unit u's, the row 0 is above the first unit ---

  static constexpr int kTeamThreads = S::kTeam * 32;
  __device__ __forceinline__ static unsigned slot(int t) { return static_cast<unsigned>(t) % kRing; }
  __device__ __forceinline__ static int uses(int t) {
    return static_cast<int>(static_cast<unsigned>(t) / static_cast<unsigned>(kRing));
  }
  __device__ __forceinline__ std::uint32_t row(int t) const { return base + slot(t) * (2 * S::kRow); }
  // How many threads have put the row t, and how many are done with it: two units read a row.
  __device__ __forceinline__ Count loaded(int t) const { return Count(base + kCounts + slot(t) * 8); }
  __device__ __forceinline__ Count freed(int t) const { return Count(base + kCounts + slot(t) * 8 + 4); }
  __device__ __forceinline__ void wait(int t) const { loaded(t).wait((uses(t) + 1) * kTeamThreads); }
  // The unit of the row t is done with it and with the one above.
  __device__ __forceinline__ void free(int t) const {
    asm volatile("fence.acq_rel.cta;" ::: "memory");
    freed(t - 1).add();
    freed(t).add();
  }
  // As if the row 0, which the whole block puts, had been put by a team, and read by a unit before the first.
  __device__ __forceinline__ void clear() const {
    if (threadIdx.x >= static_cast<unsigned>(kRing)) return;
    const int put = threadIdx.x == 0 ? kTeamThreads - S::kThreads : 0;
    const int read = threadIdx.x == 0 ? kTeamThreads : 0;
    resident::sts64(base + kCounts + threadIdx.x * 8, static_cast<unsigned>(put),
                    static_cast<unsigned>(read));
  }

  // A row of the ring comes in the order of the memory, sixteen bytes to a lane at each round, then the
  // column on the left of the strip.
  static constexpr int kStrip = 2 * kAcross * S::kPieces, kRounds = 2 * kStrip / kTeamThreads;
  static_assert(kRounds * kTeamThreads == 2 * kStrip);
  using Pixels = uint4[kRounds + 1];
  // Where a row of pixels keeps the eighth of channels q of the column x of a strip, from −1.
  __device__ __forceinline__ static std::uint32_t place(int x, int q) {
    const int odd = x & 1;
    return static_cast<std::uint32_t>((1 - odd) * S::kParity + q * S::kPiece + ((x + odd) >> 1) * 16);
  }
  __device__ __forceinline__ uint4 piece(const char* from, int strip, int x, int q, bool ok) const {
    const int at = strip * (2 * kAcross) + x;
    uint4 v = make_uint4(0U, 0U, 0U, 0U);
    if (ok && at >= 0 && at < 2 * p.width)
      v = __ldg(reinterpret_cast<const uint4*>(from + at * kPixel + q * 16));
    return v;
  }
  // A thread in its team. The compiler has to work it out again for each unit, with all that comes from it:
  // it would otherwise keep more registers for it than there are left.
  __device__ __forceinline__ int rank(int u) const {
    return member * 32 + lane + static_cast<int>(static_cast<unsigned>(u) & p.zero);
  }
  __device__ __forceinline__ void ask(int u, Pixels& v) const {
    const Unit of = unit(u);
    const int id = rank(u);
    const char* const from = p.in + static_cast<long>(2 * of.y) * p.in_row;
#pragma unroll
    for (int n = 0; n < kRounds; ++n) {
      const int i = n * kTeamThreads + id, at = i % kStrip;
      v[n] = piece(from + i / kStrip * p.in_row, of.strip, at / S::kPieces, at % S::kPieces, true);
    }
    v[kRounds] = piece(from + id / S::kPieces * p.in_row, of.strip, -1, id % S::kPieces, id < 2 * S::kPieces);
  }
  __device__ __forceinline__ void put(int t, const Pixels& v) const {
    const int id = rank(t);
    const std::uint32_t to = row(t);
#pragma unroll
    for (int n = 0; n < kRounds; ++n) {
      const int i = n * kTeamThreads + id, at = i % kStrip;
      ptx::sts128(to + i / kStrip * S::kRow + place(at / S::kPieces, at % S::kPieces), v[n]);
    }
    if (id < 2 * S::kPieces)
      ptx::sts128(to + id / S::kPieces * S::kRow + place(-1, id % S::kPieces), v[kRounds]);
    loaded(t).done();
  }
  // The odd row above the first unit, by the whole block.
  static constexpr int kAbove = 2 * kAcross + 1,
                       kAsks = (kAbove * S::kPieces + S::kThreads - 1) / S::kThreads;
  __device__ __forceinline__ void ask_above(uint4 (&v)[kAsks]) const {
    const Unit of = unit(0);
    const char* const from = p.in + static_cast<long>(2 * of.y - 1) * p.in_row;
#pragma unroll
    for (int n = 0; n < kAsks; ++n) {
      const int i = n * S::kThreads + static_cast<int>(threadIdx.x), x = i / S::kPieces;
      v[n] = piece(from, of.strip, x - 1, i % S::kPieces, of.y > 0 && x < kAbove);
    }
  }
  __device__ __forceinline__ void put_above(const uint4 (&v)[kAsks]) const {
#pragma unroll
    for (int n = 0; n < kAsks; ++n) {
      const int i = n * S::kThreads + static_cast<int>(threadIdx.x), x = i / S::kPieces;
      if (x < kAbove) ptx::sts128(row(0) + S::kRow + place(x - 1, i % S::kPieces), v[n]);
    }
    loaded(0).done();
  }
  // The pixels of the team's next unit, asked during the unit before.
  __device__ __forceinline__ void bring(int u, Pixels& v) const {
    const int next = u + S::kTeams, t = next + 1;
    if (next >= units) return;
    freed(t).wait(uses(t) * (2 * kTeamThreads));
    put(t, v);
    if (next + S::kTeams < units) ask(next + S::kTeams, v);
  }

  // --- Products ---

  using Held = uint2[S::kMine][S::kInputs][9];
  using Bias = std::uint32_t[S::kMine];  // two halves
  using Sums = Frag<A>[S::kMine][S::kChains];
  static constexpr int kLoads = (S::kWeights + 1) / 2, kLines = kLoads + 1;
  __device__ __forceinline__ void weights(Held& b, Bias& bias) const {
    const uint4* const from = p.w + ((slice * S::kTeam + member) * kLines * 32 + lane);
    const auto take = [&](int at, std::uint32_t x, std::uint32_t y) {
      b[at % S::kMine][at / (9 * S::kMine)][at / S::kMine % 9] = {x, y};
    };
#pragma unroll
    for (int n = 0; n < kLoads; ++n) {
      const uint4 v = __ldg(from + n * 32);
      take(2 * n, v.x, v.y);
      if (2 * n + 1 < S::kWeights) take(2 * n + 1, v.z, v.w);
    }
    const uint4 v = __ldg(from + kLoads * 32);
    const std::uint32_t of[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int m = 0; m < S::kMine; ++m) bias[m] = of[m];
  }
  // A row of the taps, for all the inputs. A lane of an mma reads eight channels, lane / 16, of the pixel
  // lane % 16.
  __device__ __forceinline__ void products(Sums& sum, const Held& b, int dy, std::uint32_t row) const {
    const std::uint32_t mine = row + static_cast<std::uint32_t>((lane >> 4) * S::kPiece + (lane & 15) * 16);
#pragma unroll
    for (int i = 0; i < S::kInputs; ++i)
#pragma unroll
      for (int dx = 0; dx < 3; ++dx) {
        std::uint32_t a[4];
        ptx::ldmatrix4(
            a, mine + static_cast<std::uint32_t>((dx == 1 ? S::kParity : dx * 8) + 2 * i * S::kPiece));
        const int tap = 3 * dy + dx;
#pragma unroll
        for (int m = 0; m < S::kMine; ++m)
          sum[m][(3 * i + tap) % S::kChains].mma(a, b[m][i][tap].x, b[m][i][tap].y);
      }
  }
  // By pixel, then by eight outputs: a lane has two outputs of the pixels lane / 4 and lane / 4 + 8.
  __device__ __forceinline__ void write(int u, const Sums& sum, const Bias& bias) const {
    const std::uint32_t to = base + static_cast<std::uint32_t>(kOuts + warp * S::kOut);
    const Unit of = unit(u);
    constexpr int kPer = S::kMine == 1 ? 1 : 2;  // eights written together
#pragma unroll
    for (int m = 0; m < S::kMine; m += kPer) {
#pragma unroll
      for (int e = 0; e < kPer; ++e)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const auto at =
              to + static_cast<std::uint32_t>(((lane >> 2) + h * 8) * kPer * 16 + e * 16 + (lane & 3) * 4);
          const std::uint32_t v = finished(sum[m + e], bias[m + e], h);
          asm volatile("st.shared.u32 [%0], %1;" ::"r"(at), "r"(v) : "memory");
        }
      __syncwarp();
      const int pixel = lane / kPer, e = lane % kPer, x = of.strip * kAcross + pixel;
      if (pixel < kAcross) {
        const uint4 v = ptx::lds128(to + static_cast<std::uint32_t>(lane * 16));
        const int eight = (slice * S::kTeam + member) * S::kMine + m + e;
        if (x < p.width)
          *reinterpret_cast<uint4*>(p.out +
                                    (static_cast<long>(of.y) * p.out_row + x * kOutPixel + eight * 16)) = v;
      }
    }
  }
  __device__ __forceinline__ std::uint32_t finished(const Frag<A> (&sum)[S::kChains], std::uint32_t bias,
                                                    int h) const {
    if constexpr (A == Acc::kF16) {
      __half2 v = as_half2(sum[0].r[h]);
      if (S::kChains == 2) v = __hadd2(v, as_half2(sum[S::kChains - 1].r[h]));
      return as_word(resident::rectified(__hadd2(v, as_half2(bias)), __float2half2_rn(p.slope)));
    } else {
      float2 v = sum[0].pair(h);
      if (S::kChains == 2) {
        const float2 other = sum[S::kChains - 1].pair(h);
        v = {v.x + other.x, v.y + other.y};
      }
      const float2 more = ptx::unpack_half2(bias);
      v = {v.x + more.x, v.y + more.y};
      return as_word(__floats2half2_rn(fmaxf(v.x, p.slope * v.x), fmaxf(v.y, p.slope * v.y)));
    }
  }

  __device__ __forceinline__ void run() const {
    clear();
    __syncthreads();
    int u = team;
    Pixels v;
    uint4 above[kAsks];
    ask_above(above);
    if (u < units) ask(u, v);
    Held b;
    Bias bias;
    weights(b, bias);
    put_above(above);
    if (u >= units) return;
    put(u + 1, v);
    if (u + S::kTeams < units) ask(u + S::kTeams, v);
#pragma unroll 1
    for (; u < units; u += S::kTeams) {
      const int t = u + 1;
      Sums sum;
#pragma unroll
      for (int m = 0; m < S::kMine; ++m)
#pragma unroll
        for (int c = 0; c < S::kChains; ++c) sum[m][c].clear();
      if (unit(u).y != 0) {
        wait(t - 1);
        products(sum, b, 0, row(t - 1) + S::kRow);
      }
      if (kEarly) bring(u, v);
      wait(t);
      products(sum, b, 1, row(t));
      products(sum, b, 2, row(t) + S::kRow);
      free(t);
      if (!kEarly) bring(u, v);
      write(u, sum, bias);
    }
  }
};

template <int Cin, Acc A>
__global__ void __launch_bounds__(Shape<Cin, A>::kThreads, 1) down(const Params p) {
  extern __shared__ __align__(128) unsigned char raw[];
  Worker<Cin, A>(p, raw).run();
}

// --- Weights ---

// The weights as the warps read them, then the biases, warp by warp. tap(output, tap, input) and
// bias(output): the bits of a half.
template <int Cin, class Tap, class Bias>
std::vector<std::uint32_t> pack(const Tap& tap, const Bias& bias) {
  using S = Shape<Cin, Acc::kF16>;  // the sums do not matter here
  constexpr int kLoads = (S::kWeights + 1) / 2;
  std::vector<std::uint32_t> to;
  for (int warp = 0; warp < S::kSlices * S::kTeam; ++warp) {
    const int first = warp * S::kMine * 8;
    for (int n = 0; n < kLoads; ++n)
      for (int lane = 0; lane < 32; ++lane)
        for (int word = 0; word < 4; ++word) {
          const int f = 2 * n + word / 2, output = first + f % S::kMine * 8 + lane / 4;
          const int input = f / (9 * S::kMine) * 16 + 2 * (lane % 4) + word % 2 * 8;
          const auto at = [&](int c) { return tap(output, f / S::kMine % 9, c); };
          to.push_back(f < S::kWeights ? at(input) | at(input + 1) << 16U : 0U);
        }
    for (int lane = 0; lane < 32; ++lane)
      for (int m = 0; m < 4; ++m) {
        const int output = first + m * 8 + lane % 4 * 2;
        to.push_back(m < S::kMine ? bias(output) | bias(output + 1) << 16U : 0U);
      }
  }
  return to;
}

}  // namespace kirari::gpu::cuda::down
