// The linear layers of the native SPAN around its blocks (docs/cuda-kernels.md): conv_1, a 3×3 of the image,
// and conv_cat, a 1×1 over conv_1, the first block, the last one and the first ReLU of the last. The
// companions of nets/span/resident.cuh, whose rings they read and write.
//
// conv_1 has no ReLU: its share of conv_cat is again a 3×3 of the image, which is ten times smaller than
// conv_1 and is read a second time instead of keeping conv_1 for the whole image.
//
// The weights stay in the registers of one block per SM: a warp holds those of all the outputs, or of a part
// of them (Shape::kParts). A tile of kSpan × kHigh pixels goes through shared memory, where two buffers take
// turns: one arrives while the other is multiplied.
//
// Sums in f32: these layers are a tenth of the network's products, and most of the noise of its image in f16
// came from them and from to_pixel. Or, for a card that sums in f32 at half the rate, the products of a ring
// or of the image in f16, then these sums in f32 (Acc::kRuns), the colours around their middle
// (nets/span/centred.h).

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/nets/span/centred.h"
#include "gpu/nvidia/nets/span/resident.cuh"

namespace kirari::gpu::cuda::span_native::linear {

// --- Geometry ---

inline constexpr int kSpan = 64, kAcross = kSpan + 2;  // pixels of a row of a tile, and with the 3×3's halo
inline constexpr int kMaxRings = 3;

// The inputs an output takes from the image: 3 × 3 pixels of 3 planes, a piece of 8 bytes each (2 × 2
// halves). In a step of sixteen halves, three lanes of a pixel take the same piece of its three columns; the
// fourth lane takes the two pieces the seven steps leave to the three columns, then nothing (a weight of
// zero).
inline constexpr int kImageSteps = 7;
struct Piece {
  int index, column;  // of the 3 rows × 3 planes; of the 3×3
};
__host__ __device__ constexpr Piece piece(int step, int j) {
  return j < 3 ? Piece{step, j} : Piece{kImageSteps + step / 3 % 2, step % 3};
}
__host__ __device__ constexpr bool used(int step, int j) {
  return j < 3 || step < 6;
}

template <int C, int Rings>
struct Shape {
  static constexpr int kInner = C / 16, kLine = C * 2,
                       kChunks = C / 8;  // k steps, bytes, 16 bytes of a pixel
  static constexpr int kSteps = Rings * kInner + kImageSteps;
  // The warps that share sixteen pixels: one while its registers can hold the weights, then two for eight n8
  // tiles, three for six (they go by pairs).
  static constexpr int kParts = kSteps * (C / 8) <= 64 ? 1 : C == 64 ? 2 : 3;
  static constexpr int kOut = C / 8 / kParts;  // n8 tiles of a warp
  static constexpr int kHigh = kParts == 1 ? 2 : 1, kGroups = kHigh * kSpan / 16;
  static constexpr int kWarps = kGroups * kParts, kThreads = kWarps * 32;
  static constexpr int kGroup = Rings * 16 * kLine;  // bytes of the rings for sixteen pixels
  static constexpr int kPlanes = (kHigh + 2) * 3;    // the rows of a tile of the image, by plane
  static constexpr int kImageAt = kGroups * kGroup, kBuffer = kImageAt + kPlanes * kAcross * 8;
  static constexpr int kShared = 2 * kBuffer;
  // The copies of a warp for a tile: two chunks of sixteen pixels of a ring, or 32 words of the image, then
  // the two last columns of its rows.
  static constexpr int kRingCopies = Rings * kChunks / 2 / kParts, kTurns = kWarps / 4;
  static constexpr int kCopies = kRingCopies + (kPlanes + kTurns - 1) / kTurns + 1;
  static_assert(kCopies <= kSteps);
};

struct Params {
  const char* image = nullptr;     // halves, 3 planes of 2·fh rows of 2·fw
  const char* in[kMaxRings] = {};  // NHWC, C halves per pixel
  resident::Ring in_ring[kMaxRings];
  char* out = nullptr;  // NHWC; may be one of in: a tile reads its own pixels before it writes them
  resident::Ring out_ring;
  const uint4* w = nullptr;  // pack
  const float* bias = nullptr;
  int fh = 0, fw = 0;
  int y0 = 0, y1 = 0;  // the rows of out to write
};

// --- Sums ---

// A thread of the block.
template <int C, int Rings, Acc A>
struct Worker {
  using S = Shape<C, Rings>;
  static constexpr int kChunks = S::kChunks,
                       kFours = S::kOut / 4;  // fours of n8 tiles: 16 bytes of a lane's outputs
  using Sums = Frag<A>[S::kOut];
  // A run (Acc::kRuns): a ring, or the image.
  static constexpr bool begins(int k) { return k % S::kInner == 0 && k <= Rings * S::kInner; }

  const Params& p;
  const int tid, warp = tid >> 5, lane = tid & 31;
  const int group = warp % S::kGroups, part = warp / S::kGroups;
  const int across = (group & 3) * 16, down = group >> 2;  // of the sixteen pixels of the warp in the tile
  const int q = lane >> 2,
            j = lane & 3;  // of the fragments: a pixel (and the one 8 further), a pair of columns

  // --- Inputs ---
  // Chunk c of pixel r of a group: the eight rows an ldmatrix reads fall on distinct banks.
  __device__ __forceinline__ std::uint32_t chunk_at(int source, int r, int c) const {
    const int i = r * kChunks + (kChunks == 8 ? c ^ (r & 7) : c);
    return static_cast<std::uint32_t>(group * S::kGroup +
                                      ((source * 16 * kChunks + (kChunks == 8 ? i : i ^ (i >> 3 & 1))) << 4));
  }
  __device__ __forceinline__ unsigned long pixel_at(resident::Ring ring, int x, int y) const {
    return static_cast<unsigned long>(ring.at(y)) * static_cast<unsigned>(p.fw * S::kLine) +
           static_cast<unsigned>(x * S::kLine);
  }
  // Copy i of the warp, for the tile at at.
  __device__ __forceinline__ void call(int i, std::uint32_t to, int2 at) const {
    if (i < S::kRingCopies) {
      const int rank = i * S::kParts * 2, source = rank / kChunks,
                c = rank % kChunks + 2 * part + (lane >> 4);
      const int x = at.x + across + (lane & 15), y = at.y + down;
      cp_async16(to + chunk_at(source, lane & 15, c),
                 p.in[source] + pixel_at(p.in_ring[source], x, y) + 16 * c, x < p.fw && y < p.y1);
      return;
    }
    // A plane of a row 2 · y + a of the image, a word per column: 0 to 31, 32 to 63, or the last two.
    const bool last = i + 1 == S::kCopies;
    const int m = last ? tid >> 2 : (i - S::kRingCopies) * S::kTurns + (warp >> 2);
    if (m >= S::kPlanes) return;
    const int a = last ? tid >> 1 & 1 : warp >> 1 & 1,
              column = last ? kSpan + (tid & 1) : lane + (warp & 1) * 32;
    const int r = m / 3, plane = m - 3 * r, y = 2 * (at.y - 1 + r) + a, x = at.x - 1 + column;
    const bool ok = y >= 0 && y < 2 * p.fh && x >= 0 && x < p.fw;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(
            to + static_cast<std::uint32_t>(S::kImageAt + ((r * kAcross + column) * 3 + plane) * 8 + 4 * a)),
        "l"(p.image + 4 * (static_cast<long>(plane * 2 * p.fh + y) * p.fw + x)), "r"(ok ? 4 : 0)
        : "memory");
  }
  __device__ __forceinline__ static std::uint32_t colours(std::uint32_t v) {
    if constexpr (A == Acc::kRuns)
      return winograd::as_word(__hadd2(winograd::as_half2(v), __float2half2_rn(-kMiddle)));
    else
      return v;
  }
  // The A fragments of step k.
  __device__ __forceinline__ void fetch(std::uint32_t (&to)[4], int k, std::uint32_t from) const {
    const int i = k - Rings * S::kInner;
    if (i < 0) {
      ldmatrix4(to, from + chunk_at(k / S::kInner, lane & 15, 2 * (k % S::kInner) + (lane >> 4)));
      return;
    }
    const auto offset = [](Piece v) { return (v.index / 3 * kAcross + v.column) * 24 + v.index % 3 * 8; };
    from += static_cast<std::uint32_t>(S::kImageAt + (down * kAcross + across + q) * 24 +
                                       (j == 3 ? offset(piece(i, 3)) : offset(piece(i, 0)) + 24 * j));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint2 v = resident::lds64_words(from + static_cast<std::uint32_t>(8 * h * 24));
      to[h] = colours(v.x);
      to[2 + h] = colours(v.y);
    }
  }
  __device__ __forceinline__ void weights(std::uint32_t (&b)[S::kSteps][S::kOut][2]) const {
#pragma unroll
    for (int k = 0; k < S::kSteps; ++k)
#pragma unroll
      for (int np = 0; np < S::kOut / 2; ++np) {
        const uint4 w = __ldg(p.w + (k * S::kInner + part * (S::kOut / 2) + np) * 32 + lane);
        b[k][2 * np][0] = w.x;
        b[k][2 * np][1] = w.y;
        b[k][2 * np + 1][0] = w.z;
        b[k][2 * np + 1][1] = w.w;
      }
  }

  // --- Outputs ---
  // Those a lane has next to each other (place): its columns of four n8 tiles, then of two.
  __device__ __forceinline__ void biases(Sums& acc) const {
#pragma unroll
    for (int nt = 0; nt < S::kOut; nt += 2) {
      const int m = nt / 4;
      const float* const from =
          p.bias + (m < kFours ? (part + m) * 32 + 8 * j + 2 * (nt % 4) : kFours * 32 + part * 16 + 4 * j);
      const float4 v = __ldg(reinterpret_cast<const float4*>(from));
      if constexpr (A == Acc::kRuns) acc[nt].clear(), acc[nt + 1].clear();
      acc[nt].r[0] = acc[nt].r[2] = v.x;
      acc[nt].r[1] = acc[nt].r[3] = v.y;
      acc[nt + 1].r[0] = acc[nt + 1].r[2] = v.z;
      acc[nt + 1].r[1] = acc[nt + 1].r[3] = v.w;
    }
  }
  __device__ __forceinline__ void store(const Sums& acc, int2 at) const {
    char* const to = p.out + pixel_at(p.out_ring, at.x + across + q, at.y + down);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const auto pair = [&](int nt) {
        const float2 v = acc[nt].pair(h);
        return pack_half2(v.x, v.y);
      };
      if (at.x + across + q + 8 * h >= p.fw || at.y + down >= p.y1) continue;
      char* const pixel = to + 8 * h * S::kLine;
#pragma unroll
      for (int m = 0; m < kFours; ++m)
        *reinterpret_cast<uint4*>(pixel + (part + m) * 64 + 16 * j) =
            make_uint4(pair(4 * m), pair(4 * m + 1), pair(4 * m + 2), pair(4 * m + 3));
      if constexpr (S::kOut % 4 != 0)
        *reinterpret_cast<uint2*>(pixel + kFours * 64 + part * 32 + 8 * j) =
            make_uint2(pair(4 * kFours), pair(4 * kFours + 1));
    }
  }
};

template <int C, int Rings, Acc A>
__global__ void __launch_bounds__(Shape<C, Rings>::kThreads, 1) convolution(Params p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  using S = Shape<C, Rings>;
  extern __shared__ __align__(128) unsigned char raw[];
  const std::uint32_t base = smem_u32(raw);
  const Worker<C, Rings, A> worker{p, static_cast<int>(threadIdx.x)};

  // One column of tiles after the other: most of the image a tile needs is in L1 already.
  const int rows = (p.y1 - p.y0 + S::kHigh - 1) / S::kHigh;
  const resident::Share own = resident::share((p.fw + kSpan - 1) / kSpan * rows);
  const int stages = static_cast<int>(own.count);
  if (stages == 0) return;
  const unsigned column = own.first / rows, row = own.first - column * rows;
  int2 next = make_int2(static_cast<int>(column) * kSpan, p.y0 + static_cast<int>(row) * S::kHigh);
  const auto after = [&](int2 at) {
    return at.y + S::kHigh < p.y1 ? make_int2(at.x, at.y + S::kHigh) : make_int2(at.x + kSpan, p.y0);
  };
#pragma unroll
  for (int i = 0; i < S::kCopies; ++i) worker.call(i, base, next);
  std::uint32_t b[S::kSteps][S::kOut][2];
  worker.weights(b);
#pragma unroll 1
  for (int s = 0; s < stages; ++s) {
    const int2 at = next;
    next = after(at);
    cp_async_wait_all();
    __syncthreads();
    const std::uint32_t mine = base + static_cast<std::uint32_t>((s & 1) * S::kBuffer);
    const std::uint32_t other = base + static_cast<std::uint32_t>(((s & 1) ^ 1) * S::kBuffer);
    typename Worker<C, Rings, A>::Sums acc;
    worker.biases(acc);
    std::uint32_t a[2][4];
    worker.fetch(a[0], 0, mine);
#pragma unroll
    for (int k = 0; k < S::kSteps; ++k) {
      // One copy at a time: more than the memory pipe takes at once would hold the products back.
      if (k < S::kCopies && s + 1 < stages) worker.call(k, other, next);
      if (k + 1 < S::kSteps) worker.fetch(a[(k + 1) & 1], k + 1, mine);
#pragma unroll
      for (int nt = 0; nt < S::kOut; ++nt) {
        if (k > 0 && worker.begins(k)) acc[nt].end_run();
        acc[nt].mma(a[k & 1], b[k][nt][0], b[k][nt][1]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < S::kOut; ++nt) acc[nt].end_run();
    worker.store(acc, at);
  }
#endif
}

// --- Weights ---

// The channel of the output i of the mma: what a lane has of four n8 tiles of its warp, or of two, follows.
template <int C, int Out>
constexpr int place(int i) {
  const int nt = i / 8, j = i % 8 / 2, part = nt / Out, own = nt % Out, fours = Out / 4;
  return own < 4 * fours ? (part + own / 4) * 32 + 8 * j + 2 * (own % 4) + i % 2
                         : fours * 32 + part * 16 + 4 * j + 2 * (own % 2) + i % 2;
}

// The weights of convolution<C, Rings, A> in the order of its lanes: rings [output][ring][input] (null
// without one), image [output][tap][3 planes of 2 × 2 halves].
template <int C, int Rings>
std::vector<std::uint32_t> pack(const float* rings, const float* image) {
  using S = Shape<C, Rings>;
  constexpr int kInputs = S::kSteps * 16;
  std::vector<std::uint16_t> turned(static_cast<std::size_t>(C) * kInputs);
  for (int i = 0; i < C; ++i) {
    std::uint16_t* const to = turned.data() + static_cast<std::size_t>(i) * kInputs;
    const int o = place<C, S::kOut>(i);
    for (int k = 0; k < Rings * C; ++k) to[k] = __half_as_ushort(__float2half_rn(rings[o * Rings * C + k]));
    for (int k = 0; k < kImageSteps * 16; ++k) {
      const int step = k / 16, a = k % 16 / 8, j = k % 8 / 2;
      const Piece from = piece(step, j);
      const int tap = from.index / 3 * 3 + from.column, plane = from.index % 3;
      const float w = used(step, j) ? image[(o * 9 + tap) * 12 + plane * 4 + 2 * a + k % 2] : 0.F;
      to[Rings * C + k] = __half_as_ushort(__float2half_rn(w));
    }
  }
  return span_native::pack(turned.data(), C, 1, kInputs);
}

}  // namespace kirari::gpu::cuda::span_native::linear
