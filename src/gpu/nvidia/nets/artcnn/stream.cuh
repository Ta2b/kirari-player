// Sections: Shared memory; Stages; Transforms; Wide layers; Rings; First layer; Last layer; Image; Kernel.
//
// The whole of ArtCNN in one launch, in f16 (docs/engines.md, "ArtCNN"). One block per SM goes down strips of
// the image, two rows at a stage, and keeps the weights in its registers: no activation goes through the
// memory of the card, which only sees the frame come in and the enlarged one go out.
//
// The network is folded first (nets/artcnn/fold.h): its linear layers go two by two into 5×5 ones. What is
// left is a 5×5 of the luma, three 3×3 of C channels, and a last 5×5 that gives the four phases of the
// enlarged luma. An activation follows the first four.
//
// Two warps make a layer, each of them half of its outputs, and two others bring the image in and out. A wide
// layer has every point of its Winograd transforms in the registers of the same lanes: the sums of a pixel
// never leave them, and go to the next layer at the points of the rows, through shared memory. A layer is one
// row and one column behind the one before it, so that it only needs what is already there: the last two rows
// of the stage above, and the last pair of columns of the unit on its left.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/nets/artcnn/stream.h"

namespace kirari::gpu::cuda::artcnn {

using resident::as_half2;
using resident::as_word;
using resident::fma;
using resident::Four;
using resident::sts64;
using resident::within;
using residual::Count;

// --- Shared memory ---

__device__ __forceinline__ std::uint32_t lds32(std::uint32_t at) {
  std::uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(at));
  return v;
}
__device__ __forceinline__ std::uint32_t lds16(std::uint32_t at) {
  std::uint32_t v;
  asm volatile("{ .reg .u16 h; ld.shared.u16 h, [%1]; cvt.u32.u16 %0, h; }" : "=r"(v) : "r"(at));
  return v;
}
__device__ __forceinline__ void sts32(std::uint32_t at, std::uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(at), "r"(v) : "memory");
}
__device__ __forceinline__ void sts16(std::uint32_t at, std::uint32_t v) {
  asm volatile("{ .reg .u16 h; cvt.u16.u32 h, %1; st.shared.u16 [%0], h; }" ::"r"(at), "r"(v) : "memory");
}

// What two warps have of an mma: a word per row and tile.
struct Frag {
  std::uint32_t r[2];
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    ptx::mma_f16(r, a, b0, b1);
  }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[2], std::uint32_t b) { ptx::mma_f16(r, a, b); }
};
__device__ __forceinline__ Four four(const Frag& a, const Frag& b, int h) {
  return {as_half2(a.r[h]), as_half2(b.r[h])};
}
__device__ __forceinline__ Four zeros() {
  return {as_half2(0U), as_half2(0U)};
}
__device__ __forceinline__ std::uint32_t minus(std::uint32_t a, std::uint32_t b) {
  return as_word(__hsub2(as_half2(a), as_half2(b)));
}
__device__ __forceinline__ std::uint32_t plus(std::uint32_t a, std::uint32_t b) {
  return as_word(__hadd2(as_half2(a), as_half2(b)));
}
// k · a + b
__device__ __forceinline__ std::uint32_t fma(float k, std::uint32_t a, std::uint32_t b) {
  return as_word(__hfma2(__float2half2_rn(k), as_half2(a), as_half2(b)));
}

// The same number, for the compiler to work out again what comes from it: it would keep it all in registers.
__device__ __forceinline__ int again(int v) {
  asm volatile("mov.u32 %0, %0;" : "+r"(v));
  return v;
}

// Where a row of a unit keeps the eight channels p of the side e of the pair j of columns: the eight rows
// that an ldmatrix reads are on distinct banks.
__host__ __device__ constexpr int place(int j, int e, int p) {
  return j * 128 + (((4 * e + p) ^ (j & 7)) << 4);
}

// The pixels of a warp in a unit, by side of the pair of columns and by half of the mma.
using Row = Four[2][2];

// The instruction caches of an RTX 20 hold little more than one turn of each layer's loop: there, the units
// of a strip run the same code, and so do the wide layers. Later generations hold more, and are faster
// without.
inline constexpr bool kShort = resident::kTuring;
inline constexpr int kUnits = kShort ? 1 : 2;  // of a strip, in the code of a loop

// --- Stages ---

// A stage adds two rows to every activation of its strip.
struct Stage {
  int x, y;    // of the strip: the first column of the first activation; the first row of the image it gives
  bool gives;  // whether the block writes them
  bool dry;    // whether it only brings the image in: the first ones of a piece of strip
};

// The first of the stages with rows that a block gives, the strips one after the other: every block has as
// much to do, the stages before the first rows of a strip included.
template <class S>
__host__ __device__ constexpr unsigned share(unsigned block, unsigned blocks, const Params& p) {
  const auto strips = static_cast<unsigned>(p.strips), down = static_cast<unsigned>(p.down);
  const unsigned stages = down + S::kTop, side = S::kAside * stages, inside = S::kInside * stages;
  const unsigned all = strips == 1 ? side : 2 * side + (strips - 2) * inside;
  unsigned cost = static_cast<unsigned>(static_cast<unsigned long long>(block) * all / blocks), strip = 0;
  if (block == blocks) return strips * down;
  if (cost >= side) {
    cost -= side;
    strip = 1 + (cost / inside < strips - 2 ? cost / inside : strips - 2);
    cost -= (strip - 1) * inside;
  }
  const unsigned at = cost / (strip == 0 || strip + 1 == strips ? S::kAside : S::kInside);
  return strip * down + (at > S::kTop ? at - S::kTop : 0U);
}

template <class S>
struct Block {
  const Params& p;
  std::uint32_t base;  // shared memory
  int lane;

  // Every thread, before a barrier: the stages of the block. Its share of the rows of the strips, which may
  // end one and begin others; each piece starts with the stages that its first rows need above them.
  __device__ __forceinline__ void cut() {
    const auto down = static_cast<unsigned>(p.down);
    const unsigned first = share<S>(blockIdx.x, gridDim.x, p),
                   count = share<S>(blockIdx.x + 1, gridDim.x, p) - first;
    const unsigned strip = first / down, skipped = first - strip * down;
    const unsigned head = umin(down - skipped, count), rest = count - head;
    const unsigned warm = skipped == 0 ? S::kTop : S::kWarm;
    const unsigned stages = count == 0 ? 0U : head + warm + rest + (rest + down - 1) / down * S::kTop;
    if (threadIdx.x == 0) sts32(base + S::kStagesAt, stages);
    for (unsigned i = threadIdx.x; i < stages; i += kThreads) {
      unsigned column = strip, from = skipped, above = warm, at = i;
      if (i >= head + warm) {
        const unsigned j = i - head - warm, others = j / (down + S::kTop);
        column += 1 + others;
        at = j - others * (down + S::kTop);
        from = 0;
        above = S::kTop;
      }
      // Dry: neither the rows of the first activation nor any other one serves.
      const int row = static_cast<int>(from + at) - static_cast<int>(above);
      const int needed = from == 0 ? 0 : kRows * static_cast<int>(from) - S::kReach;
      const bool dry = kRows * (row + 1) + S::kReach <= needed;
      sts32(base + S::kTableAt + 4 * i, column << 14 | static_cast<unsigned>(row + kBias) << 2 |
                                            (dry ? 2U : 0U) | (at >= above ? 1U : 0U));
    }
  }
  // Read again at each stage, for the wide layers have no register to spare.
  __device__ __forceinline__ int stages() const { return static_cast<int>(lds32(base + S::kStagesAt)); }
  __device__ __forceinline__ Stage stage(int n) const {
    const std::uint32_t v = lds32(base + S::kTableAt + 4 * n);
    return {static_cast<int>(v >> 14) * S::kUseful - 1, (static_cast<int>(v >> 2 & 0xfff) - kBias) * kRows,
            (v & 1) != 0, (v & 2) != 0};
  }

  // Which of the buffers of the activations a unit goes through.
  __device__ __forceinline__ static int buffer(int activation, int side) {
    return S::kDouble > kWide || activation < S::kDouble ? 2 * activation + side : S::kDouble + activation;
  }
  // The units that went through it before this one, of the stage n.
  __device__ __forceinline__ static int before(int activation, int side, int n) {
    return S::kDouble > kWide || activation < S::kDouble ? n : 2 * n + side;
  }

  // The warps wait for each other through counts of threads, two for each buffer: what filled it, what no
  // longer reads it. A count of a single buffer cannot reach what the next use waits for without the late
  // ones of this one.
  __device__ __forceinline__ Count filled(int activation, int side) const {
    return count(buffer(activation, side));
  }
  __device__ __forceinline__ Count freed(int activation, int side) const {
    return count(8 + buffer(activation, side));
  }
  __device__ __forceinline__ Count summed(int part) const { return count(16 + part); }
  __device__ __forceinline__ Count read(int part) const { return count(20 + part); }
  // One for each warp of the image: they may be several stages apart, and a sum of the two would not tell.
  __device__ __forceinline__ Count light(int side) const { return count(24 + side); }
  __device__ __forceinline__ Count written(int side) const { return count(26 + side); }
  __device__ __forceinline__ Count count(int i) const { return Count(base + S::kCountAt + 4 * i); }
  // The warp has read what it needs from a part of the sums, and from the rings for its stage.
  __device__ __forceinline__ void used(int part, int side) const {
    asm volatile("fence.acq_rel.cta;" ::: "memory");
    read(part).add();
    written(side).add();
  }

 private:
  static constexpr int kBias = 8;
};

// Of a stage that computes nothing: the rows that it leaves to the next one must be numbers.
__device__ __forceinline__ void clear(Row (&v)[kRows]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) (&v[0][0][0])[i] = zeros();
}
// Zeros where these two rows and these columns of a warp are outside the image.
template <class S>
__device__ __forceinline__ void bound(Row (&v)[kRows], const Params& p, int row, int column, int pair) {
  if (row >= 0 && row + kRows <= p.height && column >= 0 && column + 2 * kPairs <= p.width) return;
#pragma unroll
  for (int r = 0; r < kRows; ++r)
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        if (!within(row + r, p.height) || !within(column + 2 * (pair + 8 * h) + e, p.width))
          v[r][e][h] = zeros();
}

// --- Transforms ---

// The rows of a cell of two pixels, two pixels above them and at its four points: F(2, 3) at 0, 1, −1 and
// infinity.
__device__ __forceinline__ void to_points(const Four (&e)[4], Four (&d)[4]) {
  d[0] = e[0] - e[2];
  d[1] = e[1] + e[2];
  d[2] = e[2] - e[1];
  d[3] = e[3] - e[1];
}

// --- Wide layers ---

// What the lanes of a warp give to the next layer: two rows of a unit, with the two rows above them.
template <class S>
struct Giver {
  const Block<S>& b;
  int half;

  // The eight bytes of a lane in a line, for the first column of its pair: 4 channels, or 4 of the 16 with
  // the pairs of its half. Those of the other column are 64 bytes from there, up or down.
  __device__ __forceinline__ std::uint32_t own() const {
    const int lane = again(b.lane), k = lane & 3;
    return static_cast<std::uint32_t>(place(lane >> 2, 0, 2 * half + (k >> 1)) + 8 * (k & 1));
  }
  // Whether the lane has the last pairs of a unit, which the unit on the right needs as well.
  __device__ __forceinline__ bool last(int pairs) const {
    return (b.lane >> 2) >= 8 - pairs && (S::kGroups == 1 || half == 1);
  }

  // At the points of the rows.
  __device__ __forceinline__ void points(int activation, int side, int parity, const Row (&rows)[kRows],
                                         Row (&held)[2]) const {
    const std::uint32_t slot = b.base + Block<S>::buffer(activation, side) * S::kSlot;
    const std::uint32_t edge = b.base + S::kEdgeAt + (2 * activation + parity) * S::kEdge;
    const std::uint32_t mine = own();
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const std::uint32_t to = mine ^ static_cast<std::uint32_t>(e << 6);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        Four from[kPoints], at[kPoints];
        from[0] = held[0][e][h];
        from[1] = held[1][e][h];
#pragma unroll
        for (int r = 0; r < kRows; ++r) from[2 + r] = rows[r][e][h];
        to_points(from, at);
#pragma unroll
        for (int k = 0; k < kPoints; ++k) sts64(slot + to + k * S::kPlane + h * 8 * S::kLine, at[k]);
        if (side == 0 && h == 1 && last(1))
#pragma unroll
          for (int k = 0; k < kPoints; ++k) sts64(edge + to + (k - 7) * S::kLine, at[k]);
        held[0][e][h] = from[kRows];
        held[1][e][h] = from[kRows + 1];
      }
    }
  }
  // As they are, for the last layer, which looks two pairs to the left.
  __device__ __forceinline__ void plain(int side, int parity, const Row (&rows)[kRows]) const {
    const std::uint32_t slot = b.base + S::kThinAt + (Block<S>::buffer(kWide, side) - S::kSlots) * S::kThin;
    const std::uint32_t edge = b.base + S::kThinEdgeAt + parity * S::kThinEdge;
    const std::uint32_t mine = own();
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const std::uint32_t to = mine ^ static_cast<std::uint32_t>(e << 6);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) sts64(slot + to + r * S::kPlane + h * 8 * S::kLine, rows[r][e][h]);
        if (side == 0 && h == 1 && last(2))
#pragma unroll
          for (int r = 0; r < kRows; ++r) sts64(edge + to + (2 * r - 6) * S::kLine, rows[r][e][h]);
      }
    }
  }
};

// Where the lanes of an ldmatrix find the pair of columns `back` pairs before theirs, in the rows of a unit:
// in the same unit, in what the unit on its left has left of its own (kHeld pairs), or nowhere: zeros. The
// other side of a pair and the other eight-channel pieces of a chunk are on the banks next to it.
struct Pairs {
  std::uint32_t first;
  int step;  // from a row to the next, in bytes
  // held: zero, which the load has to wait for.
  __device__ __forceinline__ std::uint32_t at(int row, int e, int chunk, std::uint32_t held = 0U) const {
    return (first ^ static_cast<std::uint32_t>(e << 6 | chunk << 5) ^ held) + row * step;
  }
};
template <class S, int kHeld>
__device__ __forceinline__ Pairs pairs(std::uint32_t slot, std::uint32_t edge, std::uint32_t zero, int lane,
                                       int half, int side, int back) {
  // Of the 32 pairs of a unit of 16 channels, the second half starts where the first one ends.
  const int j = (lane & 15) - back, p = lane >> 4, own = S::kGroups == 2 ? 2 * half : 0;
  if (j >= 0) return {slot + place(j, 0, own + p), S::kPlane};
  if (S::kGroups == 2 && half == 1) return {slot + place(j + 16, 0, p), S::kPlane};
  if (side == 0) return {zero, 0};
  return {edge + place(j + 16, 0, (S::kGroups == 2 ? 2 : 0) + p) - (16 - kHeld) * S::kLine, kHeld * S::kLine};
}

// The words of a lane among those of its warp: words of 32 lanes one after the other, by sixteen bytes.
__device__ __forceinline__ void load_words(std::uint32_t* to, int words, const uint4* from, int lane) {
#pragma unroll
  for (int i = 0; i < (words + 3) / 4; ++i) {
    const uint4 v = __ldg(from + i * 32 + lane);
    to[4 * i] = v.x;
    if (4 * i + 1 < words) to[4 * i + 1] = v.y;
    if (4 * i + 2 < words) to[4 * i + 2] = v.z;
    if (4 * i + 3 < words) to[4 * i + 3] = v.w;
  }
}

// a + b − c, made again at each turn of a loop: the compiler would make it once and keep it in a register.
__device__ __forceinline__ std::uint32_t remake(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
  std::uint32_t v;
  asm volatile("{ .reg .b32 t; add.f16x2 t, %1, %2; sub.f16x2 %0, t, %3; }"
               : "=r"(v)
               : "r"(a), "r"(b), "r"(c));
  return v;
}
// (a + b) / 2 − c
__device__ __forceinline__ std::uint32_t remake_half(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
  std::uint32_t v;
  asm volatile(
      "{ .reg .b32 t; .reg .b32 h; add.f16x2 t, %1, %2; mov.b32 h, 0x38003800; neg.f16x2 %0, %3; "
      "fma.rn.f16x2 %0, t, h, %0; }"
      : "=&r"(v)
      : "r"(a), "r"(b), "r"(c));
  return v;
}

// The weights stay in the registers, except those of one of the points of the rows when there is no room for
// them. An RTX 20 reads them again at each unit, from the first cache: a block leaves it 28 KB, and what the
// warps ask of it stays under that. The later cards make them from the three others, whose sum they are:
// there, additions in halves do not take the pipe of the products.
template <class S>
struct Wide {
  static constexpr bool kRemade = !kShort && S::kChunks == 2;
  static constexpr int kMissing = kShort ? 3 : kRemade ? 2 : kPoints;
  static constexpr int kKept = kMissing == kPoints ? kPoints : kPoints - 1;
  std::uint32_t w[kKept][kPoints][S::kChunks][2][2];
  uint2 bias;
  const uint4* from;

  __device__ __forceinline__ static constexpr int kept(int y) { return y - (y > kMissing ? 1 : 0); }
  __device__ __forceinline__ const uint4* row_of(int y) const { return from + y * kPoints * S::kChunks * 32; }
  __device__ __forceinline__ Wide(const uint4* weights, int lane)
      : bias(__ldg(reinterpret_cast<const uint2*>(weights + (S::kWideWords - 2) / 4 * 32 + lane))),
        from(weights) {
#pragma unroll
    for (int y = 0; y < kPoints; ++y)
      if (y != kMissing) load_words(&w[kept(y)][0][0][0][0], 4 * kPoints * S::kChunks, row_of(y), lane);
  }

  // F(2, 3) both ways, with half of its additions left to the products: a sum of products goes on from what
  // the additions before it gave. The points 1 and −1 of the rows first: for them, half of the points 0 and
  // infinity of the columns, whose sum and difference go into the sums of the points 1 and −1. Then the sum
  // and the difference of both rows of points, which go into those of the points 0 and infinity.
  //
  // The compiler would load everything as soon as it can, and run out of registers. What is loaded for some
  // products waits for all the sums of those that come two before them, through `zero`.
  struct Turn {
    std::uint32_t zero, last = 0U, earlier = 0U;
    __device__ __forceinline__ void done(const Frag (&s)[2][2]) {
      earlier = last;
      last = (s[0][0].r[0] | s[0][1].r[0] | s[1][0].r[0] | s[1][1].r[0]) & zero;
    }
  };
  // a, b = a + b, a − b
  __device__ __forceinline__ static void cross(Frag& a, Frag& b) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const std::uint32_t v = a.r[h];
      a.r[h] = plus(v, b.r[h]);
      b.r[h] = minus(v, b.r[h]);
    }
  }
  // The products of the point y of the rows by the points 0 and infinity of the columns, or by 1 and −1.
  template <bool kEnds>
  __device__ __forceinline__ void products(Frag (&s)[2][2], int y, int c, const std::uint32_t (&e)[4][4],
                                           Turn& turn, int lane) const {
    std::uint32_t d[2][4], own[4][2][2];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      d[0][k] = kEnds ? minus(e[0][k], e[2][k]) : plus(e[1][k], e[2][k]);
      d[1][k] = kEnds ? minus(e[3][k], e[1][k]) : minus(e[2][k], e[1][k]);
    }
#pragma unroll
    for (int x = 0; x < 4; ++x)
      if (kEnds == (x == 0 || x == 3)) {
        std::uint32_t* const to = &own[x][0][0];
        if (y == kMissing && !kRemade) {
          load_words(to, 4, row_of(y) + (x * S::kChunks + c) * 32 + turn.earlier, lane);
          continue;
        }
        const auto kept_word = [&](int point, int k) { return (&w[kept(point)][x][c][0][0])[k]; };
#pragma unroll
        for (int k = 0; k < 4; ++k)
          to[k] = y != kMissing ? kept_word(y, k)
                  : kEnds       ? remake_half(kept_word(0, k), kept_word(3, k), kept_word(1, k))
                                : remake(kept_word(0, k), kept_word(3, k), kept_word(1, k));
      }
#pragma unroll
    for (int x = 0; x < 2; ++x)
#pragma unroll
      for (int o = 0; o < 2; ++o) {
        const auto& v = own[kEnds ? 3 * x : 1 + x][o];
        s[x][o].mma(d[x], v[0], v[1]);
      }
    turn.done(s);
  }
  template <bool kEndsFirst>
  __device__ __forceinline__ void row(Frag (&s)[2][2], int y, const Pairs& before, const Pairs& now,
                                      Turn& turn, int lane) const {
    std::uint32_t e[S::kChunks][4][4];
#pragma unroll
    for (int c = 0; c < S::kChunks; ++c) {
#pragma unroll
      for (int x = 0; x < 4; ++x)
        if (kEndsFirst || x == 1 || x == 2)
          ptx::ldmatrix4(e[c][x], (x < 2 ? before : now).at(y, x & 1, c, turn.earlier));
      products<kEndsFirst>(s, y, c, e[c], turn, lane);
    }
#pragma unroll
    for (int o = 0; o < 2; ++o) cross(s[0][o], s[1][o]);
#pragma unroll
    for (int c = 0; c < S::kChunks; ++c) {
      if (!kEndsFirst)
#pragma unroll
        for (int x = 0; x < 4; x += 3)
          ptx::ldmatrix4(e[c][x], (x < 2 ? before : now).at(y, x & 1, c, turn.earlier));
      products<!kEndsFirst>(s, y, c, e[c], turn, lane);
    }
  }
  __device__ __forceinline__ void multiply(Row (&to)[kRows], const Pairs& before, const Pairs& now,
                                           std::uint32_t zero, int lane) const {
    Turn turn{zero};
    Frag v[kRows][2][2];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
      for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int o = 0; o < 2; ++o)
          v[r][x][o].r[0] = v[r][x][o].r[1] = r == 0 ? (o == 0 ? bias.x : bias.y) : 0U;
      row<true>(v[r], 1 + r, before, now, turn, lane);
    }
#pragma unroll
    for (int x = 0; x < 2; ++x)
#pragma unroll
      for (int o = 0; o < 2; ++o) cross(v[0][x][o], v[1][x][o]);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      row<false>(v[r], 3 * r, before, now, turn, lane);
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int h = 0; h < 2; ++h) to[r][e][h] = four(v[r][e][0], v[r][e][1], h);
    }
  }
};

// The last two rows of a unit, in shared memory from a stage to the next.
template <class S>
struct Keeper {
  std::uint32_t at;  // of the lane, for the left unit
  __device__ __forceinline__ Keeper(const Block<S>& b, int layer, int half)
      : at(b.base + S::kKeptAt + (4 * layer + half) * S::kKept + 16 * b.lane) {}
  __device__ __forceinline__ void load(Row (&rows)[2], int side) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = ptx::lds128(at + 2 * side * S::kKept + i * 512);
      Four* const to = &rows[i >> 1][i & 1][0];
      to[0] = {as_half2(v.x), as_half2(v.y)};
      to[1] = {as_half2(v.z), as_half2(v.w)};
    }
  }
  __device__ __forceinline__ void store(const Row (&rows)[2], int side) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const Four* const from = &rows[i >> 1][i & 1][0];
      ptx::sts128(at + 2 * side * S::kKept + i * 512,
                  make_uint4(as_word(from[0].a), as_word(from[0].b), as_word(from[1].a), as_word(from[1].b)));
    }
  }
};

// The negative ones are masked: a maximum in halves would take the pipe of the products.
__device__ __forceinline__ __half2 positive(__half2 v) {
  unsigned negative;
  asm("prmt.b32 %0, %1, %1, 0xbb99;" : "=r"(negative) : "r"(as_word(v)));  // the sign bits, spread
  return as_half2(as_word(v) & ~negative);
}
template <class S>
__device__ __forceinline__ void rectify(Row (&v)[kRows]) {
#pragma unroll
  for (int r = 0; r < kRows; ++r)
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
      for (int h = 0; h < 2; ++h) v[r][e][h] = {positive(v[r][e][h].a), positive(v[r][e][h].b)};
}

// --- Rings ---

// The image as it comes in: the luma less a half, zero outside being minus a half; red and blue less the
// luma, that of the nearest pixel outside. A stage brings the two rows that its first layer lacks.
template <class S>
struct Rings {
  const Block<S>& b;

  // The row `up` rows after the first one of the stage n; before it, down to a ring less.
  __device__ __forceinline__ static int row(int n, int up) {
    const int at = n % S::kTurns * kRows + up;
    return at < 0 ? at + S::kRing : at;
  }
  __device__ __forceinline__ std::uint32_t light(int row, int column) const {
    return b.base + S::kLightAt + row * S::kLight + 2 * column;
  }
  __device__ __forceinline__ std::uint32_t colour(int row, int column) const {
    return b.base + S::kColourAt + row * S::kColour + 4 * column;
  }

  static constexpr int kRounds = (S::kColumns + 63) / 64;
  struct Asked {
    unsigned short v[kRounds][kRows][3];
  };
  __device__ __forceinline__ int column(int round, int half) const { return 64 * round + 32 * half + b.lane; }
  __device__ __forceinline__ static bool has(int round, int half, int column) {
    return 64 * round + 32 * half + 31 < S::kColumns || column < S::kColumns;
  }
  __device__ __forceinline__ void ask(Asked& a, const Stage& s, int half) const {
#pragma unroll
    for (int i = 0; i < kRounds; ++i) {
      const int c = column(i, half);
      if (64 * i + 32 * half >= S::kColumns || !has(i, half, c)) continue;
      const int x = min(max(s.x - 2 + c, 0), b.p.width - 1);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int y = min(max(s.y + 7 + r, 0), b.p.height - 1);
        const char* const from = b.p.in + (static_cast<long>(y) * b.p.width + x) * 2;
#pragma unroll
        for (int k = 0; k < 3; ++k)
          a.v[i][r][k] = __ldg(reinterpret_cast<const unsigned short*>(from + k * b.p.plane));
      }
    }
  }
  __device__ __forceinline__ void put(const Asked& a, const Stage& s, int n, int half) const {
#pragma unroll
    for (int i = 0; i < kRounds; ++i) {
      const int c = column(i, half);
      if (64 * i + 32 * half >= S::kColumns || !has(i, half, c)) continue;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const float2 rg = __half22float2(as_half2(a.v[i][r][0] | static_cast<unsigned>(a.v[i][r][1]) << 16U));
        const float blue = __half22float2(as_half2(a.v[i][r][2])).x;
        const float luma = fmaf(b.p.luma[2], blue, fmaf(b.p.luma[1], rg.y, b.p.luma[0] * rg.x));
        const bool in = within(s.x - 2 + c, b.p.width) && within(s.y + 7 + r, b.p.height);
        const int to = row(n, r);
        sts16(light(to, c), as_word(__float2half2_rn(in ? luma - .5F : -.5F)) & 0xffffU);
        sts32(colour(to, c), as_word(__floats2half2_rn(rg.x - luma, blue - luma)));
      }
    }
  }
};

// --- First layer ---

// The products of the luma: windows of five rows by six columns, for pairs of pixels, then a one that brings
// the bias: thirty-two inputs. The word i of a window: row i / 3, columns 2 · (i % 3) and the next one.
inline constexpr std::uint32_t kOne = 0x3c00;

// The borders. A fold is wrong there: it goes through pixels of its middle tensor that are outside the image,
// where the network has zeros. What it has too much depends on the pixels of the border only.
struct Border {
  int row, column;  // 0: inside; 1: first, 2: last
  __device__ __forceinline__ explicit Border(int i) : row((i + 1) / 3), column((i + 1) % 3) {}
};
// Those that `rows` rows from the row y on and the pairs of a warp from the column x on meet, a bit each.
__device__ __forceinline__ unsigned borders_at(const Params& p, int y, int rows, int x) {
  const unsigned columns =
      1U | (within(-x, 2 * kPairs) ? 2U : 0U) | (within(p.width - 1 - x, 2 * kPairs) ? 4U : 0U);
  return (columns | (within(-y, rows) ? columns << 3U : 0U) |
          (within(p.height - 1 - y, rows) ? columns << 6U : 0U)) >>
         1U;
}
// The next one, taken out of them.
__device__ __forceinline__ int next(unsigned& borders) {
  const int i = __ffs(static_cast<int>(borders)) - 1;
  borders &= borders - 1;
  return i;
}
template <class S>
struct Luma {
  const Rings<S>& rings;
  int pair, k;  // of the lane: its row of an mma, its inputs

  // The inputs 2k, 2k + 1 and those eight further on, of the window centred on the row and the pair:
  // `up` and `left` in the rings. Odd: the pair starts on an odd column of the rings.
  template <bool kOdd>
  __device__ __forceinline__ void window(std::uint32_t (&a)[4], int chunk, int n, int up, int left) const {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int i = 8 * chunk + 4 * q + k, row = Rings<S>::row(n, up - 2 + min(i / 3, 4));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int column = max(left + 2 * (pair + 8 * h) - 2 + 2 * (i % 3), 0);
        const std::uint32_t v = kOdd ? lds16(rings.light(row, column)) | lds16(rings.light(row, column + 1))
                                                                             << 16U
                                     : lds32(rings.light(row, column));
        a[2 * q + h] = i == 15 ? kOne : v;
      }
    }
  }

  // The eight inputs of a border, of a row of the rings. x: of the image, the first column of the warp's
  // pairs.
  __device__ __forceinline__ void border(std::uint32_t (&a)[2], Border b, int n, int up, int left,
                                         int x) const {
    const int column = (b.column == 1 ? 0 : rings.b.p.width - 1) - x;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j = pair + 8 * h;
      const auto light = [&](int dy, int dx) {
        return lds16(rings.light(Rings<S>::row(n, up + dy), max(left + dx, 0)));
      };
      std::uint32_t v = k == 3 ? kOne : 0U;
      if (b.column == 0) {
        if (k < 3) v = light(0, 2 * j - 2 + 2 * k) | light(0, 2 * j - 1 + 2 * k) << 16U;
      } else if (column >> 1 != j) {
        v = 0U;
      } else if (b.row != 0) {
        if (k == 0) v = light(0, column);
      } else if (k < 3) {
        v = light(2 * k - 2, column) | (k < 2 ? light(2 * k - 1, column) << 16U : 0U);
      }
      a[h] = v;
    }
  }
};

// The weights of a lane of the last layer, in the order of pack().
template <class S>
struct LastWeights {
  static constexpr int kLights = S::kGroups;  // chunks of the luma: with 32 channels, one is the other warp's
  std::uint32_t sums[kSums][S::kTaps][2], light[kLights][2];
};

template <class S>
struct EndsWorker {
  const Block<S>& b;
  const Rings<S> rings;
  const int half, pair, k;
  const uint4* const border;  // the weights of the lane for the borders

  __device__ __forceinline__ EndsWorker(const Block<S>& block, int which)
      : b(block),
        rings{block},
        half(which),
        pair(block.lane >> 2),
        k(block.lane & 3),
        border(block.p.weights + (S::kBordersAt + which * S::kBorders * S::kBorderFours) * 32 + block.lane) {}
  __device__ __forceinline__ int across() const { return S::kGroups == 2 ? 32 * half : 0; }
  __device__ __forceinline__ uint4 border_four(int which, int i) const {
    return __ldg(border + (which * S::kBorderFours + i) * 32);
  }

  __device__ __forceinline__ void first(Row (&to)[kRows], const std::uint32_t (&w)[2][4][2], const Stage& s,
                                        int n, int side) const {
    const Luma<S> luma{rings, pair, k};
    const int left = 2 + S::kUnit * side + across();
    Frag sum[kRows][4];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
      for (int o = 0; o < 4; ++o) sum[r][o].r[0] = sum[r][o].r[1] = 0U;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        std::uint32_t a[4];
        luma.template window<false>(a, c, n, r - 2, left);
#pragma unroll
        for (int o = 0; o < 4; ++o) sum[r][o].mma(a, w[c][o][0], w[c][o][1]);
      }
    }
    const int y = s.y + S::kReach, x = s.x + S::kUnit * side + across();
    const bool whole = y > 0 && y + kRows < b.p.height && x > 0 && x + 2 * kPairs < b.p.width;
    if (!whole)
#pragma unroll
      for (int r = 0; r < kRows; ++r)
#pragma unroll 1
        for (unsigned borders = borders_at(b.p, y + r, 1, x); borders != 0;) {
          const int i = next(borders);
          const uint4 taken = border_four(i, 0);
          std::uint32_t a[2];
          luma.border(a, Border(i), n, r - 2, left, x);
          sum[r][0].mma(a, taken.x);
          sum[r][1].mma(a, taken.y);
          sum[r][2].mma(a, taken.z);
          sum[r][3].mma(a, taken.w);
        }
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int h = 0; h < 2; ++h) to[r][e][h] = four(sum[r][2 * e], sum[r][2 * e + 1], h);
  }

  // --- Last layer ---

  // The first column of the image that a unit of the warp gives.
  __device__ __forceinline__ int column_of(const Stage& s, int side) const {
    return s.x - S::kReach + S::kUnit * side + across();
  }
  // The rows of a tap column at the point j of a product of polynomials: 0, 1, −1, 1/2, −1/2 and infinity.
  __device__ __forceinline__ static void evaluate(int j, const std::uint32_t (&x)[kRows][4],
                                                  std::uint32_t (&v)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = j == 0   ? x[0][i]
             : j == 1 ? plus(x[0][i], x[1][i])
             : j == 2 ? minus(x[0][i], x[1][i])
             : j == 3 ? fma(.5F, x[1][i], x[0][i])
             : j == 4 ? fma(-.5F, x[1][i], x[0][i])
                      : x[1][i];
  }
  // The coefficients of the product from its values, some of which pack() has scaled.
  __device__ __forceinline__ static void interpolate(const std::uint32_t (&m)[kSums],
                                                     std::uint32_t (&s)[kSums]) {
    const std::uint32_t even = plus(m[1], m[2]), odd = minus(m[1], m[2]), near = plus(m[3], m[4]),
                        other = minus(m[3], m[4]);
    s[0] = m[0];
    s[5] = m[5];
    s[4] = fma(4.F, m[0], minus(even, near));
    s[2] = fma(-5.F, m[0], fma(-.25F, even, near));
    s[3] = fma(-1.25F, m[5], fma(-.5F, other, odd));
    s[1] = minus(fma(-1.F, m[5], fma(.75F, odd, 0U)), s[3]);
  }

  // The two next rows of the phases, at the end of what the two new rows of the last activation bring: these
  // give to four rows further down, which wait in `late`.
  __device__ __forceinline__ void last(std::uint32_t (&done)[kRows][2], std::uint32_t (&late)[4][2],
                                       const LastWeights<S>& w, int n, int side) const {
    const std::uint32_t slot = b.base + S::kThinAt + (Block<S>::buffer(kWide, side) - S::kSlots) * S::kThin,
                        edge = b.base + S::kThinEdgeAt + (n & 1) * S::kThinEdge, zero = b.base + S::kZeroAt;
    const int lane = again(b.lane), chunk = S::kGroups == 1 ? half : 0;
    const Pairs from[3]{pairs<S, 2>(slot, edge, zero, lane, half, side, 2),
                        pairs<S, 2>(slot, edge, zero, lane, half, side, 1),
                        pairs<S, 2>(slot, edge, zero, lane, half, side, 0)};
    const bool whole = [&] {
      const Stage s = b.stage(n);
      const int x = column_of(s, side);
      return s.y > 0 && s.y + kRows + 2 < b.p.height && x > 0 && x + 2 * kPairs < b.p.width;
    }();
    Frag sum[kSums];
#pragma unroll
    for (Frag& v : sum) v.r[0] = v.r[1] = 0U;
    // As in Wide: what is loaded for some products waits for those that come three taps before them.
    std::uint32_t after[S::kTaps];
#pragma unroll
    for (int c = 0; c < S::kTaps; ++c) {
      const std::uint32_t held = c < 3 ? 0U : after[c - 3];
      std::uint32_t rows[kRows][4];
#pragma unroll
      for (int r = 0; r < kRows; ++r) ptx::ldmatrix4(rows[r], from[c / 2].at(r, c & 1, chunk, held));
      if (c == S::kTaps - 1 && whole) b.freed(kWide, side).done();
#pragma unroll
      for (int i = 0; i < kSums; ++i) {
        std::uint32_t v[4];
        evaluate(i, rows, v);
        sum[i].mma(v, w.sums[i][c][0], w.sums[i][c][1]);
      }
      after[c] = sum[kSums - 1].r[0] & b.p.zero;
    }
    const Stage s = b.stage(n);  // again: no register for it during the products
    Frag extra[kRows];
#pragma unroll
    for (Frag& v : extra) v.r[0] = v.r[1] = 0U;
    if (!whole) {
      borders(sum, extra, from, chunk, s.y + 2, column_of(s, side));
      b.freed(kWide, side).done();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      std::uint32_t m[kSums], v[kSums];
#pragma unroll
      for (int i = 0; i < kSums; ++i) m[i] = sum[i].r[h];
      interpolate(m, v);
      if (!whole)
#pragma unroll
        for (int r = 0; r < kRows; ++r) v[r + 2] = plus(v[r + 2], extra[r].r[h]);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = plus(v[i], late[i][h]);
#pragma unroll
      for (int i = 0; i < kRows; ++i) done[i][h] = v[i];
#pragma unroll
      for (int i = 0; i < 4; ++i) late[i][h] = v[kRows + i];
    }
    add_light(done, w, s, again(n), side, whole);
  }

  // What these rows take from the luma. whole: the pairs of the warp see no border.
  __device__ __forceinline__ void add_light(std::uint32_t (&done)[kRows][2], const LastWeights<S>& w,
                                            const Stage& s, int n, int side, bool whole) const {
    // In the rings, then in the image.
    const int left = -3 + S::kUnit * side + across(), x = column_of(s, side);
    const int lane = again(b.lane);
    const Luma<S> luma{rings, lane >> 2, lane & 3};
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      Frag v{{done[r][0], done[r][1]}};
#pragma unroll
      for (int c = 0; c < LastWeights<S>::kLights; ++c) {
        std::uint32_t a[4];
        luma.template window<true>(a, S::kGroups == 1 ? half : c, n, r - 7, left);
        v.mma(a, w.light[c][0], w.light[c][1]);
      }
      if (!whole && (S::kGroups == 2 || half == 0))
#pragma unroll 1
        for (unsigned borders = borders_at(b.p, s.y + r, 1, x); borders != 0;) {
          const int i = next(borders);
          const uint4 taken = border_four(i, S::kBorderLight / 4);
          std::uint32_t a[2];
          luma.border(a, Border(i), n, r - 7, left, x);
          v.mma(a, taken.x);
        }
      done[r][0] = v.r[0];
      done[r][1] = v.r[1];
    }
  }

  // What the borders take from the sums. y: the row of the image of the first of the two rows of the last
  // activation; x: the first column of the pairs of the output.
  __device__ __forceinline__ void borders(Frag (&sum)[kSums], Frag (&extra)[kRows], const Pairs (&from)[3],
                                          int chunk, int y, int x) const {
#pragma unroll 1
    for (unsigned borders = borders_at(b.p, y, kRows, x); borders != 0;) {
      const int which = next(borders);
      const Border at(which);
      const int row = (at.row == 1 ? 0 : b.p.height - 1) - y,
                column = (at.column == 1 ? 0 : b.p.width - 1) - x;
      // Only the pair of the border keeps its inputs.
      const auto only = [&](std::uint32_t (&v)[4]) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
          if (at.column != 0 && column >> 1 != pair + 8 * h) v[h] = v[2 + h] = 0U;
      };
      if (at.row == 0) {
        std::uint32_t taken[2 * kSums];
        load_words(taken, 2 * kSums, border + (which * S::kBorderFours + S::kBorderSums / 4) * 32, 0);
        std::uint32_t rows[kRows][4];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          ptx::ldmatrix4(rows[r], from[1].at(r, column & 1, chunk));
          only(rows[r]);
        }
#pragma unroll
        for (int j = 0; j < kSums; ++j) {
          std::uint32_t v[4];
          evaluate(j, rows, v);
          sum[j].mma(v, taken[2 * j], taken[2 * j + 1]);
        }
        continue;
      }
      const int taps = at.column == 0 ? S::kTaps : 1;
#pragma unroll 1
      for (int c = 0; c < taps; ++c) {
        const int tap = at.column == 0 ? c : 2 + (column & 1);
        const Pairs pair_of{tap < 2   ? from[0].first
                            : tap < 4 ? from[1].first
                                      : from[2].first,
                            tap < 2   ? from[0].step
                            : tap < 4 ? from[1].step
                                      : from[2].step};
        std::uint32_t v[4];
        ptx::ldmatrix4(v, pair_of.at(row, tap & 1, chunk));
        only(v);
        const uint4 taken = border_four(which, S::kBorderSums / 4 + c / 2);
#pragma unroll
        for (int r = 0; r < kRows; ++r)
          if (r == row) extra[r].mma(v, c % 2 == 0 ? taken.x : taken.z, c % 2 == 0 ? taken.y : taken.w);
      }
    }
  }
};

// --- Image ---

// The rows of the image that a stage gives, by the warp that has the columns of a unit: the bilinear colour,
// its share of the luma, and the enlarged luma.
template <class S>
__device__ __forceinline__ void write_image(const Block<S>& b, int n, int side) {
  const Stage s = b.stage(n);
  const int part = 2 * (n & 1) + side;
  b.summed(part).wait(64 * (n / 2 + 1));
  if (!s.gives) {
    b.used(part, side);
    return;
  }
  const Rings<S> rings{b};
  const Params& p = b.p;
#pragma unroll(kShort ? 1 : S::kGroups)
  for (int g = 0; g < S::kGroups; ++g) {
    const int across = S::kUnit * side + 32 * g + b.lane, x = s.x - S::kReach + across;
    __half2 colour[kRows + 2][3];
#pragma unroll
    for (int r = 0; r < kRows + 2; ++r) {
      const int row = Rings<S>::row(n, r - 8);
#pragma unroll
      for (int c = 0; c < 3; ++c) colour[r][c] = as_half2(lds32(rings.colour(row, max(across - 4 + c, 0))));
    }
    uint4 sums[2];  // of the two warps, or of one: a word per row, of the upper phases, then the lower ones
    const std::uint32_t from = b.base + S::kPartAt + part * S::kPart + b.lane * (S::kPart / 64);
#pragma unroll
    for (int w = 0; w < S::kChunks; ++w)
      sums[w] = ptx::lds128(from + (S::kGroups == 2 ? g : w) * (S::kPart / 2));
    if (g == S::kGroups - 1) b.used(part, side);
    if (x < (s.x > 0 ? s.x + S::kReach : 0) || x >= p.width) continue;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (s.y + r >= p.height) break;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        __half2 v[3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
          v[c] = __hfma2(__float2half2_rn(.25F), colour[r + 2 * i][c],
                         __hmul2(__float2half2_rn(.75F), colour[r + 1][c]));
        const auto word = [&](const uint4& u) { return i == 0 ? r == 0 ? u.x : u.y : r == 0 ? u.z : u.w; };
        float2 luma = __half22float2(as_half2(word(sums[0])));
        if (S::kChunks == 2) {
          const float2 more = __half22float2(as_half2(word(sums[1])));
          luma = {luma.x + more.x, luma.y + more.y};
        }
        const __half2 middle = __hmul2(__float2half2_rn(.75F), v[1]);
        float out[3][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float2 rb = __half22float2(__hfma2(__float2half2_rn(.25F), v[2 * e], middle));
          const float l = fminf(fmaxf(e == 0 ? luma.x : luma.y, p.low), p.high);
          out[0][e] = __saturatef(l + rb.x);
          out[1][e] = __saturatef(fmaf(p.blue, rb.y, fmaf(p.red, rb.x, l)));
          out[2][e] = __saturatef(l + rb.y);
        }
        char* const to = p.out + ((static_cast<long>(2 * (s.y + r) + i) * p.width + x) * 4);
#pragma unroll
        for (int c = 0; c < 3; ++c)
          *reinterpret_cast<__half2*>(to + 4 * c * p.plane) = __floats2half2_rn(out[c][0], out[c][1]);
      }
    }
  }
}

// --- Kernel ---

// The rows of the other unit, whose turn comes, then those of this one.
__device__ __forceinline__ void turn(Row (&held)[2][2], const Row (&now)[2]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    (&held[0][0][0][0])[i] = (&held[1][0][0][0])[i];
    (&held[1][0][0][0])[i] = (&now[0][0][0])[i];
  }
}

template <class S>
__device__ __forceinline__ void wide_layer(const Block<S>& b, int layer, int half) {
  const Wide<S> w(b.p.weights + static_cast<long>(2 * layer + half) * S::kWideFours * 32, b.lane);
  const Giver<S> to{b, half};
  const Keeper<S> keeper(b, layer, half);
  const int pair = b.lane >> 2;
  Row held[2][2];
  if (!S::kKeeps)
#pragma unroll
    for (int i = 0; i < 16; ++i) (&held[0][0][0][0])[i] = zeros();
#pragma unroll 1
  for (int n = 0; n < b.stages(); ++n) {
    const bool dry = b.stage(n).dry;
#pragma unroll(kUnits)
    for (int side = 0; side < 2; ++side) {
      b.filled(layer, side).wait(64 * (b.before(layer, side, n) + 1));
      Row rows[kRows];
      if (dry) {
        clear(rows);
      } else {
        const std::uint32_t slot = b.base + Block<S>::buffer(layer, side) * S::kSlot,
                            edge = b.base + S::kEdgeAt + (2 * layer + (n & 1)) * S::kEdge,
                            zero = b.base + S::kZeroAt;
        const int lane = again(b.lane);
        w.multiply(rows, pairs<S, 1>(slot, edge, zero, lane, half, side, 1),
                   pairs<S, 1>(slot, edge, zero, lane, half, side, 0), b.p.zero, lane);
      }
      b.freed(layer, side).done();
      const Count room = b.freed(layer + 1, side);
      const int seen = room.look();  // now, for its answer to be there after what follows
      rectify<S>(rows);
      const Stage s = b.stage(n);  // again: no register for it during the products
      bound<S>(rows, b.p, s.y + S::kReach - 1 - layer,
               s.x - 1 - layer + S::kUnit * side + (S::kGroups == 2 ? 32 * half : 0), pair);
      room.wait(64 * b.before(layer + 1, side, n), seen);
      if (layer + 1 == kWide) {
        to.plain(side, n & 1, rows);
      } else {
        Row now[2];
        if (S::kKeeps)
          keeper.load(now, side);
        else
#pragma unroll
          for (int i = 0; i < 8; ++i) (&now[0][0][0])[i] = (&held[0][0][0][0])[i];
        to.points(layer + 1, side, n & 1, rows, now);
        if (S::kKeeps)
          keeper.store(now, side);
        else
          turn(held, now);
      }
      b.filled(layer + 1, side).done();
    }
  }
}

// The image comes in and, some stages later, goes out twice as large.
template <class S>
__device__ __forceinline__ void image(const Block<S>& b, int half) {
  const Rings<S> rings{b};
  typename Rings<S>::Asked asked;
  const int stages = b.stages();
  Stage s = b.stage(0);
  rings.ask(asked, s, half);
#pragma unroll 1
  for (int n = 0; n < stages + S::kLag; ++n) {
    if (n < stages) {
      // The rows of a stage come from the card while others go out.
#pragma unroll
      for (int side = 0; side < 2; ++side) b.written(side).wait(32 * (n - S::kBack + 1));
      rings.put(asked, s, n, half);
      b.light(half).done();
      s = b.stage(min(n + 1, stages - 1));
      rings.ask(asked, s, half);
    }
    if (n >= S::kLag) write_image(b, n - S::kLag, half);
  }
}

// The luma gives the first activation.
template <class S>
__device__ __forceinline__ void first_layer(const Block<S>& b, int half) {
  std::uint32_t w[2][4][2];
  load_words(&w[0][0][0], S::kFirst, b.p.weights + static_cast<long>(S::kEndsAt + half * S::kEndFours) * 32,
             b.lane);
  const EndsWorker<S> work(b, half);
  const Giver<S> to{b, half};
  Row held[2][2];
#pragma unroll
  for (int i = 0; i < 16; ++i) (&held[0][0][0][0])[i] = zeros();
#pragma unroll 1
  for (int n = 0; n < b.stages(); ++n) {
    const Stage s = b.stage(n);
#pragma unroll
    for (int side = 0; side < 2; ++side) b.light(side).wait(32 * (n + 1));
#pragma unroll(kUnits)
    for (int side = 0; side < 2; ++side) {
      Row rows[kRows];
      if (s.dry)
        clear(rows);
      else
        work.first(rows, w, s, n, side);
      rectify<S>(rows);
      bound<S>(rows, b.p, s.y + S::kReach, s.x + S::kUnit * side + work.across(), work.pair);
      b.freed(0, side).wait(64 * b.before(0, side, n));
      Row now[2];
#pragma unroll
      for (int i = 0; i < 8; ++i) (&now[0][0][0])[i] = (&held[0][0][0][0])[i];
      to.points(0, side, n & 1, rows, now);
      turn(held, now);
      b.filled(0, side).done();
    }
  }
}

// The last activation gives the phases of the luma.
template <class S>
__device__ __forceinline__ void last_layer(const Block<S>& b, int half) {
  LastWeights<S> w;
  load_words(&w.sums[0][0][0], S::kLast + S::kLuma,
             b.p.weights + static_cast<long>(S::kEndsAt + half * S::kEndFours + S::kFirst / 4) * 32, b.lane);
  const EndsWorker<S> work(b, half);
  std::uint32_t late[2][4][2];
#pragma unroll
  for (int i = 0; i < 16; ++i) (&late[0][0][0])[i] = 0U;
#pragma unroll 1
  for (int n = 0; n < b.stages(); ++n) {
    const bool dry = b.stage(n).dry;
#pragma unroll(kUnits)
    for (int side = 0; side < 2; ++side) {
      std::uint32_t done[kRows][2];
      b.filled(kWide, side).wait(64 * (b.before(kWide, side, n) + 1));
      if (dry) {
        b.freed(kWide, side).done();
#pragma unroll
        for (int i = 0; i < 8; ++i) (&late[0][0][0])[i] = 0U;
      } else {
        work.last(done, late[0], w, n, side);
      }
      // The sums of the other unit, whose turn comes.
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t v = (&late[0][0][0])[i];
        (&late[0][0][0])[i] = (&late[1][0][0])[i];
        (&late[1][0][0])[i] = v;
      }
      const int stage = again(n), part = 2 * (stage & 1) + side;
      b.read(part).wait(32 * (stage / 2));
      if (!dry) {
        // By column of the enlarged pixels' pair, then the upper phases and the lower ones.
        const std::uint32_t at =
            b.base + S::kPartAt + part * S::kPart + half * (S::kPart / 2) + again(b.lane) * (S::kPart / 128);
#pragma unroll
        for (int h = 0; h < 2; ++h)
          sts64(at + h * (S::kPart / 4), {as_half2(done[0][h]), as_half2(done[1][h])});
      }
      b.summed(part).done();
    }
  }
}

template <class S>
__global__ void __launch_bounds__(kThreads, 1) stream(const Params p) {
  // Each card has its shape (net.cu): the others are not worth the time to compile them.
  if constexpr ((S::kShared == kTuring) != resident::kTuring) return;
  extern __shared__ __align__(256) unsigned char raw[];
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  Block<S> b{p, ptx::smem_u32(raw), static_cast<int>(threadIdx.x) & 31};
  b.cut();
  // The counts, the line of zeros, and the rows of the luma above those that the first stage brings: they
  // only serve pixels that nobody needs, but would spread if they were not numbers.
#pragma unroll 1
  for (int at = S::kLightAt + 4 * static_cast<int>(threadIdx.x); at < S::kStagesAt; at += 4 * kThreads)
    sts32(b.base + at, 0U);
  __syncthreads();
  if (b.stages() == 0) return;
  // Three warps to a scheduler: halves of the two first wide layers and of the image; of the last wide layer
  // and of both ends. About as many products each.
  const int half = warp & 1, role = warp >> 1;
  switch (role) {
    case 0:
    case 1:
    case 2:
      if (kShort)
        wide_layer<S>(b, role * 5 % 3, half);
      else if (role == 1)
        wide_layer<S>(b, 2, half);
      else
        wide_layer<S>(b, role >> 1, half);
      break;
    case 3:
      first_layer<S>(b, half);
      break;
    case 4:
      image<S>(b, half);
      break;
    default:
      last_layer<S>(b, half);
      break;
  }
}

}  // namespace kirari::gpu::cuda::artcnn
