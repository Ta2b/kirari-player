// What the warps of a block of ArtCNN's kernel share (nets/artcnn/stream.cuh): its stages, the places of the
// activations in shared memory, and the counts by which the warps wait for each other.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/nets/artcnn/stream.h"

namespace kirari::gpu::cuda::artcnn {

using resident::as_half2;
using resident::as_word;
using resident::Four;
using resident::sts64;
using resident::within;
using residual::Count;

// The instruction caches of an RTX 20 hold little more than one turn of each layer's loop: there, the units
// of a strip run the same code, and so do the wide layers. Later generations hold more, and are faster
// without.
inline constexpr bool kShort = resident::kTuring;
inline constexpr int kUnits = kShort ? 1 : 2;  // of a strip, in the code of a loop

// --- Shared memory, by words and halves ---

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

// --- The lanes of a warp ---

// The same number, for the compiler to work out again what comes from it: it would keep it all in registers.
__device__ __forceinline__ int again(int v) {
  asm volatile("mov.u32 %0, %0;" : "+r"(v));
  return v;
}
// The number of the warp, from votes: the compiler then knows that all its lanes have the same one, and go
// the same way at the branches that depend on it. It would bring them together again after each of these.
__device__ __forceinline__ int warp_number() {
  unsigned v = 0U;
#pragma unroll
  for (unsigned bit = 0; bit < 4; ++bit)
    v |= __ballot_sync(~0U, (threadIdx.x >> (5U + bit) & 1U) != 0U) & 1U << bit;
  return static_cast<int>(v);
}

// --- Stages ---

// A stage adds two rows to every activation of its strip.
struct Stage {
  int x, y;    // of the strip: the first column of the first activation; the first row of the image it gives
  bool gives;  // whether the block writes them
  bool dry;    // whether it only brings the image in: the first ones of a piece of strip
  bool left, right;  // by unit: whether no layer computes a pixel at a border of the image, or outside
  bool over;         // after the last one

  // Not an array, which an RTX 20, whose units run the same code, would keep in the memory of the card.
  __device__ __forceinline__ bool inside(int side) const { return side == 0 ? left : right; }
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
    // After the last one, another that computes nothing: some warps end a unit at the next one.
    if (threadIdx.x == 0) {
      sts32(base + S::kStagesAt, stages);
      sts32(base + S::kTableAt + 4 * stages, kDry);
      sts32(base + S::kTableAt + 4 * stages + 4, kOver);
    }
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
      const int x = static_cast<int>(column) * S::kUseful - 1, y = row * kRows;
      const bool rows = !dry && y > 0 && y + S::kReach + kRows < p.height;
      std::uint32_t word = column << 16 | static_cast<unsigned>(row + kBias) << 4 | (dry ? kDry : 0U) |
                           (at >= above ? 1U : 0U);
#pragma unroll
      for (int side = 0; side < 2; ++side)
        if (rows && x + S::kUnit * side > S::kReach && x + S::kUnit * (side + 1) < p.width)
          word |= 4U << side;
      sts32(base + S::kTableAt + 4 * i, word);
    }
  }
  // Read again at each stage, for the wide layers have no register to spare.
  __device__ __forceinline__ int stages() const { return static_cast<int>(lds32(base + S::kStagesAt)); }
  __device__ __forceinline__ std::uint32_t word(int n) const { return lds32(base + S::kTableAt + 4 * n); }
  __device__ __forceinline__ Stage stage(int n) const { return stage_of(word(n)); }
  __device__ __forceinline__ static Stage stage_of(std::uint32_t v) {
    return {static_cast<int>(v >> 16) * S::kUseful - 1,
            (static_cast<int>(v >> 4 & 0xfff) - kBias) * kRows,
            (v & 1) != 0,
            (v & kDry) != 0,
            (v & 4) != 0,
            (v & 8) != 0,
            v == kOver};
  }
  // Whether a stage computes something.
  __device__ __forceinline__ static bool runs(std::uint32_t v) { return v != kOver && (v & kDry) == 0; }

  // --- Places ---

  // Where a pair of columns of a unit of the stage n has its first run in an activation. The last ones of a
  // left unit are in their second place at every other stage, or always when the right unit takes the same
  // buffer.
  __device__ __forceinline__ std::uint32_t place(int activation, int n, int side, int pair) const {
    int at = S::slot(activation, side) + 16 * pair;
    const int back = S::kUnitPairs - pair;
    if (side == 0 && back <= S::needed(activation) && (S::buffers(activation) == 1 || (n & 1) != 0))
      at += S::away(activation, back);
    return base + static_cast<unsigned>(at);
  }
  // The same for a pair before those of the unit too: of the unit on the left, or zeros.
  __device__ __forceinline__ std::uint32_t near_place(int activation, int n, int side, int pair) const {
    if (pair >= 0) return place(activation, n, side, pair);
    return side == 0 ? base + S::zeros(activation) : place(activation, n, 0, pair + S::kUnitPairs);
  }
  // The sums of the last layer for a unit of the stage n.
  __device__ __forceinline__ std::uint32_t sums(int n, int side) const {
    return base + static_cast<unsigned>(S::kPartAt + (2 * (n & 1) + side) * S::kPart);
  }

  // --- Counts ---

  // The warps wait for each other through counts of threads, one for each warp, those of the two warps of a
  // layer side by side: a unit is done when both have counted it. The units of a block are numbered, two to a
  // stage.
  //
  // The units of an activation that are there; after the last one, the sums of the last layer.
  static constexpr int kSumsOf = kWide + 1;
  __device__ __forceinline__ static constexpr int given(int activation) { return 2 * activation; }
  // Those that its layer is done with, and whose sums are there for the next activation.
  __device__ __forceinline__ static constexpr int done(int activation) { return 10 + 2 * activation; }
  // With 32 channels, those whose first points nobody reads any more: the wide layer has, or the last
  // activation is there, which has none.
  __device__ __forceinline__ static constexpr int come(int activation) { return 18 + 2 * activation; }
  // The second points of the first activation, when they come later than the others.
  static constexpr int kSecond = 26;
  // The stages whose image has come in; those that have gone out.
  static constexpr int kLit = 28, kWritten = 30;
  static_assert(kWritten + 2 == S::kCounts);

  // Never more than eight bytes at once: the two halves of a warp may see sixteen at different times.
  __device__ __forceinline__ uint2 look(int i) const {
    uint2 v;
    asm volatile("ld.acquire.cta.shared.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "r"(base + S::kCountAt + 4 * i)
                 : "memory");
    return v;
  }
  __device__ __forceinline__ static bool reach(uint2 v, int units) {
    return (static_cast<int>(v.x) >= 32 * units) & (static_cast<int>(v.y) >= 32 * units);
  }
  __device__ __forceinline__ bool reached(int i, int units) const { return reach(look(i), units); }
  // seen: whether an earlier look saw them.
  __device__ __forceinline__ void wait(int i, int units, bool seen = false) const {
    while (!seen) seen = reached(i, units);
  }
  __device__ __forceinline__ Count count(int i) const { return Count(base + S::kCountAt + 4 * i); }
  __device__ __forceinline__ static void fence() { asm volatile("fence.acq_rel.cta;" ::: "memory"); }
  // Units that nobody computes: they are there, and done with. No need to wait for anything, but for the
  // lanes that have not counted the one before: others would count these in their place.
  __device__ __forceinline__ void skip(int i, int units = 2) const {
    __syncwarp();
    fence();
#pragma unroll
    for (int u = 0; u < units; ++u) count(i).add();
  }
  // One unit less, for a count that the warp will bring to a unit that never was.
  __device__ __forceinline__ void owe(int i) const {
    asm volatile(
        "{ .reg .u32 r; atom.relaxed.cta.shared.add.s32 r, [%0], -1; }" ::"r"(base + S::kCountAt + 4 * i)
        : "memory");
  }
  // How many units an activation must be done with for the unit v to take the place of one of them.
  __device__ __forceinline__ static int gone(int activation, int v) { return v + 1 - S::buffers(activation); }

 private:
  static constexpr int kBias = 8;
  static constexpr std::uint32_t kDry = 2U, kOver = ~0U;
};

}  // namespace kirari::gpu::cuda::artcnn
