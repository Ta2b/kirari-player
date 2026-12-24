// What the warps of a block of ArtCNN's kernel share (nets/artcnn/stream.cuh): its stages, the places of the
// activations in shared memory, and the counts by which the warps wait for each other.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/kernels/count.cuh"
#include "gpu/nvidia/nets/artcnn/stream.h"

namespace kirari::gpu::cuda::artcnn {

using resident::as_half2;
using resident::as_word;
using resident::Four;
using resident::sts64;
using resident::within;

// The instruction caches of an RTX 20 hold little more than one turn of each layer's loop: there, the units
// of a strip run the same code, and so do the wide layers. Later generations hold more, and are faster
// without.
inline constexpr bool kShort = resident::kTuring;
inline constexpr int kUnits = kShort ? 1 : 2;  // of a strip, in the code of a loop
// The major number of the card's compute capability. The host has one code for all: it asks the device.
#if defined(__CUDA_ARCH__)
inline constexpr int kMajor = __CUDA_ARCH__ / 100;
#else
inline constexpr int kMajor = 8;
#endif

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

// A stage adds two rows to every activation of its strip. What its word says (stream.h):
struct Stage {
  int x, y;    // of the strip: the first column of the first activation; the first row of the image it gives
  bool gives;  // whether the block writes them
  bool dry;    // whether it only brings the image in: the first ones of a piece of strip
  bool left, right;  // by unit: whether no layer computes a pixel at a border of the image, or outside
  bool follows;      // whether the block has kept the columns on the left of the strip
  bool over;         // after the last one

  __device__ __forceinline__ explicit Stage(std::uint32_t word)
      : x(static_cast<int>(word >> (kColumnAt - 1) & ~1U) - 1),
        y((static_cast<int>(word >> kRowAt & kField) - kRowsAbove) * kRows),
        gives((word & kGives) != 0),
        dry((word & kDry) != 0),
        left((word & kNoBorder) != 0),
        right((word & 2 * kNoBorder) != 0),
        follows((word & kFollows) != 0),
        over(word == kOver) {}
  // Not an array, which an RTX 20, whose units run the same code, would keep in the memory of the card.
  __device__ __forceinline__ bool inside(int side) const { return side == 0 ? left : right; }
};
// The words of the stage that a warp is at, and of those before and after it.
struct Words {
  std::uint32_t before, now, after;
};

template <class S>
struct Block {
  const Params& p;
  std::uint32_t base;  // shared memory
  int lane;

  // Every thread, before a barrier: the stages of the block.
  __device__ __forceinline__ void cut() {
    const std::uint32_t* const words = p.words + static_cast<long>(blockIdx.x) * p.most;
    for (int i = static_cast<int>(threadIdx.x); i < p.most; i += kThreads)
      sts32(base + S::kStagesAt + 4 * i, words[i]);
  }
  // Read again at each stage, for the wide layers have no register to spare.
  __device__ __forceinline__ int stages() const { return static_cast<int>(lds32(base + S::kStagesAt)); }
  __device__ __forceinline__ std::uint32_t word(int n) const { return lds32(base + S::kTableAt + 4 * n); }
  __device__ __forceinline__ Stage stage(int n) const { return Stage(word(n)); }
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
  // The same for a pair before those of the unit too: of the unit on the left, or what a strip has there.
  __device__ __forceinline__ std::uint32_t near_place(int activation, int n, int side, int pair) const {
    if (pair >= 0) return place(activation, n, side, pair);
    return side == 0 ? base + S::before(activation, -pair) : place(activation, n, 0, pair + S::kUnitPairs);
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
  // Those whose first points nobody reads any more, where these leave their place before the others: the wide
  // layer has, or the last activation is there, which has none.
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
  __device__ __forceinline__ void watch(int i, int units, bool seen = false) const {
    while (!seen) seen = reached(i, units);
  }
  // The same by a warp that may see them a little later.
  __device__ __forceinline__ void wait(int i, int units, bool seen = false) const {
    while (!seen) {
      seen = reached(i, units);
      if constexpr (S::kPauses)
        if (!seen) __nanosleep(20);
    }
  }
  __device__ __forceinline__ Count count(int i) const { return Count(base + S::kCountAt + 4 * i); }
  // Units that nobody computes: they are there, and done with. No need to wait for anything, but for the
  // lanes that have not counted the one before: others would count these in their place.
  __device__ __forceinline__ void skip(int i, int units = 2) const {
    __syncwarp();
    Count::settle();
#pragma unroll
    for (int u = 0; u < units; ++u) count(i).add();
  }
  // One unit less, for a count that the warp will bring to a unit that never was.
  __device__ __forceinline__ void owe(int i) const { count(i).owe(); }
  // How many units an activation must be done with for the unit v to take the place of one of them.
  __device__ __forceinline__ static int gone(int activation, int v) { return v + 1 - S::buffers(activation); }
};

}  // namespace kirari::gpu::cuda::artcnn
