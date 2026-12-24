// The kernel of RIFE's assembly (nets/rife/glue.h; docs/engines.md, "RIFE's assembly"): the input of a block,
// that is the flow so far, the two images and their encodings warped by it, the mask and the features of the
// block before; then its first convolution, a 3 × 3 of stride 2, 28 inputs to Cout outputs. The first block
// has the images, their encodings and the instant alone.
//
// Nothing of the input goes through the card's memory. The warps of a block work in groups of three, one per
// quarter of the SM. A sampler goes down a strip of the image, a row of the input at a time: the texture
// units sample the images (nets/rife/frames.h), four sets of fetches on their way all the time. It leaves the
// rows in a ring of shared memory, where two multipliers take them, each for one row of the output in two. So
// the fetches never wait for the products, nor the products for the fetches.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/discard.cuh"
#include "gpu/nvidia/nets/rife/frames.h"
#include "gpu/nvidia/nets/rife/glue.h"
#include "gpu/nvidia/nets/rife/tables.h"

namespace kirari::gpu::cuda::rife::assembly {

using conv_native::Acc;
using conv_native::Frag;
using resident::as_half2;
using resident::as_word;

// --- Geometry ---

inline constexpr int kGroups = 4, kMultipliers = 2;  // of a block; per group
inline constexpr int kThreads = kGroups * (1 + kMultipliers) * 32;
inline constexpr int kChannels = 32;             // stored per point of the input
inline constexpr int kPitch = 15;                // finished outputs across a strip, of the sixteen of an mma
inline constexpr int kRow = 32 * kChannels * 2;  // bytes: a row of the input of a strip

// D: the reduction of the block; Last: that of the block before, D itself for the second block of 8 8 4 2 1,
// twice D otherwise, 0 for the first block, which has no flow.
//
// The fetches go by batches of four sets, a set being one fetch per lane in each texture. At full size a lane
// samples its column, a set per row. At half size too, the four samples of a row in four sets: the flows are
// then linear down the lane. At a quarter and an eighth, the points are far apart in the images: the lanes of
// a quad take the four samples of the same point, which the caches serve twice as fast.
template <int D, int Last, int Cout>
struct Shape {
  static constexpr bool kFirst = Last == 0, kSame = Last == D;
  static constexpr int kReduce = D, kLast = Last;
  static constexpr int kFlows = kFirst ? 0 : Last == 8 ? 1 : Last == 4 ? 2 : 3;
  static constexpr int kTables = kFirst ? 1 : kFlows;  // of flows: what the arrays hold, never none
  static_assert(kFirst || ((kSame || Last == 2 * D) && (Last == 8 || Last == 4 || Last == 2)));
  static constexpr bool kQuads = D >= 4;
  static_assert(kQuads ? kFlows <= 1 : !kFirst);
  __host__ __device__ static constexpr int scale(int j) { return 8 >> j; }  // table_scale, on the card too
  static constexpr int kSide = D == 1 ? 1 : 2;                     // full-size samples of a point, per axis
  static constexpr int kRows = D == 1 ? 4 : 1;                     // rows of the input per batch
  static constexpr int kTurn = D == 1 || kSame || kFirst ? 1 : 2;  // batches per turn of the sampler's loop
  static constexpr int kAcross = kSame ? 3 : 2;  // rows and columns of features around a point
  static constexpr int kTiles = Cout / 8;
  static constexpr bool kHeld = Cout == 16;            // the weights stay in registers
  static constexpr int kProducts = 9 * 2 * kTiles;     // per 16 outputs
  static constexpr int kWeights = kProducts * 32 * 8;  // bytes
  // Rows of a group in shared memory: an RTX 20 gives 64 KB to a block.
  static constexpr int kRing = D == 1 ? 6 : Cout > 48 ? 3 : 4;
  static constexpr int kCounts = kGroups * kRing * kRow, kHeldAt = kCounts + kGroups * 16;
  static constexpr int kShared = kHeldAt + (kHeld ? 0 : kWeights);

  // The groups of a block go down four strips side by side, whose borders the texture cache then serves
  // twice. Where the points are far apart, there is nothing to share: each group has its own part of the
  // strips.
  static constexpr bool kAbreast = D <= 2;

  // The sample e of the row or column v of the input, at full size.
  __host__ __device__ static constexpr int full(int v, int e) { return D == 1 ? v : D * v + D / 2 - 1 + e; }
};

// --- Parameters ---

struct Params {
  cudaTextureObject_t image[2][kTextures]{};  // of A, of B
  Tables tables;
  const __half* time = nullptr;  // the instant
  char* out = nullptr;           // halves
  int pixel = 0;                 // bytes from a pixel of the output to the next
  int oh = 0, ow = 0;
  const uint4* w = nullptr;  // packed (nets/rife/glue.cu), a slice of Cout outputs after the other
  const float* bias = nullptr;
  float slope = 1.F;       // of the activation, for negative sums; at most 1
  std::uint32_t zero = 0;  // what the compiler cannot know: see Sampler::apart
  Dead dead;
  Walk walk;
};

// --- Between the warps of a group ---

// How many rows a warp has done, for another one to wait on: made by the sampler, taken by a multiplier.
class Progress {
 public:
  __device__ __forceinline__ explicit Progress(std::uint32_t count) : count_(count) {}
  // One more, by every lane once its own copies or reads are behind it.
  __device__ __forceinline__ void done() const {
    asm volatile("{ .reg .u32 r; atom.release.cta.shared.add.u32 r, [%0], 1; }" ::"r"(count_) : "memory");
  }
  // By the other warp: until `rows` are done.
  __device__ __forceinline__ void wait(int rows) {
    while (seen_ < rows * 32)
      asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(seen_) : "r"(count_) : "memory");
  }

 private:
  std::uint32_t count_;
  int seen_ = 0;
};

// The seven values of an image at a position, as the texture units return them: halves by two; floats on a
// Blackwell card, which has no fetch in halves, to pack once they are there.
struct Fetched {
#if __CUDA_ARCH__ >= 1200
  float v[7];
#else
  std::uint32_t v[4];
#endif
};
#if __CUDA_ARCH__ < 1200
__device__ __forceinline__ uint2 sample(cudaTextureObject_t t, float x, float y) {
  uint2 v;
  asm("{ .reg .f16 a, b, c, d;\n tex.2d.v4.f16.f32 {a, b, c, d}, [%2, {%3,%4}];\n mov.b32 %0, {a, b};\n"
      " mov.b32 %1, {c, d}; }"
      : "=r"(v.x), "=r"(v.y)
      : "l"(t), "f"(x), "f"(y));
  return v;
}
#endif
__device__ __forceinline__ void fetch(Fetched& f, const cudaTextureObject_t (&image)[kTextures], float x,
                                      float y) {
#if __CUDA_ARCH__ >= 1200
  const float4 colours = tex2D<float4>(image[0], x, y), first = tex2D<float4>(image[1], x, y),
               last = tex2D<float4>(image[2], x, y);
  f = {colours.x, colours.y, colours.z, first.x, first.y, last.x, last.y};
#else
  const uint2 colours = sample(image[0], x, y);
  f = {colours.x, colours.y, sample(image[1], x, y).x, sample(image[2], x, y).x};
#endif
}
// The same by two halves: r g, b and nothing, e0 e1, e2 e3.
__device__ __forceinline__ void halves(const Fetched& f, std::uint32_t (&to)[4]) {
#if __CUDA_ARCH__ >= 1200
  to[0] = ptx::half2_bits(f.v[0], f.v[1]);
  to[1] = ptx::half2_bits(f.v[2], 0.F);
  to[2] = ptx::half2_bits(f.v[3], f.v[4]);
  to[3] = ptx::half2_bits(f.v[5], f.v[6]);
#else
#pragma unroll
  for (int i = 0; i < 4; ++i) to[i] = f.v[i];
#endif
}

// Two sums of a lane, in halves when they were added in f16, in floats otherwise: where they start, those of
// another lane, and what the layer gives of their total.
__device__ __forceinline__ void begin(Frag<Acc::kF16>& f, float2 bias) {
  f.r[0] = f.r[1] = ptx::half2_bits(bias.x, bias.y);
}
__device__ __forceinline__ void begin(Frag<Acc::kF32>& f, float2 bias) {
  f.r[0] = f.r[2] = bias.x;
  f.r[1] = f.r[3] = bias.y;
}
__device__ __forceinline__ __half2 sums(const Frag<Acc::kF16>& f, int h) {
  return as_half2(f.r[h]);
}
__device__ __forceinline__ float2 sums(const Frag<Acc::kF32>& f, int h) {
  return f.pair(h);
}
__device__ __forceinline__ __half2 from_lane(__half2 v, int lane) {
  return as_half2(__shfl_sync(0xffffffffU, as_word(v), lane));
}
__device__ __forceinline__ float2 from_lane(float2 v, int lane) {
  return {__shfl_sync(0xffffffffU, v.x, lane), __shfl_sync(0xffffffffU, v.y, lane)};
}
__device__ __forceinline__ __half2 rectified(__half2 a, __half2 b, float slope) {
  return resident::rectified(__hadd2(a, b), __float2half2_rn(slope));
}
__device__ __forceinline__ __half2 rectified(float2 a, float2 b, float slope) {
  const float x = a.x + b.x, y = a.y + b.y;
  return __floats2half2_rn(fmaxf(x, slope * x), fmaxf(y, slope * y));
}

// Where a row keeps the half (eight channels) h of the inputs k of a point: 16 bytes, on banks that eight
// lanes in a row never share, whether they write (as columns or as quads) or read a matrix.
__device__ __forceinline__ std::uint32_t place(int position, int odd, int h, int k) {
  const int high = position >> 3, next = position >> 2 & 1;
  const int bank = ((position >> 1 & 1) ^ odd) << 2 | ((position & 1) ^ high) << 1 | (next ^ odd);
  return static_cast<std::uint32_t>((high + 2 * odd + 4 * h + 8 * k) * 128 + bank * 16);
}

// The part of the work of a group: rows [first, end) of the output of a strip.
struct Segment {
  int strip, first, end;
};

template <class S>
struct Sampler {
  const Params& p;
  const std::uint32_t ring;  // of the group, in shared memory
  const int lane;
  Progress& made;
  Progress (&taken)[kMultipliers];

  // The column of the lane once its samples are added; the one it samples in a set.
  __device__ __forceinline__ int own() const { return S::kQuads ? (lane >> 2) + 8 * (lane & 3) : lane; }
  __device__ __forceinline__ int column(int set) const { return S::kQuads ? (lane >> 2) + 8 * set : lane; }

  __device__ __forceinline__ static void floats(uint2 v, float (&to)[4]) {
    const float2 a = __half22float2(as_half2(v.x)), b = __half22float2(as_half2(v.y));
    to[0] = a.x;
    to[1] = a.y;
    to[2] = b.x;
    to[3] = b.y;
  }
  // The texel (y, x) of a table, clamped down, x being in it.
  __device__ __forceinline__ static unsigned texel(const FlowTable& f, int y, int x) {
    return static_cast<unsigned>(min(max(y, 0), f.height - 1)) * static_cast<unsigned>(f.width) +
           static_cast<unsigned>(x);
  }
  __device__ __forceinline__ static int inside(int x, int width) { return min(max(x, 0), width - 1); }

  // What a point keeps: r g, b and nothing, e0 e1, e2 e3 of both images, then the flows.
  static constexpr int kWords = 10;
  struct Words {
    std::uint32_t w[kWords];
  };

  // --- A batch of fetches ---
  // The compiler keeps one counter for all the fetches on their way: to wait for one is to wait for all. So a
  // batch leaves once the one before has arrived, its positions being ready; the same holds for the loads.
  static constexpr int kKept =
      S::kQuads ? 4 : S::kRows;  // flows of a batch that go to the input: per set, or per row
  struct Batch {
    float x[4][2], y[4][2];  // of the sets, in both images, at full size
    std::uint32_t flow[kKept][2];
  };
  struct Flight {
    Fetched v[4][2];
    std::uint32_t flow[kKept][2];
  };
  __device__ __forceinline__ static void pack(const float (&flow)[4], std::uint32_t (&to)[2]) {
    to[0] = as_word(__floats2half2_rn(flow[0], flow[1]));
    to[1] = as_word(__floats2half2_rn(flow[2], flow[3]));
  }
  __device__ __forceinline__ static void point(Batch& b, int set, const float (&flow)[4], int x, int y) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      b.x[set][i] = static_cast<float>(x) + .5F + flow[2 * i];
      b.y[set][i] = static_cast<float>(y) + .5F + flow[2 * i + 1];
    }
  }
  __device__ __forceinline__ void leave(const Batch& b, Flight& f) const {
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int i = 0; i < 2; ++i) fetch(f.v[s][i], p.image[i], b.x[s][i], b.y[s][i]);
#pragma unroll
    for (int k = 0; k < kKept; ++k) {
      f.flow[k][0] = b.flow[k][0];
      f.flow[k][1] = b.flow[k][1];
    }
  }
  // The batch waits for the sums, through a parameter that is always zero.
  __device__ __forceinline__ void hold(Batch& b, const Words& sum) const {
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        b.x[s][i] = __uint_as_float(__float_as_uint(b.x[s][i]) ^ (sum.w[2 * s + i] & p.zero));
  }
  // A loop that never runs (at: any number the compiler knows nothing of): what is written before stays
  // before.
  __device__ __forceinline__ void apart(int at) const {
#pragma unroll 1
    for (std::uint32_t n = static_cast<std::uint32_t>(at) & p.zero; n != 0U; --n)
      asm volatile("membar.cta;" ::: "memory");
  }

  // --- Flows, a column per lane ---
  // Four rows at full size at a time, those of 4k to 4k + 3: four rows of the input at full size, two at
  // half. Each flow keeps the two rows of texels around, at the columns of the lane. The lower one changes
  // before the first of the four rows at scale 8 (one time in two), before the third at scale 4, before the
  // second and the fourth at scale 2.
  struct Lines {
    float v[S::kTables][2][S::kSide][4];
  };
  struct Across {
    int at[2];  // columns of texels
    float far;  // where the first sample is between them
  };
  struct Rows {
    uint2 v[2];
  };
  struct Asked {
    Rows coarse, middle, fine[2];
  };
  __device__ __forceinline__ Across across(int j, int x) const {
    const int s = S::scale(j), v = 2 * S::full(x, 0) + 1 - s, c = v >> (4 - j);
    return {{inside(c, p.tables.flow[j].width), inside(c + 1, p.tables.flow[j].width)},
            static_cast<float>(v & (2 * s - 1)) / static_cast<float>(2 * s)};
  }
  __device__ __forceinline__ Rows read(int j, const Across& a, int y) const {
    Rows r;
#pragma unroll
    for (int i = 0; i < 2; ++i)
      r.v[i] = __ldg(static_cast<const uint2*>(p.tables.flow[j].data) + texel(p.tables.flow[j], y, a.at[i]));
    return r;
  }
  __device__ __forceinline__ void resample(int j, const Across& a, const Rows& t,
                                           float (&to)[S::kSide][4]) const {
    float v[2][4];
    floats(t.v[0], v[0]);
    floats(t.v[1], v[1]);
#pragma unroll
    for (int e = 0; e < S::kSide; ++e)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        to[e][c] =
            fmaf(v[1][c] - v[0][c], a.far + static_cast<float>(e) / static_cast<float>(S::scale(j)), v[0][c]);
  }
  __device__ __forceinline__ void turn(int j, Lines& l, const Across& a, const Rows& t) const {
#pragma unroll
    for (int e = 0; e < S::kSide; ++e)
#pragma unroll
      for (int c = 0; c < 4; ++c) l.v[j][0][e][c] = l.v[j][1][e][c];
    resample(j, a, t, l.v[j][1]);
  }
  // The turns before the row i of the four numbered k.
  __device__ __forceinline__ void turns(Lines& l, const Across (&a)[S::kFlows], const Asked& t, int k,
                                        int i) const {
    if (i == 0 && (k & 1) != 0) turn(0, l, a[0], t.coarse);
    if (S::kFlows > 1 && i == 2) turn(1, l, a[1], t.middle);
    if (S::kFlows > 2 && (i & 1) != 0) turn(2, l, a[2], t.fine[i >> 1]);
  }
  // The texels they want.
  __device__ __forceinline__ void ask(Asked& t, const Across (&a)[S::kFlows], int k, int i) const {
    if (i == 0 && (k & 1) != 0) t.coarse = read(0, a[0], (k >> 1) + 1);
    if (S::kFlows > 1 && i == 2) t.middle = read(1, a[1], k + 1);
    if (S::kFlows > 2 && (i & 1) != 0) t.fine[i >> 1] = read(2, a[2], 2 * k + 1 + (i >> 1));
  }
  // As they are before the turns of the row i.
  __device__ __forceinline__ void open(Lines& l, const Across (&a)[S::kFlows], int k, int i) const {
#pragma unroll
    for (int j = 0; j < S::kFlows; ++j) {
      const int lower = j == 0 ? (i == 0 ? k : k + 1) >> 1 : j == 1 ? k : 2 * k;
      const Rows r[2] = {read(j, a[j], lower - 1), read(j, a[j], lower)};
      resample(j, a[j], r[0], l.v[j][0]);
      resample(j, a[j], r[1], l.v[j][1]);
    }
  }
  // The flow at the row i of the four and at the column e of the lane, in pixels.
  __device__ __forceinline__ void flow_at(const Lines& l, float coarse, int i, int e, float (&to)[4]) const {
    const float far[3] = {coarse + static_cast<float>(i),
                          i < 2 ? 2.5F + static_cast<float>(i) : static_cast<float>(i) - 1.5F,
                          (i & 1) == 0 ? 1.5F : .5F};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float v = 0.F;
#pragma unroll
      for (int j = 0; j < S::kFlows; ++j) {
        const float near = static_cast<float>(S::scale(j)) - far[j];
        v = j == 0 ? l.v[j][0][e][c] * near : fmaf(l.v[j][0][e][c], near, v);
        v = fmaf(l.v[j][1][e][c], far[j], v);
      }
      to[c] = v;
    }
  }
  // The batch of the rows [i, i + 4 / kSide) of the four numbered k.
  __device__ __forceinline__ void aim(Batch& b, Lines& l, const Across (&a)[S::kFlows], const Asked& t, int k,
                                      int from, int x) const {
    const float coarse = (k & 1) != 0 ? .5F : 4.5F;
    float sum[4] = {};
#pragma unroll
    for (int n = 0; n < 4 / S::kSide; ++n) {
      const int i = from + n;
      turns(l, a, t, k, i);
#pragma unroll
      for (int e = 0; e < S::kSide; ++e) {
        float flow[4];
        flow_at(l, coarse, i, e, flow);
        point(b, n * S::kSide + e, flow, S::full(x, e), 4 * k + i);
        if constexpr (S::kSide == 1)
          pack(flow, b.flow[n]);
        else
#pragma unroll
          for (int c = 0; c < 4; ++c) sum[c] = n + e == 0 ? flow[c] : sum[c] + flow[c];
      }
    }
    if constexpr (S::kSide == 2) pack(sum, b.flow[0]);
  }

  // --- Flow, a sample per lane ---
  // One flow, of scale 8: the four texels around each of the four samples.
  struct Corners {
    uint2 v[4][4];
  };
  __device__ __forceinline__ static int eighths(int at, int e) {
    return 2 * S::full(at, e) - 7;
  }  // in 1/16 of a texel
  __device__ __forceinline__ void ask(Corners& t, int left, int y) const {
    if constexpr (S::kFirst) return;
    const int down = eighths(y, lane >> 1 & 1) >> 4;
    const unsigned rows[2] = {texel(p.tables.flow[0], down, 0), texel(p.tables.flow[0], down + 1, 0)};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int c = eighths(left + column(s), lane & 1) >> 4;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        t.v[s][i] =
            __ldg(static_cast<const uint2*>(p.tables.flow[0].data) +
                  (rows[i >> 1] + static_cast<unsigned>(inside(c + (i & 1), p.tables.flow[0].width))));
    }
  }
  __device__ __forceinline__ void aim(Batch& b, const Corners& t, int left, int y) const {
    if constexpr (S::kFirst) {
      const float still[4] = {};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        b.flow[s][0] = b.flow[s][1] = 0U;
        point(b, s, still, S::full(left + column(s), lane & 1), S::full(y, lane >> 1 & 1));
      }
      return;
    }
    const float d = static_cast<float>(eighths(y, lane >> 1 & 1) & 15);
    std::uint32_t before = 0U;  // the set before: one set at a time takes the registers of its floats
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int x = left + column(s);
      const float a = static_cast<float>(eighths(x, lane & 1) & 15);
      const float w[4] = {(16.F - a) * (16.F - d) / 32.F, a * (16.F - d) / 32.F, (16.F - a) * d / 32.F,
                          a * d / 32.F};
      float flow[4], v[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        floats(make_uint2(t.v[s][i].x ^ (before & p.zero), t.v[s][i].y ^ (before & p.zero)), v[i]);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        flow[c] = v[0][c] * w[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) flow[c] = fmaf(v[i][c], w[i], flow[c]);
      }
      pack(flow, b.flow[s]);
      point(b, s, flow, S::full(x, lane & 1), S::full(y, lane >> 1 & 1));
      before = b.flow[s][0] ^ b.flow[s][1] ^ __float_as_uint(b.x[s][0]) ^ __float_as_uint(b.y[s][0]) ^
               __float_as_uint(b.x[s][1]) ^ __float_as_uint(b.y[s][1]);
    }
  }

  // --- The samples of a point, added ---
  __device__ __forceinline__ static Words words(const Flight& f, int set) {
    Words r;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      std::uint32_t w[4];
      halves(f.v[set][i], w);
#pragma unroll
      for (int k = 0; k < 4; ++k) r.w[4 * i + k] = w[k];
    }
    r.w[8] = f.flow[kKept == 4 ? set : 0][0];
    r.w[9] = f.flow[kKept == 4 ? set : 0][1];
    return r;
  }
  // a and b: two points of the quad. The lanes without the bit take the sum of a with their neighbour, the
  // others that of b.
  __device__ __forceinline__ Words both(const Words& a, const Words& b, int bit) const {
    const bool second = (lane & bit) != 0;
    Words r;
#pragma unroll
    for (int i = 0; i < kWords; ++i) {
      const std::uint32_t mine = second ? b.w[i] : a.w[i], theirs = second ? a.w[i] : b.w[i];
      r.w[i] = as_word(__hadd2(as_half2(mine), as_half2(__shfl_sync(0xffffffffU, theirs, lane ^ bit))));
    }
    return r;
  }
  __device__ __forceinline__ Words gather(const Flight& f) const {
    if constexpr (S::kQuads) {
      const Words a = both(words(f, 0), words(f, 1), 1), b = both(words(f, 2), words(f, 3), 1);
      return both(a, b, 2);
    } else {
      Words r = words(f, 0);
      const Words other[3] = {words(f, 1), words(f, 2), words(f, 3)};
#pragma unroll
      for (int i = 0; i < 8; ++i)
        r.w[i] = as_word(__hadd2(__hadd2(as_half2(r.w[i]), as_half2(other[0].w[i])),
                                 __hadd2(as_half2(other[1].w[i]), as_half2(other[2].w[i]))));
      return r;
    }
  }

  // --- Features of the block before ---
  // Eight features, then the mask and the instant, at the column of the lane; times 4 (or 16/15) per axis,
  // which the weights undo.
  struct Five {
    __half2 v[5];
  };
  struct Near {
    uint4 v[S::kAcross];
    std::uint32_t mask[S::kAcross];
  };
  // The texels in the order the interpolation wants: the nearest, then the other; or before, at, after.
  __device__ __forceinline__ Near read_features(int x, int y) const {
    Near n{};
    if constexpr (!S::kFirst) {
      const FlowTable& f = p.tables.flow[S::kTables - 1];
#pragma unroll
      for (int i = 0; i < S::kAcross; ++i) {
        const int c = S::kAcross == 3 ? x - 1 + i : ((x - 1) >> 1) + ((x & 1) == i ? 1 : 0);
        const unsigned at = texel(f, y, inside(c, f.width));
        n.v[i] = __ldg(static_cast<const uint4*>(p.tables.features) + at);
        n.mask[i] = __ldg(static_cast<const unsigned short*>(p.tables.mask) + at);
      }
    }
    return n;
  }
  __device__ __forceinline__ static Five mix(const Five& near, const Five& far) {
    Five r;
#pragma unroll
    for (int i = 0; i < 5; ++i) r.v[i] = __hfma2(__float2half2_rn(3.F), near.v[i], far.v[i]);
    return r;
  }
  __device__ __forceinline__ static Five mix(const Five& before, const Five& at, const Five& after) {
    Five r;
#pragma unroll
    for (int i = 0; i < 5; ++i)
      r.v[i] = __hfma2(__float2half2_rn(1.F / 30.F), __hadd2(before.v[i], after.v[i]), at.v[i]);
    return r;
  }
  __device__ __forceinline__ static Five across(const Near& n, std::uint32_t time) {
    if constexpr (S::kFirst) {
      return {as_half2(0U), as_half2(0U), as_half2(0U), as_half2(0U), as_half2(time)};
    } else {
      Five t[S::kAcross];
#pragma unroll
      for (int i = 0; i < S::kAcross; ++i)
        t[i] = {as_half2(n.v[i].x), as_half2(n.v[i].y), as_half2(n.v[i].z), as_half2(n.v[i].w),
                as_half2(n.mask[i] | time)};
      if constexpr (S::kAcross == 3)
        return mix(t[0], t[1], t[2]);
      else
        return mix(t[0], t[1]);
    }
  }
  // The rows of features around the row y: y − 1 to y + 1, or two from (y − 1) / 2 on; the last of them, and
  // whether it is a new one.
  __device__ __forceinline__ static constexpr int last_of(int y) {
    return S::kAcross == 3 ? y + 1 : (y + 1) >> 1;
  }
  __device__ __forceinline__ static constexpr bool moves(int y) { return S::kAcross == 3 || (y & 1) != 0; }

  // --- Rows ---
  // The point of the lane goes to its place in the next row of the ring; zeros outside the input.
  __device__ __forceinline__ void put(int& row, int y, int left, const Words& s, const Five& five) const {
#pragma unroll
    for (int m = 0; m < kMultipliers; ++m) taken[m].wait(row + 1 - S::kRing);
    const std::uint32_t at =
        ring + static_cast<std::uint32_t>(row % S::kRing * kRow) + place(own() >> 1, own() & 1, 0, 0);
    ptx::sts128(at, make_uint4(s.w[0], s.w[1], s.w[2], s.w[3]));
    ptx::sts128(at + 512, make_uint4(s.w[4], s.w[5], s.w[6], s.w[7]));
    ptx::sts128(at + 1024,
                make_uint4(as_word(five.v[0]), as_word(five.v[1]), as_word(five.v[2]), as_word(five.v[3])));
    ptx::sts128(at + 1536, make_uint4(s.w[8], s.w[9], as_word(five.v[4]), 0U));
    if ((left | y) < 0) {
      if (left + own() < 0 || y < 0)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          ptx::sts128(at + static_cast<std::uint32_t>(i * 512), make_uint4(0U, 0U, 0U, 0U));
      __syncwarp();
    }
    made.done();
    ++row;
  }

  // --- Descent ---
  // What the sampler takes along down a strip: what it interpolates the flows between, the rows of features
  // around the row of the input that comes next, those it has asked for, the fetches on their way.
  struct Way {
    Across spans[S::kTables];
    Lines lines;
    Asked asked;
    Corners corners;
    Five feature[S::kAcross];
    Near coming[S::kRows == 4 ? 2 : 1];
    Flight flight{};
  };
  // The row r of the batch b of a turn: its parity, which the compiler knows, and where its features come.
  __device__ __forceinline__ static constexpr int parity(int r, int b) { return (S::kRows == 4 ? r : b) & 1; }
  __device__ __forceinline__ static constexpr int coming_at(int r) { return S::kRows == 4 ? r >> 1 : 0; }

  // One batch before the turn `begin`.
  __device__ __forceinline__ void set_off(Way& way, int begin, int left, int mine, std::uint32_t time) const {
    if constexpr (S::kQuads) {
      ask(way.corners, left, begin * S::kTurn + 1);
    } else {
#pragma unroll
      for (int j = 0; j < S::kFlows; ++j) way.spans[j] = across(j, mine);
      const int k = S::kRows == 4 ? begin + 1 : begin, i = S::kRows == 4 ? 0 : 2;
      open(way.lines, way.spans, k, i);
#pragma unroll
      for (int n = 0; n < 4 / S::kSide; ++n) ask(way.asked, way.spans, k, i + n);
    }
    const int start = begin * S::kTurn * S::kRows;
#pragma unroll
    for (int i = 0; i < S::kAcross; ++i)
      way.feature[i] = across(read_features(mine, last_of(start - 1) - S::kAcross + 1 + i), time);
#pragma unroll
    for (int r = 0; r < S::kRows; ++r)
      if (moves(r & 1)) way.coming[r >> 1] = read_features(mine, last_of(start + r));
  }
  // The positions of the batch that leaves as the batch b of the turn t arrives.
  __device__ __forceinline__ void aim(Batch& batch, Way& way, int t, int b, int left, int mine) const {
    if constexpr (S::kQuads)
      aim(batch, way.corners, left, t * S::kTurn + b + 1);
    else if constexpr (S::kRows == 4)
      aim(batch, way.lines, way.spans, way.asked, t + 1, 0, mine);
    else
      aim(batch, way.lines, way.spans, way.asked, t + b, 2 - 2 * b, mine);
  }
  // The texels of the flows for the batch after that one.
  __device__ __forceinline__ void ask(Way& way, int t, int b, int left) const {
    if constexpr (S::kQuads)
      ask(way.corners, left, t * S::kTurn + b + 2);
    else
#pragma unroll
      for (int n = 0; n < 4 / S::kSide; ++n)
        ask(way.asked, way.spans, S::kRows == 4 ? t + 2 : t + 1, S::kRows == 4 ? n : 2 * b + n);
  }
  __device__ __forceinline__ void advance(Way& way, int r, int b, std::uint32_t time) const {
    if (!moves(parity(r, b))) return;
#pragma unroll
    for (int i = 0; i + 1 < S::kAcross; ++i) way.feature[i] = way.feature[i + 1];
    way.feature[S::kAcross - 1] = across(way.coming[coming_at(r)], time);
  }
  __device__ __forceinline__ static Five features_of(const Way& way, int odd) {
    if constexpr (S::kFirst)
      return way.feature[0];
    else if constexpr (S::kAcross == 3)
      return mix(way.feature[0], way.feature[1], way.feature[2]);
    else
      return odd != 0 ? mix(way.feature[0], way.feature[1]) : mix(way.feature[1], way.feature[0]);
  }

  // The rows of a segment, from the one above its first; `row`: how many the ring has seen. A turn of the
  // loop sees batches arrive and the next ones leave; the loop starts one batch early.
  __device__ __forceinline__ void descend(const Segment& segment, int& row, std::uint32_t time) const {
    const int left = 2 * kPitch * segment.strip - 1, mine = left + own();  // columns of the input
    const int first = 2 * segment.first - 1, end = 2 * segment.end;        // rows
    const int begin = S::kRows == 4   ? (first >> 2) - 1
                      : S::kTurn == 2 ? segment.first - 1
                                      : first - 1;  // turns
    Way way;
    set_off(way, begin, left, mine, time);

#pragma unroll 1
    for (int t = begin;; ++t) {
#pragma unroll
      for (int b = 0; b < S::kTurn; ++b) {
        // The rows y arrive, the rows `next` leave: their positions.
        const int y = (t * S::kTurn + b) * S::kRows, next = y + S::kRows;
        if constexpr (S::kRows == 1) advance(way, 0, b, time);
        Batch batch;
        aim(batch, way, t, b, left, mine);
        apart(y);

        // What was on its way. The samples of a point are added before the next batch leaves, in the
        // registers they came in; at full size, the rows go to the ring first.
        Words sum;
        if constexpr (S::kRows == 1) sum = gather(way.flight);
        const auto store = [&] {
#pragma unroll
          for (int r = 0; r < S::kRows; ++r) {
            if constexpr (S::kRows == 4) advance(way, r, b, time);
            if (y + r < first || y + r >= end) continue;
            put(row, y + r, left, S::kRows == 1 ? sum : words(way.flight, r), features_of(way, parity(r, b)));
          }
        };
        if constexpr (S::kRows == 4) store();
        // The way out is here, where nothing is on its way: the compiler would have everything arrive before.
        if (b + 1 == S::kTurn && next >= end) {
          if constexpr (S::kRows == 1) store();
          return;
        }

        if constexpr (S::kRows == 1) hold(batch, sum);
        leave(batch, way.flight);
        ask(way, t, b, left);
        if constexpr (S::kRows == 1) store();
#pragma unroll
        for (int r = 0; r < S::kRows; ++r)
          if (moves(parity(r, b + 1))) way.coming[coming_at(r)] = read_features(mine, last_of(next + r));
        apart(next);  // or the loads would leave at the top of the next turn, and wait for those before
      }
    }
  }
};

template <class S, Acc A>
struct Multiplier {
  const Params& p;
  const std::uint32_t ring, held;  // in shared memory: the rows of the group, the weights
  const int lane, rank;            // of the warp among those of its group
  Progress& made;
  Progress& taken;

  // The weights of a product: the row and the column of the tap, the sixteen inputs, the n8 tile.
  __host__ __device__ static constexpr int product(int dy, int dx, int k, int n) {
    return ((dy * 3 + dx) * 2 + k) * S::kTiles + n;
  }
  using Held = uint2[S::kHeld ? S::kProducts : 1];
  __device__ __forceinline__ uint2 weight(const Held& w, int dy, int dx, int k, int n) const {
    const int at = product(dy, dx, k, n);
    if constexpr (S::kHeld)
      return w[at];
    else
      return resident::lds64_words(held + static_cast<std::uint32_t>(at * 256));
  }

  // The outputs of a row: those of the even columns of the input and of the odd ones to their left; the odd
  // ones to their right, one place further.
  using Sums = Frag<A>[S::kTiles];
  struct Out {
    Sums own, after;
  };
  struct Parts {
    std::uint32_t even[2][4], odd[2][4];
  };
  // The next row of the ring, once it is there; its place is free again as soon as it is read.
  __device__ __forceinline__ void take(Parts& a, int& row) const {
    made.wait(row + 1);
    const std::uint32_t from = ring + static_cast<std::uint32_t>(row % S::kRing * kRow);
    // The strip starts one column to the left of its first output: its odd columns are the even ones of the
    // input.
    const std::uint32_t even = from + place(lane & 15, 1, lane >> 4, 0),
                        odd = from + place(lane & 15, 0, lane >> 4, 0);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      ptx::ldmatrix4(a.odd[k], odd + static_cast<std::uint32_t>(k * 1024));
      ptx::ldmatrix4(a.even[k], even + static_cast<std::uint32_t>(k * 1024));
    }
    skip(row, row + 1);
  }
  __device__ __forceinline__ void skip(int& row, int to) const {
    for (; row < to; ++row) taken.done();
  }
  // The products of a row of taps.
  template <int Dy>
  __device__ __forceinline__ void add(Out& o, const Parts& a, const Held& w) const {
    const auto tap = [&](Sums& sum, const std::uint32_t (&in)[2][4], int dx) {
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int n = 0; n < S::kTiles; ++n) {
          const uint2 b = weight(w, Dy, dx, k, n);
          sum[n].mma(in[k], b.x, b.y);
        }
#pragma unroll
      for (int n = 0; n < S::kTiles; ++n) sum[n].promote();
    };
    tap(o.own, a.even, 1);
    tap(o.after, a.odd, 2);
    tap(o.own, a.odd, 0);
  }
  __device__ __forceinline__ void store(const Out& o, int x0, int y) const {
    __half2 v[2][S::kTiles];
#pragma unroll
    for (int n = 0; n < S::kTiles; ++n) {
      const auto a = from_lane(sums(o.after[n], 0), (lane + 4) & 31),
                 b = from_lane(sums(o.after[n], 1), (lane + 4) & 31);
      v[0][n] = rectified(sums(o.own[n], 0), lane < 28 ? a : b, p.slope);
      v[1][n] = rectified(sums(o.own[n], 1), b, p.slope);
    }
    const int x = x0 + (lane >> 2);
    char* const to =
        p.out +
        static_cast<unsigned long>(static_cast<unsigned>(y * p.ow + x)) * static_cast<unsigned>(p.pixel) +
        (blockIdx.y * S::kTiles * 8 + static_cast<unsigned>((lane & 3) * 4)) * 2;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (x + 8 * h >= p.ow || (h == 1 && lane >= 28)) continue;
#pragma unroll
      for (int n = 0; n < S::kTiles; n += 2)
        *reinterpret_cast<uint2*>(to + h * 8 * p.pixel + n * 16) =
            make_uint2(as_word(v[h][n]), as_word(v[h][n + 1]));
    }
  }

  // The outputs of a segment whose rows start at `row` of the ring's count: one in two, three rows each.
  __device__ __forceinline__ void descend(const Segment& s, int& row, const Held& w,
                                          const float2 (&bias)[S::kTiles]) const {
    const int start = row, outputs = s.end - s.first;
#pragma unroll 1
    for (int y = rank; y < outputs; y += kMultipliers) {
      skip(row, start + 2 * y);
      Out o;
#pragma unroll
      for (int n = 0; n < S::kTiles; ++n) {
        begin(o.own[n], bias[n]);
        o.after[n].clear();
      }
      Parts a;
      take(a, row);
      add<0>(o, a, w);
      take(a, row);
      add<1>(o, a, w);
      take(a, row);
      add<2>(o, a, w);
      store(o, kPitch * s.strip, s.first + y);
    }
    skip(row, start + 2 * outputs + 1);
  }
};

// --- Entry ---

// blockIdx.y: the slice of Cout outputs. Throws: with what p.dead holds to throw away.
template <int D, int Last, int Cout, Acc A, bool Throws>
__global__ void __launch_bounds__(kThreads, 1) glue(const Params p) {
  using S = Shape<D, Last, Cout>;
  const uint4* const weights = p.w + blockIdx.y * (S::kWeights / 16);
  extern __shared__ __align__(128) unsigned char raw[];
  if constexpr (Throws) discard(p.dead);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int group = warp % kGroups, rank = warp / kGroups - 1;  // −1: the sampler
  const std::uint32_t base = ptx::smem_u32(raw),
                      ring = base + static_cast<std::uint32_t>(group * S::kRing * kRow);
  const std::uint32_t counts = base + S::kCounts + static_cast<std::uint32_t>(group * 16);
  if (tid < kGroups)
    ptx::sts128(base + S::kCounts + static_cast<std::uint32_t>(tid * 16), make_uint4(0U, 0U, 0U, 0U));
  if constexpr (!S::kHeld) {
#pragma unroll 1
    for (int i = tid; i < S::kWeights / 16; i += kThreads)
      ptx::sts128(base + S::kHeldAt + static_cast<std::uint32_t>(i * 16), __ldg(weights + i));
  }
  __syncthreads();
  Progress made{counts}, taken[kMultipliers] = {Progress{counts + 4}, Progress{counts + 8}};
  Progress mine{counts + 4 + static_cast<std::uint32_t>(max(rank, 0) * 4)};

  // In a part, the rows of every strip, or of every four strips abreast, one after the other, shared between
  // the groups of the launch, or between its blocks.
  constexpr unsigned kWide = S::kAbreast ? kGroups : 1, kSharers = kGroups / kWide;
  const unsigned rows = static_cast<unsigned>(p.oh),
                 strips = static_cast<unsigned>((p.ow + kPitch - 1) / kPitch);
  const unsigned columns = (strips + kWide - 1) / kWide, sharers = gridDim.x * kSharers;
  const unsigned at = blockIdx.x * kSharers + static_cast<unsigned>(group) % kSharers;
  const auto segments = [&](const auto& each) {
    const unsigned parts = static_cast<unsigned>(p.walk.parts);
    int row = 0;
#pragma unroll 1
    for (unsigned k = 0; k < parts; ++k) {
      const unsigned part = p.walk.back ? parts - 1U - k : k;
      const unsigned left = part * columns / parts, all = rows * ((part + 1U) * columns / parts - left);
      const unsigned to = left * rows + (at + 1U) * all / sharers;
#pragma unroll 1
      for (unsigned u = left * rows + at * all / sharers; u < to;) {
        const unsigned column = u / rows, first = u - column * rows, count = umin(rows - first, to - u);
        const unsigned strip = column * kWide + static_cast<unsigned>(group) % kWide;
        if (strip < strips)
          each(Segment{static_cast<int>(strip), static_cast<int>(first), static_cast<int>(first + count)},
               row);
        u += count;
      }
    }
  };

  if (rank < 0) {
    const Sampler<S> sampler{p, ring, lane, made, taken};
    const std::uint32_t time = static_cast<std::uint32_t>(__half_as_ushort(*p.time)) << 16U;
    segments([&](const Segment& s, int& row) { sampler.descend(s, row, time); });
  } else {
    using M = Multiplier<S, A>;
    typename M::Held w;
    if constexpr (S::kHeld) {
#pragma unroll
      for (int i = 0; i < S::kProducts; i += 2) {
        const uint4 v = __ldg(weights + i * 16 + lane);
        w[i] = make_uint2(v.x, v.y);
        w[i + 1] = make_uint2(v.z, v.w);
      }
    }
    float2 bias[S::kTiles];
#pragma unroll
    for (int n = 0; n < S::kTiles; ++n)
      bias[n] = __ldg(reinterpret_cast<const float2*>(p.bias + blockIdx.y * Cout + (n >> 1) * 16 +
                                                      (lane & 3) * 4 + (n & 1) * 2));
    const M multiplier{p,    ring, base + S::kHeldAt + static_cast<std::uint32_t>(lane * 8), lane, rank,
                       made, mine};
    segments([&](const Segment& s, int& row) { multiplier.descend(s, row, w, bias); });
  }
}

}  // namespace kirari::gpu::cuda::rife::assembly
