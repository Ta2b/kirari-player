// The window attention of GMFlow's transformer, from the RTX 30 on (docs/engines.md): softmax(q · kᵀ) · v,
// the merge, the LayerNorm and the residual, on the regions of nets/gmflow/windows.h.
//
// One block per SM. Each warp keeps 32 queries and their sums in its registers, and the keys and the values
// come to it, tile after tile, through shared memory. Everything overlaps, for the tensor cores never to
// wait: the softmax of a tile is done between the products of the next one, the end of a pass during those of
// the merge, and the tiles turn without stopping a warp (nets/gmflow/attention_order.h).
//
// The operands of a product are read one tick ahead, a tick being the products between two readings: a warp
// issues its instructions in order, and a product that waited for its operands would hold the others back.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/turns.cuh"
#include "gpu/nvidia/nets/gmflow/attention_order.h"
#include "gpu/nvidia/nets/gmflow/attention_sums.cuh"
#include "gpu/nvidia/nets/gmflow/block.cuh"
#include "gpu/nvidia/nets/gmflow/windows.h"

namespace kirari::gpu::cuda::gmflow {

struct AttentionParams {
  const uint4* q;      // of the wave, [tile][32 rows by 8 channels: a fragment][32 lanes]
  const uint4 *k, *v;  // [tile][32][128] FP16
  const uint4* x;      // the residual, unless the kernel has none; [image][token][128] FP16, as out
  uint4* out;
  const int* order;  // Cut::order, from the first tile of the wave
  const Block* blocks;
  const Job* jobs;
  const Step* steps;
  const uint4* weights;  // the merge [16 n8 tiles by twos][8 k16 tiles][32 lanes], then the norm
  Handover left;
  int tiles;   // of an image, in the wave
  int tokens;  // of an image
  float epsilon;
  std::uint32_t zero = 0;  // see pin()
};

// --- Shared memory ---

// The keys, then the values: of each region of a pass, the tiles of an even and of an odd step.
inline constexpr std::uint32_t kPlaces = 2 * kStreams, kMerge = 2 * kPlaces * kTileBytes,
                               kNorm = kMerge + 128 * 256, kTurnsAt = kNorm + kNormBytes,
                               kAttentionBytes = kTurnsAt + 16;

// For the RTX 50, ptxas reads the values of a whole tile at once, and spills, unless they are pinned.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
inline constexpr bool kPinValues = true;
#else
inline constexpr bool kPinValues = false;
#endif

__device__ __forceinline__ std::uint32_t place_of(Tiles tiles, int stream, int step) {
  return (static_cast<std::uint32_t>(tiles) * kPlaces + static_cast<std::uint32_t>(2 * stream + (step & 1))) *
         kTileBytes;
}

// --- Rows after the merge ---

using Rows = std::uint32_t[16][2];  // 16 rows × 128 channels, as the products leave them

// The norm of two of them, in parts to lay between products.
class RowNorm {
 public:
  __device__ __forceinline__ void clear() {
    rows_[0].clear();
    rows_[1].clear();
  }
  __device__ __forceinline__ void add(const Rows& v, int quarter, std::uint32_t pinned) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int n = 4 * quarter; n < 4 * quarter + 4; ++n) rows_[r].add(ptx::unpack_half2(v[n][r] ^ pinned));
  }
  // The rows are sums that were never divided by their weights, `total`: their epsilon follows.
  __device__ __forceinline__ void close(__half2 total, float epsilon) {
    const float2 totals = __half22float2(total);
    of_[0] = rows_[0].moments(epsilon * totals.x * totals.x);
    of_[1] = rows_[1].moments(epsilon * totals.y * totals.y);
  }
  // Sixteen bytes of the row r, with the residual.
  __device__ __forceinline__ uint4 out(const Rows& v, int r, int c, uint4 residual, std::uint32_t scale,
                                       std::uint32_t pinned) const {
    return normalized([&](int n) { return ptx::unpack_half2(v[n][r] ^ pinned); }, of_[r], scale ^ pinned, c,
                      residual);
  }
  // Once everything is added.
  __device__ __forceinline__ std::uint32_t added() const { return __float_as_uint(rows_[1].squares); }

 private:
  Statistics rows_[2];
  Moments of_[2];
};

// --- A warp ---

template <bool kResidual>
class AttentionWarp {
 public:
  __device__ __forceinline__ AttentionWarp(const AttentionParams& p, std::uint32_t shared)
      : p_(p), shared_(shared), turns_(shared + kTurnsAt) {}

  // The tiles of the first two steps, the weights and the queries. The keys are there at the end.
  __device__ __forceinline__ void begin(int first) {
    const Step s0 = step_at(first), s1 = step_at(first + 1);
    ask(Tiles::kKeys, first, s0);
    ask(Tiles::kKeys, first + 1, s1);
    ask(Tiles::kValues, first, s0);
    ask(Tiles::kValues, first + 1, s1);
#pragma unroll
    for (unsigned i = 0; i < 9; ++i)
      if (const unsigned at = threadIdx.x + kThreads * i; at < (kTurnsAt - kMerge) / 16)
        ptx::cp_async16(shared_ + kMerge + at * 16, p_.weights + at, true);
    ptx::cp_async_commit();
    if (threadIdx.x == 0) ptx::sts128(shared_ + kTurnsAt, make_uint4(0, 0, 0, 0));
    mine_ = seat_in(s0.job);
#pragma unroll
    for (int i = 0; i < 16; ++i) a_.load(p_.q, mine_.query, i, 0U);
    ptx::cp_async_wait<3>();
    barrier();
  }

  // --- What nets/gmflow/attention_order.h asks ---

  __device__ __forceinline__ Step step_at(int i) const {
    const int4 v = __ldg(reinterpret_cast<const int4*>(p_.steps + i));  // Step, word by word
    return {{v.x, v.y}, v.z, v.w};
  }
  __device__ __forceinline__ Span span(int first) const { return {first + mine_.steps, first + mine_.all}; }

  __device__ __forceinline__ void turn(Tiles tiles, int step, const Step& s) {
    turns_.wait();
    ask(tiles, step, s);
    ptx::cp_async_wait<1>();
    turns_.done();
  }

  // The operands of the first products with a tile.
  __device__ __forceinline__ void fetch_keys(int step) { read_keys(tile_at(Tiles::kKeys, step), 0); }
  __device__ __forceinline__ void fetch_values(int step) { read_values(tile_at(Tiles::kValues, step), 0); }

  // last: once the tile is read, what comes next; it reads the operands of the products that follow.
  template <typename Last>
  __device__ __forceinline__ void compare(int step, const Last& last) {
    multiply_keys(s_, step, [](int) {}, [] {}, last);
  }
  // The same for the tile that follows, and the softmax of this one in the meantime.
  template <typename Middle, typename Last>
  __device__ __forceinline__ void compare_and_weigh(int step, const Middle& middle, const Last& last) {
    Softmax softmax;
    multiply_keys(next_, step, [&](int c) { softmax.part(c, a_, s_); }, middle, last);
  }
  // The softmax of the last tile.
  __device__ __forceinline__ void weigh() {
    if (mine_.last < kTile) s_.hide(mine_.last);
    Softmax softmax;
#pragma unroll
    for (int i = 0; i < Softmax::kParts; ++i) softmax.part(i, a_, s_);
  }
  __device__ __forceinline__ void keep() { s_ = next_; }
  __device__ __forceinline__ void clear() { a_.clear(); }

  template <typename Last>
  __device__ __forceinline__ void gather(int step, const Last& last) {
    const std::uint32_t values = tile_at(Tiles::kValues, step);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const Operands now = ready_;
      if (c < 7)
        read_values(values ^ (kPinValues && c >= 2 ? pin(a_.o[1][2 * (c - 2) + 1][1], p_.zero) : 0U), c + 1);
      else
        last();
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int m = 0; m < 2; ++m)
            multiply(a_.o[m][2 * c + j], s_.of[m], k, now.of[j][2 * k], now.of[j][2 * k + 1]);
    }
  }

  // The end of a pass: the rows of its queries, or the sums of an SM that does not have all their keys. Then
  // the queries of the next pass, if there is one. refill: a turn that comes early in it.
  template <typename Refill>
  __device__ __forceinline__ bool finish(int end, const Refill& refill) {
    const Block block = p_.blocks[blockIdx.x];
    const int job = step_at(end - 1).job;
    const Seat done = seat_in(job);
    const bool gives = block.gives != 0 && end - done.all == block.first, last = end == block.last;
    mine_ = last ? Seat{} : seat_in(job + 1);
    if (done.query >= 0 && !gives) {
      if (last)
        for (int sm = block.take; sm < block.take + block.takes; ++sm) a_.take(p_.left, sm);
      write(done.query, refill);
    } else {
      refill();
      if (done.query >= 0) a_.give(p_.left);
#pragma unroll
      for (int i = 0; i < 16; ++i)
        a_.load(p_.q, mine_.query, i, pin(static_cast<std::uint32_t>(job), p_.zero));
    }
    return !last;
  }

 private:
  struct Operands {
    std::uint32_t of[2][4];  // the B fragments of eight products
  };

  __device__ __forceinline__ Seat seat_in(int job) const {
    const auto* const at = reinterpret_cast<const int4*>(p_.jobs + job);  // Job, word by word
    const int4 v = __ldg(at), w = __ldg(at + 1);
    return seat({{v.x, v.y}, v.z, v.w, w.x, w.y, w.z}, static_cast<int>(threadIdx.x / 32));
  }

  // The tiles of a step, in the background. Two rows for an instruction: whole lines.
  __device__ __forceinline__ void ask(Tiles tiles, int step, const Step& s) const {
    const uint4* const from = tiles == Tiles::kKeys ? p_.k : p_.v;
#pragma unroll
    for (int stream = 0; stream < kStreams; ++stream) {
      const int tile = s.keys[stream];
      if (tile < 0) continue;
      const std::uint32_t to = shared_ + place_of(tiles, stream, step);
#pragma unroll
      for (unsigned half = 0; half < 2; ++half) {
        const unsigned at = threadIdx.x + kThreads * half;
        ptx::cp_async16(swizzled(to + at / 16 * 256, at / 16, at % 16),
                        from + static_cast<std::int64_t>(tile) * (kTileBytes / 16) + at, true);
      }
    }
    ptx::cp_async_commit();
  }

  // --- Products ---

  __device__ __forceinline__ std::uint32_t tile_at(Tiles tiles, int step) const {
    const unsigned lane = threadIdx.x & 31, row = tiles == Tiles::kKeys ? (lane & 7) + (lane >> 4) * 8 : lane,
                   chunk = tiles == Tiles::kKeys ? lane >> 3 & 1 : 0;
    return swizzled(shared_ + place_of(tiles, mine_.stream, step) + row * 256, row, chunk);
  }
  // Sixteen channels of 32 keys.
  __device__ __forceinline__ void read_keys(std::uint32_t keys, int c) {
#pragma unroll
    for (int j = 0; j < 2; ++j)
      ptx::ldmatrix4(ready_.of[j], keys ^ static_cast<std::uint32_t>(j << 12 | 2 * c << 4));
  }
  // Sixteen channels of 32 values, transposed.
  __device__ __forceinline__ void read_values(std::uint32_t values, int c) {
#pragma unroll
    for (int j = 0; j < 2; ++j)
      ptx::ldmatrix4_trans(ready_.of[j], values ^ static_cast<std::uint32_t>((2 * c + j) << 4));
  }

  // to = q · kᵀ. between(c): before the products of the tick c; middle: after half of them.
  template <typename Between, typename Middle, typename Last>
  __device__ __forceinline__ void multiply_keys(Scores& to, int step, const Between& between,
                                                const Middle& middle, const Last& last) {
    const std::uint32_t keys = tile_at(Tiles::kKeys, step);
    to.clear();
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const Operands now = ready_;
      if (c < 7)
        read_keys(keys, c + 1);
      else
        last();
      between(c);
#pragma unroll
      for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int m = 0; m < 2; ++m)
          ptx::mma_f16(to.of[m][n], a_.q[m][c], now.of[n / 2][n % 2 * 2], now.of[n / 2][n % 2 * 2 + 1]);
      if (c == 3) middle();
    }
  }

  // The merge of 16 rows: 32 ticks, each of 16 inputs by 32 outputs. between(i, pinned): before the products
  // of the tick i, what is pinned comes at most three ticks early.
  template <typename Between, typename Middle>
  __device__ __forceinline__ void merge(Rows& to, int m, const Between& between, const Middle& middle) {
    const std::uint32_t weights = shared_ + kMerge + (threadIdx.x & 31) * 16;
    uint4 ready[2];
    const auto read = [&](int i, std::uint32_t pinned) {
#pragma unroll
      for (int j = 0; j < 2; ++j)
        ready[j] =
            ptx::lds128((weights ^ pinned) + static_cast<std::uint32_t>(8 * (i % 4 * 2 + j) + i / 4) * 512);
    };
#pragma unroll
    for (int n = 0; n < 16; ++n) to[n][0] = to[n][1] = 0;
    read(0, 0U);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const uint4 now[2] = {ready[0], ready[1]};
      const std::uint32_t pinned = pin(i >= 2 ? to[(i + 2) % 4 * 4 + 3][1] : now[1].w, p_.zero);
      if (i < 31) read(i + 1, pinned);
      between(i, pinned);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        multiply(to[i % 4 * 4 + 2 * j], a_.o[m], i / 4, now[j].x, now[j].y);
        multiply(to[i % 4 * 4 + 2 * j + 1], a_.o[m], i / 4, now[j].z, now[j].w);
      }
      if (i == 7) middle();
    }
  }

  // The rows of the queries of a tile. The norm of the first half goes between the products of the second
  // one, with the queries of the next pass, which replace those that are over.
  template <typename Refill>
  __device__ __forceinline__ void write(int tile, const Refill& refill) {
    const unsigned lane = threadIdx.x & 31;
    const int image = tile / p_.tiles;
    const int* const order = p_.order + (tile - image * p_.tiles) * kTile + lane / 4;
    const int token[4] = {__ldg(order), __ldg(order + 8), __ldg(order + 16), __ldg(order + 24)};
    const auto at = [&](int row, int c, std::uint32_t pinned) {
      const int of = token[row] < 0 ? ~token[row] : token[row];
      return (static_cast<std::int64_t>(image) * p_.tokens + of) * 16 + ((lane & 3) ^ pinned) + 4 * c;
    };
    const auto residual = [&](int row, int c, std::uint32_t pinned) {
      return kResidual ? __ldg(p_.x + at(row, c, pinned)) : make_uint4(0, 0, 0, 0);
    };
    const std::uint32_t scale = shared_ + kNorm + (lane & 3) * 64;
    const auto put = [&](int row, int c, uint4 y, std::uint32_t pinned) {
      if (token[row] >= 0) p_.out[at(row, c, pinned)] = y;
    };
    Rows v0, v1;
    RowNorm norm;
    norm.clear();
    uint4 x[8];
    merge(v0, 0, [](int, std::uint32_t) {}, refill);
    merge(
        v1, 1,
        [&](int i, std::uint32_t pinned) {
          if (i < 8) x[i] = residual(i / 4, i % 4, pinned);
          if (i < 4) norm.add(v0, i, pinned);
          if (i == 5) norm.close(a_.total[0], p_.epsilon);
          if (i >= 8 && i < 24 && i % 2 == 0) {
            const int c = i / 2 - 4;
            put(c / 4, c % 4, norm.out(v0, c / 4, c % 4, x[c], scale, pinned), pinned);
            x[c] = residual(2 + c / 4, c % 4, pinned);
            a_.load(p_.q, mine_.query, c, pinned);
          }
        },
        [] {});
#pragma unroll
    for (int i = 8; i < 16; ++i) a_.load(p_.q, mine_.query, i, pin(v1[15][1], p_.zero));
    norm.clear();
#pragma unroll
    for (int i = 0; i < 4; ++i) norm.add(v1, i, pin(norm.added(), p_.zero));
    norm.close(a_.total[1], p_.epsilon);
    std::uint32_t pinned = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint4 y = norm.out(v1, i / 4, i % 4, x[i], scale, pinned);
      pinned = pin(y.w, p_.zero);
      put(2 + i / 4, i % 4, y, pinned);
    }
  }

  const AttentionParams& p_;
  std::uint32_t shared_;
  Turns<kThreads> turns_;
  Seat mine_;
  Queries a_;
  Scores s_, next_;  // of a tile, of the one that follows
  Operands ready_;   // of the next tick
};

// --- The block ---

template <bool kResidual>
static __global__ void __launch_bounds__(kThreads, 1) attend(AttentionParams p) {
  extern __shared__ unsigned char memory[];
  AttentionWarp<kResidual> warp(p, ptx::smem_u32(memory));
  const int first = p.blocks[blockIdx.x].first;
  warp.begin(first);
  attend_in_order(warp, first);
}

}  // namespace kirari::gpu::cuda::gmflow
