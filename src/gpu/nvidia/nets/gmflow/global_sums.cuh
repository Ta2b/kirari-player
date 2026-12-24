// GMFlow's global matching and the propagation of its flow, from the RTX 30 on (docs/cuda-kernels.md): each
// token against all those of the other image, or of its own, and the mean of their places, or of their flows,
// weighted by the softmax of the scores. Reference: GMFlow (arXiv 2111.13680).
//
// One block per SM. A warp keeps 32 queries and their sums in its registers, and the keys of the image come
// to the eight of them, a tile after the other, through shared memory. The products are those of 8-bit
// numbers (nets/gmflow/global_tokens.cuh), sixteen keys at a time; the exponentials and the sums of these go
// among the products by the next ones.
//
// The exponentials are taken from a fixed reference, without looking for the largest score of the row: a
// float spans 254 powers of two, twice what the largest scores of the rows do. A row that would leave them
// keeps the flow it had.
#pragma once

#include <cstdint>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/turns.cuh"
#include "gpu/nvidia/nets/gmflow/attention_sums.cuh"
#include "gpu/nvidia/nets/gmflow/block.cuh"
#include "gpu/nvidia/nets/gmflow/global_tokens.cuh"
#include "gpu/nvidia/nets/gmflow/windows.h"

namespace kirari::gpu::cuda::gmflow {

struct GlobalParams {
  const uint4 *q, *k;   // [2][tile], packed (nets/gmflow/global_tokens.cuh)
  const float2* flow;   // of a propagation, [2][token]
  float2* out;          // [2][token]
  const Block* blocks;  // first and last: parts
  const Part* parts;    // pass: eight tiles of queries, an image after the other; steps: tiles of keys
  Handover left;
  int tiles, count, width;  // the tiles of an image, its tokens, those of its rows
  std::uint32_t zero;       // null, see pin()
};

// --- Keys ---

// The tiles of keys of a block, in a ring of six places: while one is read, the one that comes four later
// takes the place of the one that went two before.
template <bool kMatches>
class KeyRing {
  static constexpr std::uint32_t kPlaces = 6, kKeys = kTile * 128, kPairs = kKeyTileBytes - kKeys;
  static constexpr std::uint32_t kPairsAt = kPlaces * kKeys;
  static_assert(kPairs * 8 == kKeys);

 public:
  static constexpr std::uint32_t kBytes = kPlaces * (kKeys + kPairs);

  __device__ __forceinline__ KeyRing(const GlobalParams& p, const Block& block, std::uint32_t shared)
      : p_(p),
        shared_(shared),
        place_(shared),
        to_(shared),
        next_(block.first),
        last_(block.last),
        passes_((p.tiles + kWarps - 1) / kWarps) {
    enter();
  }

  // The first tiles; two of them are there after the barrier that follows.
  __device__ __forceinline__ void begin() {
#pragma unroll
    for (int i = 0; i < 4; ++i) ask();
    ptx::cp_async_wait<2>();
  }
  // Once while a tile is read: the one that comes two later is there, then another is asked for.
  __device__ __forceinline__ void refill(Turns<kThreads>& turns) {
    turns.wait();
    ptx::cp_async_wait<1>();
    turns.done();
    ask();
  }
  // The tile that is read, and the next one.
  __device__ __forceinline__ std::uint32_t keys() const { return place_; }
  __device__ __forceinline__ std::uint32_t next_keys() const { return after(place_); }
  // By two keys, 16 bytes each: the scales and what is added to the scores, then the values.
  __device__ __forceinline__ std::uint32_t pairs() const { return pairs(place_); }
  static constexpr std::uint32_t kValuesAt = kTile * 8;

  __device__ __forceinline__ void advance() { place_ = after(place_); }

 private:
  __device__ __forceinline__ std::uint32_t after(std::uint32_t place) const {
    return place == shared_ + (kPlaces - 1) * kKeys ? shared_ : place + kKeys;
  }
  __device__ __forceinline__ std::uint32_t pairs(std::uint32_t place) const {
    return shared_ + kPairsAt + (place - shared_) / 8;
  }
  __device__ __forceinline__ void enter() {
    if (next_ == last_) return;
    const int4 v = __ldg(reinterpret_cast<const int4*>(p_.parts + next_));  // Part, word by word
    image_ = v.x / passes_ ^ (kMatches ? 1 : 0);
    step_ = v.y;
    end_ = v.z;
  }
  __device__ __forceinline__ void ask() {
    if (next_ < last_) {
      const uint4* const from =
          p_.k + static_cast<std::int64_t>(image_ * p_.tiles + step_) * (kKeyTileBytes / 16);
      const unsigned mine = threadIdx.x, row = mine % 32;
      ptx::cp_async16(swizzled(to_ + row * 128, row, mine / 32), from + mine, true);
      if (mine < kPairs / 16) ptx::cp_async16(pairs(to_) + mine * 16, from + kPackedScales + mine, true);
      if (++step_ == end_) {
        ++next_;
        enter();
      }
    }
    ptx::cp_async_commit();
    to_ = after(to_);
  }

  const GlobalParams& p_;
  std::uint32_t shared_, place_, to_;  // of the ring, of the tile that is read, of the next one asked for
  int next_, last_, passes_;           // the part of the next one, the end of the block; of an image
  int image_ = 0, step_ = 0, end_ = 0;
};

// --- Sums ---

// Of the four rows of a lane, over the keys of the lane: the weights, then those of the values.
struct RowSums {
  PerRow total, x, y;

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int r = 0; r < 2; ++r) total[m][r] = x[m][r] = y[m][r] = 0.F;
  }
  __device__ __forceinline__ void give(const Handover& left) const {
    uint4* const to = left.of(static_cast<int>(blockIdx.x));
    const auto four = [](const PerRow& v) {
      return make_uint4(__float_as_uint(v[0][0]), __float_as_uint(v[0][1]), __float_as_uint(v[1][0]),
                        __float_as_uint(v[1][1]));
    };
    to[0] = four(total);
    to[32] = four(x);
    to[2 * 32] = four(y);
    left.announce();
  }
  // Adds those of another SM.
  __device__ __forceinline__ void take(const Handover& left, int sm) {
    left.await(sm);
    const uint4* const from = left.of(sm);
    const auto add = [](PerRow& to, uint4 v) {
      to[0][0] += __uint_as_float(v.x);
      to[0][1] += __uint_as_float(v.y);
      to[1][0] += __uint_as_float(v.z);
      to[1][1] += __uint_as_float(v.w);
    };
    add(total, from[0]);
    add(x, from[32]);
    add(y, from[2 * 32]);
    left.taken(sm);
  }
};

// The softmax of 32 queries by sixteen keys, once their products are done, in three steps.
struct Sixteen {
  Products products;
  uint4 scales[2], values[2];  // for each eight keys, two of the lane: [2 scales, 2 offsets], [x, y][2]

  // The scores, but for the scale of the queries.
  __device__ __forceinline__ void score() {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const float a = __uint_as_float(scales[n].x), b = __uint_as_float(scales[n].y);
      const float a0 = a * -12582912.F, b0 = b * -12582912.F;  // what cancels 1.5 · 2^23
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          w_[m][r][2 * n] = fmaf(__uint_as_float(products.of[m][n][2 * r]), a, a0);
          w_[m][r][2 * n + 1] = fmaf(__uint_as_float(products.of[m][n][2 * r + 1]), b, b0);
        }
    }
  }
  __device__ __forceinline__ void weigh(const PerRow& scale) {
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          w_[m][r][2 * n] = ptx::exp2_fast(fmaf(w_[m][r][2 * n], scale[m][r], __uint_as_float(scales[n].z)));
          w_[m][r][2 * n + 1] =
              ptx::exp2_fast(fmaf(w_[m][r][2 * n + 1], scale[m][r], __uint_as_float(scales[n].w)));
        }
  }
  __device__ __forceinline__ void sum(RowSums& to) const {
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float (&w)[4] = w_[m][r];
        to.total[m][r] += (w[0] + w[1]) + (w[2] + w[3]);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const uint4 v = values[n];
          to.x[m][r] =
              fmaf(w[2 * n], __uint_as_float(v.x), fmaf(w[2 * n + 1], __uint_as_float(v.z), to.x[m][r]));
          to.y[m][r] =
              fmaf(w[2 * n], __uint_as_float(v.y), fmaf(w[2 * n + 1], __uint_as_float(v.w), to.y[m][r]));
        }
      }
  }

 private:
  float w_[2][2][4];  // the scores, then the weights
};

// --- A warp ---

template <bool kMatches>
class GlobalWarp {
  using Ring = KeyRing<kMatches>;

 public:
  __device__ __forceinline__ GlobalWarp(const GlobalParams& p, const Block& block, std::uint32_t shared)
      : p_(p), block_(block), turns_(shared + Ring::kBytes), ring_(p, block, shared) {}

  // The first keys and the first queries.
  __device__ __forceinline__ void begin(std::uint32_t shared) {
    ring_.begin();
    if (threadIdx.x == 0) ptx::sts128(shared + Ring::kBytes, make_uint4(0, 0, 0, 0));
    load(block_.first);
    barrier();
    read(ring_.keys(), 0);
  }

  // The part i of the launch.
  __device__ __forceinline__ void pass(int i) {
    const Part part = part_at(i);
    const int query = query_;
    a_ = next_;
    load(min(i + 1, block_.last - 1));
    sums_.clear();
    Sixteen last;
    tile<true>(last);
    for (int step = part.from + 1; step < part.to; ++step) tile<false>(last);
    last.score();
    last.weigh(a_.scale);
    last.sum(sums_);
    if (block_.gives != 0 && i == block_.first) {
      sums_.give(p_.left);
      return;
    }
    if (i + 1 == block_.last)
      for (int sm = block_.take; sm < block_.take + block_.takes; ++sm) sums_.take(p_.left, sm);
    close(query);
  }

 private:
  struct Operands {
    std::uint32_t of[4];  // the B fragments of four products: sixteen keys, 32 channels
  };

  __device__ __forceinline__ Part part_at(int i) const {
    const int4 v = __ldg(reinterpret_cast<const int4*>(p_.parts + i));
    return {v.x, v.y, v.z};
  }
  // The queries of this warp in the part i, for the next pass.
  __device__ __forceinline__ void load(int i) {
    const int passes = (p_.tiles + kWarps - 1) / kWarps, pass = part_at(i).pass, image = pass / passes;
    const int tile = (pass - image * passes) * kWarps + static_cast<int>(threadIdx.x / 32);
    query_ = tile < p_.tiles ? image * p_.tiles + tile : -1;
    next_.load(p_.q, query_, threadIdx.x & 31);
  }
  __device__ __forceinline__ void read(std::uint32_t keys, int tick) {
    const unsigned lane = threadIdx.x & 31, row = (lane & 7) + (lane >> 4) * 8;
    ptx::ldmatrix4(ready_.of, swizzled(keys + row * 128, row, lane >> 3 & 1) ^
                                  static_cast<std::uint32_t>(tick / 4 << 11 | 2 * (tick % 4) << 4));
  }

  // The products by a tile of keys, in eight ticks. Among them, the sums of the sixteen keys before: the last
  // ones of the tile before (none for the first tile of a pass), then the first ones of this one.
  template <bool kFirst>
  __device__ __forceinline__ void tile(Sixteen& last) {
    std::uint32_t before = 0U, latest = 0U;  // out of the products of the two ticks before
    const std::uint32_t keys = ring_.keys(), next = ring_.next_keys();
    const std::uint32_t pairs = ring_.pairs() + (threadIdx.x & 3) * 16;
    Sixteen now;
#pragma unroll
    for (int tick = 0; tick < 8; ++tick) {
      const int half = tick / 4, c = tick % 4;
      const Operands b = ready_;
      if (c == 0) {
        if (half == 1) last = now;
        now.products.clear();
      }
      read((tick < 7 ? keys : next) ^ pin(before, p_.zero), (tick + 1) % 8);
      if (c == 1 || c == 2) {
        const std::uint32_t from =
            (pairs + static_cast<std::uint32_t>(half) * 128 + (c == 2 ? Ring::kValuesAt : 0U)) ^
            pin(before, p_.zero);
        uint4(&to)[2] = c == 1 ? now.scales : now.values;
        to[0] = ptx::lds128(from);
        to[1] = ptx::lds128(from + 64);
      }
      if (!kFirst || half == 1) {
        if (c == 1) last.score();
        if (c == 2) last.weigh(a_.scale);
        if (c == 3) last.sum(sums_);
      }
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 2; ++n)
          ptx::mma_s8(now.products.of[m][n], a_.q[m][c], b.of[2 * n], b.of[2 * n + 1]);
      before = latest;
      latest = now.products.of[1][1][3];
      if (tick == 4) ring_.refill(turns_);
    }
    last = now;
    ring_.advance();
  }

  // The means, each by one of the four threads of a row; that of a matching, from its own place.
  __device__ __forceinline__ void close(int query) const {
    const int lane = static_cast<int>(threadIdx.x & 31);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float total = ptx::quad_sum(sums_.total[i / 2][i % 2]), x = ptx::quad_sum(sums_.x[i / 2][i % 2]),
                  y = ptx::quad_sum(sums_.y[i / 2][i % 2]);
      if (query < 0 || lane % 4 != i) continue;
      const int image = query / p_.tiles, token = (query - image * p_.tiles) * kTile + lane / 4 + 8 * i;
      if (token >= p_.count) continue;
      const std::int64_t at = static_cast<std::int64_t>(image) * p_.count + token;
      const float2 own = kMatches ? place_of(token, p_.width) : p_.flow[at];
      const float inverse = 1.F / total, wide = fabsf(x) + fabsf(y);
      const bool right = inverse > 0.F && inverse < INFINITY && wide < INFINITY;
      const float2 mean = right ? make_float2(x * inverse, y * inverse) : own;
      p_.out[at] = kMatches ? make_float2(mean.x - own.x, mean.y - own.y) : mean;
    }
  }

  const GlobalParams& p_;
  const Block block_;
  Turns<kThreads> turns_;
  Ring ring_;
  QueryTile a_, next_;  // of this pass, of the next one
  int query_ = -1;      // the tile of the latter
  RowSums sums_;
  Operands ready_;  // of the next products
};

// --- The block ---

// kMatches: the keys are those of the other image, their values their places.
template <bool kMatches>
static __global__ void __launch_bounds__(kThreads, 1) global_sums(GlobalParams p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor these 8-bit products
  extern __shared__ unsigned char memory[];
  const std::uint32_t shared = ptx::smem_u32(memory);
  const Block block = p.blocks[blockIdx.x];
  GlobalWarp<kMatches> warp(p, block, shared);
  warp.begin(shared);
  for (int part = block.first; part < block.last; ++part) warp.pass(part);
#endif
}
inline constexpr std::uint32_t kGlobalBytes = KeyRing<true>::kBytes + 16;

}  // namespace kirari::gpu::cuda::gmflow
