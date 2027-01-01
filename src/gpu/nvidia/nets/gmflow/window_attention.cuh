// The window attention of GMFlow's transformer (docs/cuda-kernels.md): softmax(q · kᵀ) · v, the
// LayerNorm and the residual, on the regions of nets/gmflow/windows.h. The merge that follows the attention
// is in v already, and the projection of the keys in q (nets/gmflow/project.cuh). The self-attention also
// leaves the queries of the cross-attention of its block, the product of what it writes.
//
// One block per SM. Each warp keeps 32 queries and their sums in its registers, and the keys and the values
// come to it, tile after tile, through shared memory.
//
// A pass goes by turns: the products of the queries by the keys of a step, then those by the values of the
// step before. The softmax of the step goes between the latter, a few instructions at a time, so that the
// tensor cores never wait for it.
//
// The operands of a product are read one tick ahead, a tick being the products between two readings: a warp
// issues its instructions in order, and a product that waited for its operands would hold the others back.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/count.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/gmflow/attention_order.h"
#include "gpu/nvidia/nets/gmflow/attention_sums.cuh"
#include "gpu/nvidia/nets/gmflow/block.cuh"
#include "gpu/nvidia/nets/gmflow/windows.h"

namespace kirari::gpu::cuda::gmflow {

struct AttentionParams {
  const uint4 *q, *k;  // of the wave, packed (nets/gmflow/windows.h)
  const uint4* v;      // [tile][32][128] FP16
  const uint4* x;      // of the self-attention, the residual: [image][token][128] FP16
  uint4* out;          // as x, which it may be
  // Of the self-attention: the queries that it leaves, in the place of its own ones or elsewhere, their
  // weights, [128 outputs][128 inputs as the norm has them] FP16, and the score of one of them by a key.
  uint4* next;
  const uint4* next_weights;  // on an RTX 20, by the lanes of the products: [16 outputs][16 inputs][32 lanes]
  float score;
  const int* order;  // Cut::order, from the first tile of the wave
  const Block* blocks;
  const Job* jobs;
  const uint4* norm;  // [4 times 32 channels][4 lanes][gamma, beta of eight channels] FP16
  Handover left;
  int tiles;   // of an image, in the wave
  int tokens;  // of an image
  float epsilon;
  std::uint32_t zero;  // null, see pin()
};

// --- Shared memory ---

// The values, then the keys, then the scales of the keys: of each region of a pass, the tiles of an even and
// of an odd turn. Then the norm, the counts of the relay and, for the self-attention, the weights of the next
// queries.
inline constexpr std::uint32_t kPlaces = 2 * kStreams, kKeyBytes = kTile * 128, kScaleBytes = kTile * 8;
inline constexpr std::uint32_t kKeysAt = kPlaces * kTileBytes, kScalesAt = kKeysAt + kPlaces * kKeyBytes,
                               kNormAt = kScalesAt + kPlaces * kScaleBytes, kHalfNormBytes = 2 * 128 * 2,
                               kRelayAt = kNormAt + kHalfNormBytes, kNextAt = kRelayAt + 256;
// async: kAsync of the card. On sm_80+, next_weights are packed INT8 (16 KB instead of 32 KB).
constexpr std::uint32_t attention_bytes(bool self, bool async) {
  return kNextAt + (self && async ? 128 * 128 : 0);
}

// --- The relay ---

// Two counts, one more for each thread and turn: of the turns whose keys are there, and of those whose values
// are. A thread adds to one after its last products by the keys, or the values, of the turn before: once a
// turn has all of its own, the places of those before are free, and the next ones are asked for.
//
// With one count for both, the warps had to stay within five ticks of each other, and the two that share the
// tensor cores stopped together.
enum class Count : std::uint32_t { kKeys, kValues };

class Relay {
 public:
  __device__ __forceinline__ explicit Relay(std::uint32_t shared) : shared_(shared) {}

  // All that this warp has read and copied so far is over.
  template <Count kCount>
  __device__ __forceinline__ void add() const {
    cuda::Count(at<kCount>()).done();
  }
  // Until every warp has done so for the first `turns` turns.
  template <Count kCount>
  __device__ __forceinline__ void wait(int turns) const {
    std::uint32_t seen;
    do {
      asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(seen) : "r"(at<kCount>()) : "memory");
    } while (seen < static_cast<std::uint32_t>(turns) * kThreads);
  }

 private:
  template <Count kCount>
  __device__ __forceinline__ std::uint32_t at() const {
    return shared_ + kRelayAt + 4 * static_cast<std::uint32_t>(kCount);
  }
  std::uint32_t shared_;
};

// --- The work ---

struct Jobs {
  const Job* jobs;

  __device__ __forceinline__ Job operator()(int i) const {
    const auto* const at = reinterpret_cast<const int4*>(jobs + i);  // Job, word by word
    const int4 v = __ldg(at), w = __ldg(at + 1);
    return {{v.x, v.y}, {v.z, v.w}, w.x, w.y, w.z, w.w};
  }
};

// --- A warp ---

// kSelf: of a self-attention.
template <bool kSelf>
class AttentionWarp {
 public:
  __device__ __forceinline__ AttentionWarp(const AttentionParams& p, std::uint32_t shared)
      : p_(p),
        block_(p.blocks[blockIdx.x]),
        shared_(shared),
        jobs_{p.jobs},
        relay_(shared),
        course_(jobs_, block_.first, block_.last) {
    const unsigned mine = threadIdx.x;
    keys_to_ = swizzled(shared + kKeysAt + mine % 32 * 128, mine % 32, mine / 32);
    values_to_ = swizzled(shared + mine / 16 * 256, mine / 16, mine % 16);
  }

  // The tiles of the first turn, the norm and the queries.
  __device__ __forceinline__ void begin() {
    ask_keys(0);
    bring_keys(0);
    ask_values(0);
    bring_values(0);
    if (threadIdx.x < kHalfNormBytes / 16)
      ptx::cp_async16(shared_ + kNormAt + threadIdx.x * 16, p_.norm + threadIdx.x, true);
    if (threadIdx.x == 0) ptx::sts128(shared_ + kRelayAt, make_uint4(0, 0, 0, 0));
    sit(block_.first);
    ptx::cp_async_wait_all();
    barrier();
    // Only the end of a pass reads them: they come with the tiles of the second turn (16 KB packed INT8).
    if constexpr (kSelf && kAsync)
#pragma unroll
      for (unsigned i = 0; i < 4; ++i)
        ptx::cp_async16(shared_ + kNextAt + (threadIdx.x + i * kThreads) * 16,
                        p_.next_weights + threadIdx.x + i * kThreads, true);
  }

  // gives: its sums go to the block that ends these queries.
  __device__ __forceinline__ void pass(int job, bool gives) {
    a_.clear();
    moves_ = false;
    open(0, turn_);
    int u = 0;
    if (mine_.steps > 0) {
      turn<true, false>(u++);
      while (u < mine_.steps) turn<true, true>(u++);
      turn<false, true>(u++);
    }
    while (u <= mine_.all) turn<false, false>(u++);
    if (mine_.query >= 0) {
      if (gives) {
        a_.give(p_.left);
      } else {
        if (job + 1 == block_.last)
          for (int sm = block_.take; sm < block_.take + block_.takes; ++sm) a_.take(p_.left, sm);
        close();
        if constexpr (kSelf) leave_queries();
      }
    }
    if (job + 1 < block_.last) sit(job + 1);
  }

 private:
  struct Operands {
    std::uint32_t of[4];  // the B fragments of four products
  };

  // The part of this warp in a pass, its queries, and where its rows start in shared memory.
  __device__ __forceinline__ void sit(int job) {
    mine_ = seat(jobs_(job), warp_);
    const auto place = static_cast<std::uint32_t>(2 * mine_.stream);
    const unsigned lane = threadIdx.x & 31, row = (lane & 7) + (lane >> 4) * 8;
    keys_ = swizzled(shared_ + kKeysAt + place * kKeyBytes + row * 128, row, lane >> 3 & 1);
    scales_ = shared_ + kScalesAt + place * kScaleBytes + (lane & 3) * 64;
    values_ = swizzled(shared_ + place * kTileBytes + (lane & 15) * 256, lane & 15, lane >> 4);
    a_.load(p_.q, mine_.query, lane);
  }

  // --- A turn ---

  // The u-th of a pass. kCompares: there are keys for this warp; kGathers: values.
  template <bool kCompares, bool kGathers>
  __device__ __forceinline__ void turn(int u) {
    if (moves_) a_.move(by_);
    Softmax softmax;
    Products products;
    uint4 scales[2];
    if constexpr (kCompares) {
      compare<kGathers>(softmax, products, scales);
    } else {
      arrived<Count::kValues>();
      ask_keys(turn_ + 1);
      share_values<kGathers>();
    }
    if constexpr (kGathers) {
      gather<kCompares>(u, softmax, products, scales);
    } else {
      bring_keys(turn_ + 1);
      ask_values(turn_ + 1);
      if constexpr (kCompares) {
        softmax.score(products, 1, scales);
        softmax.measure(a_);
        moves_ = softmax.raise(a_, by_);
        softmax.weigh(a_, 0, 0U, weights_);
        softmax.weigh(a_, 1, 0U, weights_);
      }
      bring_values(turn_ + 1);
      arrived<Count::kKeys>();
      follow(u);
    }
    ++turn_;
  }
  // The values of the turn, or the keys of the next one, which were asked for before the values of the next.
  template <Count kCount>
  __device__ __forceinline__ void arrived() const {
    ptx::cp_async_wait<kCount == Count::kKeys ? 1 : 0>();
    relay_.add<kCount>();
  }
  // Until the values of the turn are there. kReads: the first operands of their products.
  template <bool kReads>
  __device__ __forceinline__ void share_values() {
    relay_.wait<Count::kValues>(turn_ + 1);
    if constexpr (kReads) read_values(values_ + odd(turn_) * kTileBytes, 0);
  }
  // Until the keys of the next turn of the pass are, and the first operands of theirs.
  __device__ __forceinline__ void follow(int u) {
    if (u < mine_.all) open(u + 1, turn_ + 1);
  }
  __device__ __forceinline__ void open(int u, int turn) {
    relay_.wait<Count::kKeys>(turn);
    if (u < mine_.steps) read_keys(keys_ + odd(turn) * kKeyBytes, 0);
  }

  // --- Tiles ---

  __device__ __forceinline__ static std::uint32_t odd(int turn) {
    return static_cast<std::uint32_t>(turn & 1);
  }

  // The part of this thread of the tiles of the next turn of the course, in the background: the keys, then
  // the values.
  __device__ __forceinline__ void ask_keys(int turn) {
#pragma unroll
    for (int stream = 0; stream < kStreams; ++stream) {
      const std::uint32_t place = 2 * static_cast<std::uint32_t>(stream) + odd(turn);
      if (const int tile = course_.keys(stream); tile >= 0) {
        const char* const from = reinterpret_cast<const char*>(p_.k + threadIdx.x) +
                                 static_cast<std::int64_t>(tile) * static_cast<int>(kPackedBytes);
        coming_keys_[stream].ask(keys_to_ + place * kKeyBytes, from);
        if (threadIdx.x < kScaleBytes / 16)
          coming_scales_[stream].ask(shared_ + kScalesAt + place * kScaleBytes + threadIdx.x * 16,
                                     from + kPackedScales * 16);
      }
    }
    ptx::cp_async_commit();
  }
  __device__ __forceinline__ void ask_values(int turn) {
#pragma unroll
    for (int stream = 0; stream < kStreams; ++stream) {
      const std::uint32_t place = 2 * static_cast<std::uint32_t>(stream) + odd(turn);
      if (const int tile = course_.values(stream); tile >= 0) {
        const char* const from = reinterpret_cast<const char*>(p_.v + threadIdx.x) +
                                 static_cast<std::int64_t>(tile) * static_cast<int>(kTileBytes);
        coming_values_[stream][0].ask(values_to_ + place * kTileBytes, from);
        coming_values_[stream][1].ask(values_to_ + place * kTileBytes + kThreads * 16, from + kThreads * 16);
      }
    }
    ptx::cp_async_commit();
    course_.advance();
  }
  // The end of these copies (ptx::Copy16): the keys before the values are asked for, so that the registers of
  // an RTX 20 hold one or the other.
  __device__ __forceinline__ void bring_keys(int turn) const {
#pragma unroll
    for (int stream = 0; stream < kStreams; ++stream) {
      const std::uint32_t place = 2 * static_cast<std::uint32_t>(stream) + odd(turn);
      coming_keys_[stream].bring(keys_to_ + place * kKeyBytes);
      if (threadIdx.x < kScaleBytes / 16)
        coming_scales_[stream].bring(shared_ + kScalesAt + place * kScaleBytes + threadIdx.x * 16);
    }
  }
  __device__ __forceinline__ void bring_values(int turn) const {
#pragma unroll
    for (int stream = 0; stream < kStreams; ++stream) {
      const std::uint32_t place = 2 * static_cast<std::uint32_t>(stream) + odd(turn);
      coming_values_[stream][0].bring(values_to_ + place * kTileBytes);
      coming_values_[stream][1].bring(values_to_ + place * kTileBytes + kThreads * 16);
    }
  }
  // Thirty-two channels of sixteen keys: the operands of the tick 4k + c of the keys.
  __device__ __forceinline__ void read_keys(std::uint32_t keys, int tick) {
    ptx::ldmatrix4(ready_.of, keys ^ static_cast<std::uint32_t>(tick / 4 << 11 | 2 * (tick % 4) << 4));
  }
  // Sixteen channels of sixteen values, transposed: those of the tick 8k + c of the values.
  __device__ __forceinline__ void read_values(std::uint32_t values, int tick) {
    ptx::ldmatrix4_trans(ready_.of, (values + static_cast<std::uint32_t>(tick / 8) * 16 * 256) ^
                                        static_cast<std::uint32_t>(2 * (tick % 8) << 4));
  }

  // --- Products ---

  // Eight ticks: the scores of the queries by the keys of a turn. The first half of the softmax goes with the
  // products of the second one.
  template <bool kGathers>
  __device__ __forceinline__ void compare(Softmax& softmax, Products& products, uint4 (&scales)[2]) {
    const std::uint32_t keys = keys_ + odd(turn_) * kKeyBytes, scales_at = scales_ + odd(turn_) * kScaleBytes;
    std::uint32_t before = 0U, last = 0U;  // out of the products of the two ticks before
    Products first;
#pragma unroll
    for (int tick = 0; tick < 8; ++tick) {
      const int k = tick / 4, c = tick % 4;
      const Operands now = ready_;
      if (c == 0) {
        if (k == 1) first = products;
        products.clear();
      }
      if (tick < 7)
        read_keys(keys ^ pin(before, p_.zero), tick + 1);
      else
        share_values<kGathers>();
      if (tick == 5) softmax.score(first, 0, scales);
      if (tick == 2 || tick == 6) {
        const std::uint32_t at = (scales_at + 32 * static_cast<std::uint32_t>(k)) ^ pin(before, p_.zero);
        scales[0] = ptx::lds128(at);
        scales[1] = ptx::lds128(at + 16);
      }
#pragma unroll
      for (int m = 0; m < 2; ++m) ptx::mma_s8(products.of[m], a_.q[m][c], now.of);
      before = last;
      last = products.of[1][1][3];
      if (tick == 1) arrived<Count::kValues>();
      if (tick == 3) ask_keys(turn_ + 1);
    }
  }
  // Sixteen ticks: the sums over the values of a turn. kCompares: amid them, the rest of the softmax of its
  // keys, whose weights are for the next turn.
  template <bool kCompares>
  __device__ __forceinline__ void gather(int u, Softmax& softmax, const Products& products,
                                         const uint4 (&scales)[2]) {
    const std::uint32_t values = values_ + odd(turn_) * kTileBytes;
    std::uint32_t before = 0U, last = 0U;  // as in compare()
    const Weights weights = weights_;
#pragma unroll
    for (int tick = 0; tick < 16; ++tick) {
      const int k = tick / 8, c = tick % 8;
      const Operands now = ready_;
      if constexpr (kCompares) {
        if (tick == 1) softmax.score(products, 1, scales);
        if (tick == 2) softmax.measure(a_);
        if (tick == 4) moves_ = softmax.raise(a_, by_);
        if (tick == 5) softmax.weigh(a_, 0, 0U, weights_);
        if (tick == 9) softmax.weigh(a_, 1, pin(before, p_.zero), weights_);
        if (tick == 7 || tick == 13)
          before ^= __float_as_uint(a_.total[0][0]) ^ __float_as_uint(a_.total[1][1]);
      } else {
        if (tick == 0) moves_ = false;
      }
      if (tick < 15)
        read_values(values ^ pin(before, p_.zero), tick + 1);
      else
        follow(u);
#pragma unroll
      for (int half = 0; half < kHalves; ++half)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int m = 0; m < 2; ++m)
            multiply(a_.o[m][2 * c + j], weights.of[m], k, now.of[2 * j], now.of[2 * j + 1], half);
      before = last;
      last = a_.o[1][2 * c + 1][1];
      if (tick == 1) {
        bring_keys(turn_ + 1);
        ask_values(turn_ + 1);
      }
      if (tick == 7) bring_values(turn_ + 1);
      if (tick == 8) arrived<Count::kKeys>();
    }
  }

  // --- The end of a pass ---

  // The norm of the 32 queries and their residual. The rows are sums that were never divided by their
  // weights: their epsilon follows.
  __device__ __forceinline__ void close() {
    unsigned at[4];  // of the row lane / 4 + 8r, the lane's part
    bool there[4];   // or padding, which is not written
    const unsigned lane = threadIdx.x & 31;
    const int image = mine_.query / p_.tiles;
    const int* const order = p_.order + (mine_.query - image * p_.tiles) * kTile + lane / 4;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int token = __ldg(order + 8 * r);
      there[r] = token >= 0;
      at[r] = static_cast<unsigned>(image * p_.tokens + (token < 0 ? ~token : token)) * 16 + (lane & 3);
    }
    uint4 x[4][4];  // [32 channels][row]
    if constexpr (kSelf)
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int r = 0; r < 4; ++r) x[c][r] = p_.x[at[r] + 4 * static_cast<unsigned>(c)];
    __half2 gain[4], offset[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      Statistics of;
      of.clear();
#pragma unroll
      for (int n = 0; n < 16; ++n) of.add(ptx::unpack_half2(a_.o[r / 2][n][r % 2]));
      const float total = ptx::quad_sum(a_.total[r / 2][r % 2]);
      const Moments m = of.moments(p_.epsilon * total * total);
      gain[r] = __float2half2_rn(m.inverse);
      offset[r] = __float2half2_rn(-m.mean * m.inverse);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const std::uint32_t norm = shared_ + kNormAt + (4 * static_cast<std::uint32_t>(c) + (lane & 3)) * 32;
      const uint4 g = ptx::lds128(norm), b = ptx::lds128(norm + 16);
      const std::uint32_t gamma[4] = {g.x, g.y, g.z, g.w}, beta[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const uint4 v = kSelf ? x[c][r] : make_uint4(0, 0, 0, 0);
        const std::uint32_t from[4] = {v.x, v.y, v.z, v.w};
        std::uint32_t to[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const __half2 z = __hfma2(as_half2(a_.o[r / 2][4 * c + j][r % 2]), gain[r], offset[r]);
          const __half2 y = __hfma2(z, as_half2(gamma[j]), as_half2(beta[j]));
          to[j] = as_word(kSelf ? __hadd2(y, as_half2(from[j])) : y);
          if constexpr (kSelf) a_.o[r / 2][4 * c + j][r % 2] = to[j];
        }
        if (there[r]) p_.out[at[r] + 4 * static_cast<unsigned>(c)] = make_uint4(to[0], to[1], to[2], to[3]);
      }
    }
  }
  // The next queries: the product of the 32 rows that close() has left. The weights are read kAhead ticks
  // ahead: from shared memory, or from the global one, which takes longer.
  __device__ __forceinline__ void leave_queries() {
    Rows q;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int n = 0; n < 16; ++n) q[m][n][0] = q[m][n][1] = 0;
    if constexpr (kAsync) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
      const unsigned lane = threadIdx.x & 31;
      const std::uint32_t weights = shared_ + kNextAt + lane * 16;
      // Quantize a_.o[m][0..15] to INT8 in-place in a_.o[m][0..7] (saves 32 registers vs a copy).
      float row_score[2][2];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        __half2 top[2] = {size(a_.o[m][0][0]), size(a_.o[m][0][1])};
#pragma unroll
        for (int n = 1; n < 16; ++n)
#pragma unroll
          for (int r = 0; r < 2; ++r) top[r] = __hmax2(top[r], size(a_.o[m][n][r]));
        __half2 both = __hmax2(low(top[0], top[1]), high(top[0], top[1]));
        both = __hmax2(both, other(both, 1));
        both = __hmax2(both, other(both, 2));
        const __half2 by = to_bytes(both), of_row[2] = {low(by, by), high(by, by)};
        const float2 inv = __half22float2(by);
        row_score[m][0] = p_.score * ptx::inverse_fast(inv.x);
        row_score[m][1] = p_.score * ptx::inverse_fast(inv.y);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const std::uint32_t b0 = bytes(a_.o[m][4 * k + 0][0], a_.o[m][4 * k + 1][0], of_row[0]);
          const std::uint32_t b1 = bytes(a_.o[m][4 * k + 0][1], a_.o[m][4 * k + 1][1], of_row[1]);
          const std::uint32_t b2 = bytes(a_.o[m][4 * k + 2][0], a_.o[m][4 * k + 3][0], of_row[0]);
          const std::uint32_t b3 = bytes(a_.o[m][4 * k + 2][1], a_.o[m][4 * k + 3][1], of_row[1]);
          a_.o[m][2 * k + 0][0] = b0;
          a_.o[m][2 * k + 0][1] = b1;
          a_.o[m][2 * k + 1][0] = b2;
          a_.o[m][2 * k + 1][1] = b3;
        }
      }
      uint4 coming = ptx::lds128(weights);
      std::uint32_t before = 0U, last = 0U;
      constexpr float kUnscale = 1.F / 64.F;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        std::uint32_t acc[2][2][4] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int tick = 4 * n + k;
          const uint4 now = coming;
          if (tick < 31)
            coming =
                ptx::lds128((weights + static_cast<std::uint32_t>((tick + 1) * 512)) ^ pin(before, p_.zero));
          const std::uint32_t a0[4] = {a_.o[0][2 * k + 0][0], a_.o[0][2 * k + 0][1], a_.o[0][2 * k + 1][0],
                                       a_.o[0][2 * k + 1][1]};
          const std::uint32_t a1[4] = {a_.o[1][2 * k + 0][0], a_.o[1][2 * k + 0][1], a_.o[1][2 * k + 1][0],
                                       a_.o[1][2 * k + 1][1]};
          ptx::mma_s8(acc[0][0], a0, now.x, now.y);
          ptx::mma_s8(acc[0][1], a0, now.z, now.w);
          ptx::mma_s8(acc[1][0], a1, now.x, now.y);
          ptx::mma_s8(acc[1][1], a1, now.z, now.w);
          before = last;
          last = acc[1][1][3];
        }
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            q[m][2 * n + j][0] = as_word(__floats2half2_rn(
                static_cast<float>(static_cast<int>(acc[m][j][0])) * kUnscale,
                static_cast<float>(static_cast<int>(acc[m][j][1])) * kUnscale));
            q[m][2 * n + j][1] = as_word(__floats2half2_rn(
                static_cast<float>(static_cast<int>(acc[m][j][2])) * kUnscale,
                static_cast<float>(static_cast<int>(acc[m][j][3])) * kUnscale));
          }
      }
      QueryTile::write(p_.next, mine_.query, q, row_score);
#endif
    } else {
      constexpr int kAhead = 8;
      const unsigned lane = threadIdx.x & 31;
      Operands coming[kAhead];
      const auto read = [&](int tick) {
        const uint4 v = ptx::ldg128(p_.next_weights + tick * 32 + lane);
        coming[tick % kAhead] = {{v.x, v.y, v.z, v.w}};
      };
      std::uint32_t before = 0U, last = 0U;
#pragma unroll
      for (int tick = 0; tick < kAhead; ++tick) read(tick);
#pragma unroll
      for (int tick = 0; tick < 64; ++tick) {
        const int n = tick / 8, k = tick % 8;
        const Operands now = coming[tick % kAhead];
        if (tick + kAhead < 64) read(tick + kAhead);
#pragma unroll
        for (int half = 0; half < kHalves; ++half)
#pragma unroll
          for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int m = 0; m < 2; ++m)
              multiply(q[m][2 * n + j], a_.o[m], k, now.of[2 * j], now.of[2 * j + 1], half);
        before = last;
        last = q[1][2 * n + 1][1];
      }
      QueryTile::write(p_.next, mine_.query, q, p_.score);
    }
  }

  const AttentionParams& p_;
  const Block block_;
  // Of the block. Taken from one lane, for the compiler to know that all of them have the same: a branch on
  // what follows from it then holds the warp for less time.
  const int warp_ = __shfl_sync(0xffffffffU, static_cast<int>(threadIdx.x / 32), 0);
  std::uint32_t shared_;
  Jobs jobs_;
  Relay relay_;
  Course<Jobs> course_;                   // at the next turn whose tiles this warp has to ask for
  std::uint32_t keys_to_, values_to_;     // the parts of the thread in the first tiles of shared memory
  std::uint32_t keys_, scales_, values_;  // the rows of the lane in the tiles of an even turn
  Seat mine_;                             // in the pass
  int turn_ = 0;                          // of the block
  Queries a_;
  Weights weights_;  // of the last tile of keys
  bool moves_;       // the sums must first be multiplied by by_
  __half2 by_[2];
  Operands ready_;  // of the next products
  // The tiles of the next turn, on their way.
  ptx::Copy16 coming_keys_[kStreams], coming_scales_[kStreams], coming_values_[kStreams][2];
};

// --- The block ---

template <bool kSelf>
static __global__ void __launch_bounds__(kThreads, 1) attend(AttentionParams p) {
  extern __shared__ unsigned char memory[];
  AttentionWarp<kSelf> warp(p, ptx::smem_u32(memory));
  warp.begin();
  const Block block = p.blocks[blockIdx.x];
  for (int job = block.first; job < block.last; ++job) warp.pass(job, job == block.first && block.gives != 0);
}

}  // namespace kirari::gpu::cuda::gmflow
