// The MLP of GMFlow's transformer, from the RTX 30 on (docs/cuda-kernels.md): x + LN(W2 · GELU(W1 · [x,
// message])) in the place of x, 1,024 hidden channels.
//
// One block per SM, on 128 tokens at a time, a pass, which stay in shared memory while the weights go through
// it by stages of 8 KB (nets/gmflow/stages.h): half of what a block of 64 tokens would ask from the L2. The
// products read their operands one tick ahead, and the GELU of a slice is done by the same warp between those
// of the next one, for the tensor cores never to wait.
//
// The tokens and the slices of the hidden layer are shared between the SMs by nets/gmflow/shares.h. The sums
// of W2 are in f16 over two slices at most, then go into an f32 sum.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/turns.cuh"
#include "gpu/nvidia/nets/gmflow/block.cuh"
#include "gpu/nvidia/nets/gmflow/gelu.cuh"
#include "gpu/nvidia/nets/gmflow/stages.h"

namespace kirari::gpu::cuda::gmflow {

struct DenseParams {
  uint4* x;              // [tokens][128] FP16, where the result goes
  const uint4* message;  // as x
  const Block* blocks;   // first and last: parts
  const Part* parts;     // pass: 128 tokens; steps: slices of the hidden layer
  const uint4* weights;  // stages, as stored_at: [4 ticks][4 times 2 n8 tiles][32 lanes]
  const uint4* norm;
  Handover left;
  int tokens;  // any number: the last pass may have fewer than 128
  float epsilon;
};

inline constexpr std::uint32_t kStageBytes = 8192, kRingBytes = 4 * kStageBytes;
inline constexpr int kAsked = 3;  // stages asked for ahead of the products
// The quarter of the tokens read where the products that follow need none: the last one to be replaced. The
// first ones may be on their way for the next pass.
inline constexpr int kIdle = kFirstStages - 1;
// Shared memory: the tokens, a ring of four stages, the norm, the count of the turns.
inline constexpr std::uint32_t kRing = kGroup * 512, kDenseNorm = kRing + kRingBytes,
                               kDenseTurns = kDenseNorm + kNormBytes, kDenseBytes = kDenseTurns + 16;

// --- What a warp keeps ---

using Hidden = std::uint32_t[8][2];  // 16 tokens × 64 hidden channels

struct Outputs {
  std::uint32_t recent[16][2];  // 16 tokens × 128 channels, of two slices at most
  float all[16][4];

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      recent[n][0] = recent[n][1] = 0;
#pragma unroll
      for (float& v : all[n]) v = 0.F;
    }
  }
  __device__ __forceinline__ void gather() {
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const float2 a = ptx::unpack_half2(recent[n][0]), b = ptx::unpack_half2(recent[n][1]);
      all[n][0] += a.x;
      all[n][1] += a.y;
      all[n][2] += b.x;
      all[n][3] += b.y;
      recent[n][0] = recent[n][1] = 0;
    }
  }

  // --- From an SM to another ---

  __device__ __forceinline__ void give(const Handover& left) const {
    uint4* const to = left.of(static_cast<int>(blockIdx.x));
#pragma unroll
    for (int n = 0; n < 16; ++n)
      to[n * 32] = make_uint4(__float_as_uint(all[n][0]), __float_as_uint(all[n][1]),
                              __float_as_uint(all[n][2]), __float_as_uint(all[n][3]));
    left.announce();
  }
  __device__ __forceinline__ void take(const Handover& left, int sm) {
    left.await(sm);
    const uint4* const from = left.of(sm);
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const uint4 v = from[n * 32];
      all[n][0] += __uint_as_float(v.x);
      all[n][1] += __uint_as_float(v.y);
      all[n][2] += __uint_as_float(v.z);
      all[n][3] += __uint_as_float(v.w);
    }
    left.taken(sm);
  }
};

// --- A warp ---

class DenseWarp {
 public:
  __device__ __forceinline__ DenseWarp(const DenseParams& p, const Block& block, std::uint32_t shared)
      : p_(p), shared_(shared), last_(block.last), turns_(shared + kDenseTurns), asked_(block.first) {}

  // The first stages, with their tokens; the first two are there at the end.
  __device__ __forceinline__ void begin() {
    find();
    if (threadIdx.x < kNormBytes / 16)
      ptx::cp_async16(shared_ + kDenseNorm + threadIdx.x * 16, p_.norm + threadIdx.x, true);
    if (threadIdx.x == 0) ptx::sts128(shared_ + kDenseTurns, make_uint4(0, 0, 0, 0));
#pragma unroll
    for (int i = 0; i < kAsked; ++i) advance();
    ptx::cp_async_wait<1>();
    barrier();
    read(0, 0);
  }

  __device__ __forceinline__ Part part_at(int i) const {
    const int4 v = __ldg(reinterpret_cast<const int4*>(p_.parts + i));  // Part, word by word
    return {v.x, v.y, v.z};
  }

  // to = [x, message] · W1 for a slice. between(t): before the products of the tick t. then: the quarter of
  // the tokens that is read for the products that follow.
  template <typename Between>
  __device__ __forceinline__ void enter(Hidden& to, int then, const Between& between) {
#pragma unroll
    for (int n = 0; n < 8; ++n) to[n][0] = to[n][1] = 0;
#pragma unroll
    for (int t = 0; t < 4 * kFirstStages; ++t) {
      const Operands now = tick(t, t + 1 < 4 * kFirstStages ? (t + 1) / 4 : then);
      between(t);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ptx::mma_f16(to[2 * i], now.tokens, now.w[i].x, now.w[i].y);
        ptx::mma_f16(to[2 * i + 1], now.tokens, now.w[i].z, now.w[i].w);
      }
    }
  }
  // to += GELU · W2 for a slice; then: as for enter.
  __device__ __forceinline__ void leave(Outputs& to, const Hidden& h, int then) {
#pragma unroll
    for (int t = 0; t < 4 * kLastStages; ++t) {
      const Operands now = tick(t, t + 1 < 4 * kLastStages ? -1 : then);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int n = 2 * i + t % 2 * 8;
        multiply(to.recent[n], h, t / 2, now.w[i].x, now.w[i].y);
        multiply(to.recent[n + 1], h, t / 2, now.w[i].z, now.w[i].w);
      }
    }
  }

  // The rows of the warp in a pass.
  __device__ __forceinline__ void write(const Outputs& o, int pass) const {
    const unsigned lane = threadIdx.x & 31;
    const int first = pass * kGroup + static_cast<int>(threadIdx.x / 32 * 16 + lane / 4);
    uint4* to[2];
    uint4 x[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      to[r] = p_.x + static_cast<std::int64_t>(min(first + 8 * r, p_.tokens - 1)) * 16 + (lane & 3);
#pragma unroll
      for (int c = 0; c < 4; ++c) x[r][c] = to[r][4 * c];
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const auto pair = [&](int n) { return make_float2(o.all[n][2 * r], o.all[n][2 * r + 1]); };
      Statistics row;
      row.clear();
#pragma unroll
      for (int n = 0; n < 16; ++n) row.add(pair(n));
      const Moments of = row.moments(p_.epsilon);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint4 v = normalized(pair, of, shared_ + kDenseNorm + (lane & 3) * 64, c, x[r][c]);
        if (first + 8 * r < p_.tokens) to[r][4 * c] = v;
      }
    }
  }

 private:
  // Of eight products: 16 channels of 16 tokens, 16 inputs by 64 outputs of the weights.
  struct Operands {
    std::uint32_t tokens[4];
    uint4 w[4];
  };

  // --- Copies ---

  // The products go to the next stage, and the one kAsked after it is asked for. With those of the first
  // slice of a pass, the tokens that they multiply: the products of the pass before no longer read theirs.
  // The address of the next request is worked out at the end, among the products that follow: at the
  // beginning, it would hold them.
  __device__ __forceinline__ void advance() {
    const bool more = asked_ < last_;
    if (more && run_ == 0) ask_tokens(kFirstStages - left_);
    const std::uint32_t to = shared_ + kRing + (at_ + kAsked * kStageBytes) % kRingBytes + threadIdx.x * 16;
    ptx::cp_async16(to, from_, more);
    ptx::cp_async16(to + kStageBytes / 2, from_ + kStageBytes / 32, more);
    ptx::cp_async_commit();
    at_ = (at_ + kStageBytes) % kRingBytes;
    from_ += kStageBytes / 16;
    if (more && --left_ == 0) {
      if (++run_ == kRuns) {
        run_ = 0;
        ++asked_;
      }
      if (asked_ < last_) find();
    }
  }
  // The run run_ of the part asked_, or the next one if there is nothing in it.
  __device__ __forceinline__ void find() {
    const Part part = part_at(asked_);
    if (run_ == 1 && part.to - part.from == 1) ++run_;
    const Run run = gmflow::run(part, run_);
    pass_ = part.pass;
    left_ = run.stages;
    from_ = p_.weights + static_cast<std::int64_t>(run.place) * (kStageBytes / 16) + threadIdx.x;
  }
  // 64 of the channels of [x, message]. Four rows for an instruction: whole lines.
  __device__ __forceinline__ void ask_tokens(int quarter) const {
    const int row = static_cast<int>(threadIdx.x / 8), chunk = static_cast<int>(threadIdx.x % 8);
    const int token = pass_ * kGroup + row;
    const uint4* const from =
        (quarter < 2 ? p_.x : p_.message) + static_cast<std::int64_t>(token) * 16 + (quarter & 1) * 8 + chunk;
    const std::uint32_t to =
        swizzled(shared_ + row * 512, row, chunk) + static_cast<std::uint32_t>(quarter) * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ptx::cp_async16(to + static_cast<std::uint32_t>(i) * 32 * 512, from + i * 32 * 16,
                      token + i * 32 < p_.tokens);
  }

  // --- Operands ---

  // Those of the tick t of the current stage; quarter: of the tokens, −1 if the products read none.
  __device__ __forceinline__ void read(int quarter, int t) {
    const unsigned lane = threadIdx.x & 31, row = threadIdx.x / 32 * 16 + lane % 16;
    if (quarter >= 0)
      ptx::ldmatrix4(ready_.tokens, swizzled(shared_ + row * 512, row, lane / 16) ^
                                        static_cast<std::uint32_t>((4 * quarter + t) * 2 << 4));
    const std::uint32_t w = shared_ + kRing + at_ + lane * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) ready_.w[i] = ptx::lds128(w + static_cast<std::uint32_t>(4 * t + i) * 512);
  }
  // The operands of the tick t; those of the next one are read. In the last tick of a stage, its operands
  // have been read and the stage that comes two later is there: the warp counts itself in. The others have
  // done as much for the stage before, whose place is taken.
  __device__ __forceinline__ Operands tick(int t, int quarter) {
    const Operands now = ready_;
    if (t % 4 == 2) turns_.look();
    if (t % 4 == 3) {
      turns_.wait();
      ptx::cp_async_wait<0>();
      turns_.done();
      advance();
    }
    read(quarter, (t + 1) % 4);
    return now;
  }

  const DenseParams& p_;
  std::uint32_t shared_;
  int last_;  // the end of the parts
  Turns<kThreads> turns_;
  std::uint32_t at_ = kRingBytes - kAsked * kStageBytes;  // the stage of the products, in the ring
  // The next one to ask for: its part, its run in it, the stages left in this run, its place in memory.
  int asked_, run_ = 0, left_ = 0;
  const uint4* from_ = nullptr;
  int pass_ = 0;  // of the part
  Operands ready_;
};

// --- The block ---

static __global__ void __launch_bounds__(kThreads, 1) dense(DenseParams p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor the shared memory
  extern __shared__ unsigned char memory[];
  const Block block = p.blocks[blockIdx.x];
  DenseWarp warp(p, block, ptx::smem_u32(memory));
  warp.begin();
  Part part = warp.part_at(block.first), coming = part;
  for (int i = block.first; i < block.last; ++i, part = coming) {
    Outputs o;
    o.clear();
    Hidden next;
    // The next part comes amid the products: the block would stop for it at the start of its pass.
    warp.enter(next, part.to - part.from > 1 ? 0 : kIdle, [&](int t) {
      if (t == 4) coming = warp.part_at(min(i + 1, block.last - 1));
    });
    for (int slice = part.from; slice < part.to; ++slice) {
      Hidden h;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        h[n][0] = next[n][0];
        h[n][1] = next[n][1];
      }
      const auto activate = [&](int t) { h[t / 2][t % 2] = gmflow_mlp::gelu_half2(h[t / 2][t % 2]); };
      if (slice + 1 < part.to) {
        warp.enter(next, -1, activate);
      } else {
#pragma unroll
        for (int t = 0; t < 16; ++t) activate(t);
      }
      warp.leave(o, h, slice + 2 == part.to ? kIdle : 0);
      if ((slice - part.from) % 2 == 1 || slice + 1 == part.to) o.gather();
    }
    if (i == block.first && block.gives != 0) {
      o.give(p.left);
      continue;
    }
    if (i + 1 == block.last)
      for (int sm = block.take; sm < block.take + block.takes; ++sm) o.take(p.left, sm);
    warp.write(o, part.pass);
  }
#endif
}

}  // namespace kirari::gpu::cuda::gmflow
