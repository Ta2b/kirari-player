// The MLP of GMFlow's transformer (docs/cuda-kernels.md): x + LN(W2 · GELU(W1 · [x, message])) in
// the place of x, 1,024 hidden channels.
//
// One block per SM, on 128 tokens at a time, a pass, which stay in shared memory, or in the registers of the
// warps on an RTX 20, while the weights go through it by stages of 8 KB (nets/gmflow/stages.h): half of what
// a block of 64 tokens would ask from the L2. The products read their operands one tick ahead, and the GELU
// of a slice is done by the same warp between those of the next one, for the tensor cores never to wait.
//
// The tokens and the slices of the hidden layer are shared between the SMs by nets/gmflow/shares.h. The sums
// of W2 are in f16 over two slices at most, then go into an f32 sum.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>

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
  const uint4* weights;  // stages, as stored_at (sm_75) or INT8 stages (sm_80+)
  const float* w1_scale; // sm_80+: [1024] per-output-channel scale for W1
  const uint4* norm;
  Handover left;
  int tokens;  // any number: the last pass may have fewer than 128
  float epsilon;
  std::uint32_t zero;  // null, see sit()
};

// The weights: a ring of stages, asked for some ahead of the products. An RTX 20, whose tokens leave room in
// shared memory, has a longer one: its warps, which are held up more often, may be further apart.
inline constexpr std::uint32_t kStageBytes = 8192;
inline constexpr int kRing = kAsync ? 4 : 7, kAsked = kAsync ? 3 : 5;
// sm_80+ INT8 stage counts: 2 stages for W1 (x then message), 1 stage for W2 (3 stages/slice, 8 KB each).
inline constexpr int kInt8FirstStages = 2, kInt8LastStages = 1, kInt8Stages = kInt8FirstStages + kInt8LastStages;
// A warp goes to the next stage once all have done the turns before, but these last ones.
inline constexpr unsigned kLate = kAsync ? 0 : 1;
// The weights that a lane reads at a time, by sixteen bytes, for the products of a tick; the ticks of a
// stage. An RTX 20 has fewer registers left for them.
inline constexpr int kRead = kAsync ? 4 : 2, kTicks = 16 / kRead;
// The quarter of the tokens read where the products that follow need none: the last one to be replaced. The
// first ones may be on their way for the next pass.
inline constexpr int kIdle = kFirstStages - 1;
// Shared memory: the ring, the norm, the tokens (512-byte aligned for swizzle XOR; 32 KB INT8 on sm_80+,
// absent on RTX 20), per-token scales (512 B on sm_80+), then the counts of the turns.
inline constexpr std::uint32_t kRingBytes = kRing * kStageBytes, kDenseNorm = kRingBytes,
                               kDenseTokens = kDenseNorm + kNormBytes,
                               kDenseTokScale = kDenseTokens + (kAsync ? kGroup * 256 : 0),
                               kDenseTurns = kDenseTokScale + (kAsync ? kGroup * 4 : 0);
// async: kAsync of the card.
constexpr std::uint32_t dense_bytes(bool async) {
  return (async ? 4 * kStageBytes + kGroup * 256 + kGroup * 4 : 7 * kStageBytes) + kNormBytes + 16;
}
static_assert(!kAsync || (kDenseTokens & 511U) == 0U);
static_assert(kDenseTurns + 16 == dense_bytes(kAsync));
// The channel of [x, message] that is the input k of W1 on an RTX 20, where a lane multiplies the sixteen
// bytes of a row that it has loaded: two inputs of each half of two tiles of sixteen.
constexpr int loaded_channel(int k) {
  const int tile = k / 16, t = k % 8 / 2;
  return 32 * (tile / 2) + 8 * t + 4 * (tile % 2) + 2 * (k % 16 / 8) + k % 2;
}

// --- What a warp keeps ---

using Hidden = std::uint32_t[8][2];  // 16 tokens × 64 hidden channels

// Two values of the sums over all the slices: floats, or halves where the registers do not hold them.
struct Pair {
  float2 v;

  __device__ __forceinline__ void clear() { v = {0.F, 0.F}; }
  __device__ __forceinline__ void add(float2 of) {
    v.x += of.x;
    v.y += of.y;
  }
  __device__ __forceinline__ void add(std::uint32_t halves) { add(ptx::unpack_half2(halves)); }
  __device__ __forceinline__ float2 floats() const { return v; }
};
struct HalfPair {
  __half2 v;

  __device__ __forceinline__ void clear() { v = resident::as_half2(0U); }
  __device__ __forceinline__ void add(float2 of) { v = __hadd2(v, __floats2half2_rn(of.x, of.y)); }
  __device__ __forceinline__ void add(std::uint32_t halves) { v = __hadd2(v, resident::as_half2(halves)); }
  __device__ __forceinline__ float2 floats() const { return __half22float2(v); }
};

struct Outputs {
  std::uint32_t recent[16][2];  // 16 tokens × 128 channels, of two slices at most
  std::conditional_t<kAsync, Pair, HalfPair> all[16][2];

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        recent[n][r] = 0;
        all[n][r].clear();
      }
  }
  __device__ __forceinline__ void gather() {
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        all[n][r].add(recent[n][r]);
        recent[n][r] = 0;
      }
  }

  // --- From an SM to another ---

  __device__ __forceinline__ void give(const Handover& left) const {
    uint4* const to = left.of(static_cast<int>(blockIdx.x));
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const float2 a = all[n][0].floats(), b = all[n][1].floats();
      to[n * 32] =
          make_uint4(__float_as_uint(a.x), __float_as_uint(a.y), __float_as_uint(b.x), __float_as_uint(b.y));
    }
    left.announce();
  }
  __device__ __forceinline__ void take(const Handover& left, int sm) {
    left.await(sm);
    const uint4* const from = left.of(sm);
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const uint4 v = from[n * 32];
      all[n][0].add(make_float2(__uint_as_float(v.x), __uint_as_float(v.y)));
      all[n][1].add(make_float2(__uint_as_float(v.z), __uint_as_float(v.w)));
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
    for (int i = 0; i < kAsked; ++i) {
      advance();
      if (i + 1 < kAsked) bring_stage();
    }
    ptx::cp_async_wait<1>();
    barrier();
    read(0, 0);
  }

  __device__ __forceinline__ Part part_at(int i) const {
    const int4 v = __ldg(reinterpret_cast<const int4*>(p_.parts + i));  // Part, word by word
    return {v.x, v.y, v.z};
  }

  // to = [x, message] · W1 for a slice. between(k): before the products of the sixteen inputs k. then: the
  // quarter of the tokens that is read for the products that follow.
  template <typename Between>
  __device__ __forceinline__ void enter(Hidden& to, int then, const Between& between) {
#pragma unroll
    for (int n = 0; n < 8; ++n) to[n][0] = to[n][1] = 0;
#pragma unroll
    for (int t = 0; t < kTicks * kFirstStages; ++t) {
      const Operands now = tick(t, t + 1 < kTicks * kFirstStages ? (t + 1) / kTicks : then);
      const int k = t * kRead / 4, first = t * kRead % 4;
      const std::uint32_t (&tokens)[4] = inputs(now, k);
      if (first == 0) between(k);
#pragma unroll
      for (int half = 0; half < kHalves; ++half)
#pragma unroll
        for (int i = 0; i < kRead; ++i) {
          const int n = 2 * (first + i);
          multiply(to[n], tokens, now.w[i].x, now.w[i].y, half);
          multiply(to[n + 1], tokens, now.w[i].z, now.w[i].w, half);
        }
    }
  }
  // to += GELU · W2 for a slice; then: as for enter.
  __device__ __forceinline__ void leave(Outputs& to, const Hidden& h, int then) {
#pragma unroll
    for (int t = 0; t < kTicks * kLastStages; ++t) {
      const Operands now = tick(t, t + 1 < kTicks * kLastStages ? -1 : then);
#pragma unroll
      for (int half = 0; half < kHalves; ++half)
#pragma unroll
        for (int i = 0; i < kRead; ++i) {
          const int k = t * kRead / 8, n = 2 * (t * kRead % 8 + i);
          multiply(to.recent[n], h, k, now.w[i].x, now.w[i].y, half);
          multiply(to.recent[n + 1], h, k, now.w[i].z, now.w[i].w, half);
        }
    }
  }

  // On an RTX 20: the tokens of a pass, once the products no longer read those of the pass before. A product
  // reads two registers side by side, of two rows; the exclusive or with zero, which the compiler does not
  // know, puts them there once and for all, where it would copy them before each product.
  __device__ __forceinline__ void sit(int pass) {
    if constexpr (!kAsync) {
      const unsigned lane = threadIdx.x & 31;
      const int first = pass * kGroup + static_cast<int>(threadIdx.x / 32 * 16 + lane / 4);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const auto at = static_cast<std::int64_t>(min(first + 8 * r, p_.tokens - 1)) * 16 + (lane & 3);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          const uint4 v = ptx::ldg128((c < 4 ? p_.x : p_.message) + at + 4 * (c % 4));
          rows_.of[2 * c][r] = v.x ^ p_.zero;
          rows_.of[2 * c][2 + r] = v.y ^ p_.zero;
          rows_.of[2 * c + 1][r] = v.z ^ p_.zero;
          rows_.of[2 * c + 1][2 + r] = v.w ^ p_.zero;
        }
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
      const auto pair = [&](int n) { return o.all[n][r].floats(); };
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
  // Of the products of a tick: 16 channels of 16 tokens, 16 inputs by 16 · kRead outputs of the weights.
  struct Operands {
    std::uint32_t tokens[4];
    uint4 w[kRead];
  };

  // The tokens that the products of the sixteen inputs k read.
  __device__ __forceinline__ const std::uint32_t (&inputs(const Operands& now, int k) const)[4] {
    if constexpr (kAsync)
      return now.tokens;
    else
      return rows_.of[k];
  }

  // --- Copies ---

  // The products go to the next stage, and the one kAsked after it is asked for. With those of the first
  // slice of a pass, the tokens that they multiply: the products of the pass before no longer read theirs.
  // The address of the next request is worked out at the end, among the products that follow: at the
  // beginning, it would hold them.
  __device__ __forceinline__ void advance() {
    const bool more = asked_ < last_;
    if constexpr (kAsync) {
      if (more && run_ == 0) ask_tokens(kFirstStages - left_);
      const std::uint32_t to = place_of(kAsked);
      ptx::cp_async16(to, from_, more);
      ptx::cp_async16(to + kStageBytes / 2, from_ + kStageBytes / 32, more);
      ptx::cp_async_commit();
    } else {  // the last one again and again once there are no more, rather than a branch
      coming_[0].ask(0, from_);
      coming_[1].ask(0, from_ + kStageBytes / 32);
    }
    at_ = in_ring(at_ + kStageBytes);
    if (more && --left_ == 0) {
      if (++run_ == kRuns) {
        run_ = 0;
        ++asked_;
      }
      if (asked_ < last_) find();
    } else if (more) {
      from_ += kStageBytes / 16;
    }
  }
  __device__ __forceinline__ static std::uint32_t in_ring(std::uint32_t at) {
    return at < kRingBytes ? at : at - kRingBytes;
  }
  // The part of this thread of the i-th stage after that of the products.
  __device__ __forceinline__ std::uint32_t place_of(int i) const {
    return shared_ + in_ring(at_ + static_cast<std::uint32_t>(i) * kStageBytes) + threadIdx.x * 16;
  }
  // The end of the copy of the last stage asked for (ptx::Copy16), before the products go to the next one.
  __device__ __forceinline__ void bring_stage() const {
    const std::uint32_t to = place_of(kAsked - 1);
    coming_[0].bring(to);
    coming_[1].bring(to + kStageBytes / 2);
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
        swizzled(shared_ + kDenseTokens + row * 512, row, chunk) + static_cast<std::uint32_t>(quarter) * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ptx::cp_async16(to + static_cast<std::uint32_t>(i) * 32 * 512, from + i * 32 * 16,
                      token + i * 32 < p_.tokens);
  }

  // --- Operands ---

  // Those of the tick t of the current stage; quarter: of the tokens, −1 if the products read none.
  __device__ __forceinline__ void read(int quarter, int t) {
    const unsigned lane = threadIdx.x & 31, row = threadIdx.x / 32 * 16 + lane % 16;
    if (kAsync && quarter >= 0)
      ptx::ldmatrix4(ready_.tokens, swizzled(shared_ + kDenseTokens + row * 512, row, lane / 16) ^
                                        static_cast<std::uint32_t>((4 * quarter + t) * 2 << 4));
    const std::uint32_t w = shared_ + at_ + lane * 16;
#pragma unroll
    for (int i = 0; i < kRead; ++i)
      ready_.w[i] = ptx::lds128(w + static_cast<std::uint32_t>(kRead * t + i) * 512);
  }
  // The operands of the tick t; those of the next one are read. In the last tick of a stage, its operands
  // have been read and the stage that comes two later is there: the warp counts itself in. The others have
  // done as much for the stage before, whose place is taken.
  __device__ __forceinline__ Operands tick(int t, int quarter) {
    const Operands now = ready_;
    const int left = kTicks - 1 - t % kTicks;
    if constexpr (kAsync) {
      if (left == 1) turns_.look();
      if (left == 0) {
        turns_.wait();
        ptx::cp_async_wait<0>();
        turns_.done();
        advance();
      }
    } else {
      // Spread among the products. The warp has then read the stage before to the end.
      if (left == 5) turns_.look();
      if (left == 4) {
        turns_.wait();
        bring_stage();
      }
      if (left == 3) turns_.done();
      if (left == 0) advance();
    }
    read(quarter, (t + 1) % kTicks);
    return now;
  }

  const DenseParams& p_;
  std::uint32_t shared_;
  int last_;  // the end of the parts
  Turns<kThreads, kLate> turns_;
  std::uint32_t at_ = kRingBytes - kAsked * kStageBytes;  // the stage of the products, in the ring
  // The next one to ask for: its part, its run in it, the stages left in this run, its place in memory.
  int asked_, run_ = 0, left_ = 0;
  const uint4* from_ = nullptr;
  int pass_ = 0;  // of the part
  Operands ready_;
  // On an RTX 20: the A fragments of the 256 inputs, the parts of a stage on their way.
  struct {
    std::uint32_t of[kAsync ? 1 : 16][4];
  } rows_;
  ptx::Copy16 coming_[2];
};

// --- The block ---

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// sm_80+ INT8 IMMA.16832.S8 MLP: 2x faster weights & Tensor Core throughput with ~10x better accuracy than
// FP8 E4M3. Each slice of 64 hidden channels is 3 contiguous 8 KB stages (2 for W1, 1 for W2).
class DenseInt8Warp {
 public:
  __device__ __forceinline__ DenseInt8Warp(const DenseParams& p, const Block& block, std::uint32_t shared)
      : p_(p), shared_(shared), last_(block.last), turns_(shared + kDenseTurns), asked_(block.first) {}

  __device__ __forceinline__ Part part_at(int i) const {
    const int4 v = __ldg(reinterpret_cast<const int4*>(p_.parts + i));
    return {v.x, v.y, v.z};
  }

  __device__ __forceinline__ void begin() {
    find();
    if (threadIdx.x < kNormBytes / 16)
      ptx::cp_async16(shared_ + kDenseNorm + threadIdx.x * 16, p_.norm + threadIdx.x, true);
    if (threadIdx.x == 0) ptx::sts128(shared_ + kDenseTurns, make_uint4(0, 0, 0, 0));
#pragma unroll
    for (int i = 0; i < kAsked; ++i) advance();
    ptx::cp_async_wait<1>();
    barrier();
    read(-1, 0);
  }

  __device__ __forceinline__ void read_tokens(int k32) {
    const unsigned lane = threadIdx.x & 31, row = threadIdx.x / 32 * 16 + lane % 16;
    ptx::ldmatrix4(ready_.tokens, swizzled(shared_ + kDenseTokens + row * 256, row, lane / 16) ^
                                      static_cast<std::uint32_t>(k32 << 5));
  }

  // Loads and quantizes 128 tokens × 256 FP16 ([x, message]) into 32 KB swizzled INT8 SMEM with per-token
  // scale in kDenseTokScale. Each 16-lane half-warp handles one entire token (fully coalesced).
  __device__ __forceinline__ void load_tokens(int pass) const {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const unsigned half_id = lane >> 4, chunk = lane & 15;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const unsigned row = warp * 16 + static_cast<unsigned>(step) * 2 + half_id;
      const int tok = pass * kGroup + static_cast<int>(row);
      const bool ok = tok < p_.tokens;
      const std::int64_t off = static_cast<std::int64_t>(tok) * 16 + chunk;
      const uint4 vx = ok ? __ldg(p_.x + off) : make_uint4(0U, 0U, 0U, 0U);
      const uint4 vm = ok ? __ldg(p_.message + off) : make_uint4(0U, 0U, 0U, 0U);
      __half2 top = __hmax2(__hmax2(size(vx.x), size(vx.y)), __hmax2(size(vx.z), size(vx.w)));
      top = __hmax2(top, __hmax2(__hmax2(size(vm.x), size(vm.y)), __hmax2(size(vm.z), size(vm.w))));
      top = __hmax2(top, __hmax2(low(top, top), high(top, top)));
#pragma unroll
      for (int m = 8; m >= 1; m >>= 1) top = __hmax2(top, other(top, m));
      const __half2 by = to_bytes(top);
      const __half2 by_dup = low(by, by);
      const uint2 qx = make_uint2(bytes(vx.x, vx.y, by_dup), bytes(vx.z, vx.w, by_dup));
      const uint2 qm = make_uint2(bytes(vm.x, vm.y, by_dup), bytes(vm.z, vm.w, by_dup));
      const std::uint32_t tx = swizzled(shared_ + kDenseTokens + row * 256, row, chunk >> 1) + ((chunk & 1) << 3);
      const std::uint32_t tm =
          swizzled(shared_ + kDenseTokens + row * 256, row, 8 + (chunk >> 1)) + ((chunk & 1) << 3);
      asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(tx), "r"(qx.x), "r"(qx.y) : "memory");
      asm volatile("st.shared.v2.u32 [%0], {%1,%2};\n" ::"r"(tm), "r"(qm.x), "r"(qm.y) : "memory");
      if (chunk == 0) {
        const float inv = __low2float(by);
        const float s = ptx::inverse_fast(inv);
        asm volatile("st.shared.f32 [%0], %1;\n" ::"r"(shared_ + kDenseTokScale + row * 4), "f"(s) : "memory");
      }
    }
  }

  // Computes slice `slice` of [x, message] · W1 -> GELU -> INT8 h_s8[2][4] + h_scale[2].
  __device__ __forceinline__ void enter_and_gelu(int slice, std::uint32_t (&h_s8)[2][4], float (&h_scale)[2]) {
    std::uint32_t acc[8][4] = {};
#pragma unroll
    for (int t = 0; t < kInt8FirstStages * kTicks; ++t) {
      const Operands now = tick(t, t + 1 < kInt8FirstStages * kTicks ? t + 1 : -1);
      const int k32 = t;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ptx::mma_s8(acc[2 * i], now.tokens, now.w[i].x, now.w[i].y);
        ptx::mma_s8(acc[2 * i + 1], now.tokens, now.w[i].z, now.w[i].w);
      }
      (void)k32;
    }
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const unsigned g = lane >> 2, t = lane & 3;
    float ts[2];
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(ts[0]) : "r"(shared_ + kDenseTokScale + (warp * 16 + g) * 4));
    asm volatile("ld.shared.f32 %0, [%1];\n"
                 : "=f"(ts[1])
                 : "r"(shared_ + kDenseTokScale + (warp * 16 + g + 8) * 4));
    std::uint32_t h16[8][2];
    __half2 top[2] = {resident::as_half2(0U), resident::as_half2(0U)};
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float2 ws = __ldg(reinterpret_cast<const float2*>(p_.w1_scale + slice * kSlice + nt * 8 + t * 2));
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float v0 = static_cast<float>(static_cast<int>(acc[nt][2 * r])) * ts[r] * ws.x;
        const float v1 = static_cast<float>(static_cast<int>(acc[nt][2 * r + 1])) * ts[r] * ws.y;
        const std::uint32_t g16 = gmflow_mlp::gelu_half2(ptx::half2_bits(v0, v1));
        h16[nt][r] = g16;
        top[r] = __hmax2(top[r], size(g16));
      }
    }
    __half2 both = __hmax2(low(top[0], top[1]), high(top[0], top[1]));
    both = __hmax2(both, other(both, 1));
    both = __hmax2(both, other(both, 2));
    const __half2 by = to_bytes(both), of_row[2] = {low(by, by), high(by, by)};
    const float2 inv = __half22float2(by);
    h_scale[0] = ptx::inverse_fast(inv.x);
    h_scale[1] = ptx::inverse_fast(inv.y);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      h_s8[k][0] = bytes(h16[4 * k + 0][0], h16[4 * k + 1][0], of_row[0]);
      h_s8[k][1] = bytes(h16[4 * k + 0][1], h16[4 * k + 1][1], of_row[1]);
      h_s8[k][2] = bytes(h16[4 * k + 2][0], h16[4 * k + 3][0], of_row[0]);
      h_s8[k][3] = bytes(h16[4 * k + 2][1], h16[4 * k + 3][1], of_row[1]);
    }
  }

  // to += (h_s8 · W2) * h_scale for one slice (1 stage = 4 ticks).
  __device__ __forceinline__ void leave(Outputs& to, const std::uint32_t (&h_s8)[2][4],
                                        const float (&h_scale)[2], int next_k32) {
#pragma unroll
    for (int t = 0; t < kInt8LastStages * kTicks; ++t) {
      const Operands now = tick(t, t + 1 < kInt8LastStages * kTicks ? -1 : next_k32);
      const int k = t / 2, half = t & 1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        std::uint32_t acc0[4] = {}, acc1[4] = {};
        ptx::mma_s8(acc0, h_s8[k], now.w[i].x, now.w[i].y);
        ptx::mma_s8(acc1, h_s8[k], now.w[i].z, now.w[i].w);
        const int n0 = 8 * half + 2 * i;
        to.all[n0][0].add(make_float2(static_cast<float>(static_cast<int>(acc0[0])) * h_scale[0],
                                      static_cast<float>(static_cast<int>(acc0[1])) * h_scale[0]));
        to.all[n0][1].add(make_float2(static_cast<float>(static_cast<int>(acc0[2])) * h_scale[1],
                                      static_cast<float>(static_cast<int>(acc0[3])) * h_scale[1]));
        to.all[n0 + 1][0].add(make_float2(static_cast<float>(static_cast<int>(acc1[0])) * h_scale[0],
                                          static_cast<float>(static_cast<int>(acc1[1])) * h_scale[0]));
        to.all[n0 + 1][1].add(make_float2(static_cast<float>(static_cast<int>(acc1[2])) * h_scale[1],
                                          static_cast<float>(static_cast<int>(acc1[3])) * h_scale[1]));
      }
    }
  }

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
      const auto pair = [&](int n) { return o.all[n][r].floats(); };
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
  struct Operands {
    std::uint32_t tokens[4];
    uint4 w[kRead];
  };

  __device__ __forceinline__ void advance() {
    const bool more = asked_ < last_;
    const std::uint32_t to = place_of(kAsked);
    ptx::cp_async16(to, from_, more);
    ptx::cp_async16(to + kStageBytes / 2, from_ + kStageBytes / 32, more);
    ptx::cp_async_commit();
    at_ = in_ring(at_ + kStageBytes);
    if (more && --left_ == 0) {
      ++asked_;
      if (asked_ < last_) find();
    } else if (more) {
      from_ += kStageBytes / 16;
    }
  }
  __device__ __forceinline__ static std::uint32_t in_ring(std::uint32_t at) {
    return at < kRingBytes ? at : at - kRingBytes;
  }
  __device__ __forceinline__ std::uint32_t place_of(int i) const {
    return shared_ + in_ring(at_ + static_cast<std::uint32_t>(i) * kStageBytes) + threadIdx.x * 16;
  }
  __device__ __forceinline__ void find() {
    const Part part = part_at(asked_);
    left_ = (part.to - part.from) * kInt8Stages;
    from_ = p_.weights + static_cast<std::int64_t>(part.from * kInt8Stages) * (kStageBytes / 16) + threadIdx.x;
  }
  __device__ __forceinline__ void read(int k32, int t) {
    const unsigned lane = threadIdx.x & 31;
    if (k32 >= 0) read_tokens(k32);
    const std::uint32_t w = shared_ + at_ + lane * 16;
#pragma unroll
    for (int i = 0; i < kRead; ++i)
      ready_.w[i] = ptx::lds128(w + static_cast<std::uint32_t>(kRead * t + i) * 512);
  }
  __device__ __forceinline__ Operands tick(int t, int next_k32) {
    const Operands now = ready_;
    const int left = kTicks - 1 - t % kTicks;
    if (left == 1) turns_.look();
    if (left == 0) {
      turns_.wait();
      ptx::cp_async_wait<0>();
      turns_.done();
      advance();
    }
    read(next_k32, (t + 1) % kTicks);
    return now;
  }

  const DenseParams& p_;
  std::uint32_t shared_;
  int last_;
  Turns<kThreads, kLate> turns_;
  std::uint32_t at_ = kRingBytes - kAsked * kStageBytes;
  int asked_, left_ = 0;
  const uint4* from_ = nullptr;
  Operands ready_;
};
#endif

static __global__ void __launch_bounds__(kThreads, 1) dense(DenseParams p) {
  extern __shared__ unsigned char memory[];
  const Block block = p.blocks[blockIdx.x];
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  DenseInt8Warp warp(p, block, ptx::smem_u32(memory));
  warp.begin();
  for (int i = block.first; i < block.last; ++i) {
    const Part part = warp.part_at(i);
    warp.load_tokens(part.pass);
    barrier();
    warp.read_tokens(0);
    Outputs o;
    o.clear();
    for (int slice = part.from; slice < part.to; ++slice) {
      std::uint32_t h_s8[2][4];
      float h_scale[2];
      warp.enter_and_gelu(slice, h_s8, h_scale);
      warp.leave(o, h_s8, h_scale, slice + 1 < part.to ? 0 : -1);
    }
    if (i == block.first && block.gives != 0) {
      o.give(p.left);
      if (i + 1 < block.last) barrier();
      continue;
    }
    if (i + 1 == block.last)
      for (int sm = block.take; sm < block.take + block.takes; ++sm) o.take(p.left, sm);
    warp.write(o, part.pass);
    if (i + 1 < block.last) barrier();
  }
#else
  DenseWarp warp(p, block, ptx::smem_u32(memory));
  warp.begin();
  Part part = warp.part_at(block.first), coming = part;
  warp.sit(part.pass);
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
        warp.sit(coming.pass);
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
