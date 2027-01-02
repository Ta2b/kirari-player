// The convolutions the resident Winograd (kernels/conv/winograd.cuh) does not take, direct, in f16: the 3×3
// of stride 2, and the 3×3 of 16 inputs or of eight outputs (docs/cuda-kernels.md).
//
// The weights stay in the registers of one block per SM. The block goes down a strip of the image, one row of
// the input per stage (two at stride 2), and keeps in registers the sums the next rows will finish: a row is
// read once, and no sum goes through memory. The rows come in the background, two stages ahead, into slots of
// shared memory that take turns; the thread that has called a piece of a row applies the activation to it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>
#include <vector>

#include "gpu/nvidia/kernels/conv/bands.h"
#include "gpu/nvidia/kernels/conv/resident.cuh"

namespace kirari::gpu::cuda::strip {

using bands::Reach;
using resident::as_half2;
using resident::as_word;
using resident::Ring;
using resident::Stride;
using resident::within;

// --- Descent ---

// The way of a block through the strips of Span pixels it shares with the others: in each, a stage per row of
// the output, and those the sums need before the first and after the last. In shared memory, written once.
struct Spot {
  int x, y;    // the first pixel of the strip; the row
  bool gives;  // whether the stage finishes rows of the block
};
template <int Span, int Before, int After>
struct Descent {
  static constexpr int kMax = 1024, kBytes = kMax * 4, kTurn = Before + After;
  // Every thread, before a barrier. Returns the stages of the block.
  __device__ __forceinline__ static int write(std::uint32_t* table, int width, int top, int bottom) {
    const auto rows = static_cast<unsigned>(bottom - top);
    const resident::Share own = resident::share((width + Span - 1) / Span * static_cast<int>(rows));
    if (own.count == 0) return 0;
    const unsigned strip = own.first / rows, skipped = own.first - strip * rows;
    const unsigned head = umin(rows - skipped, own.count), rest = own.count - head;
    const unsigned stages = own.count + (1 + (rest + rows - 1) / rows) * kTurn;
    for (unsigned i = threadIdx.x; i < stages; i += blockDim.x) {
      unsigned column = strip, down = i, from = skipped;
      if (i >= head + kTurn) {
        const unsigned j = i - head - kTurn, others = j / (rows + kTurn);
        column += 1 + others;
        down = j - others * (rows + kTurn);
        from = 0;
      }
      table[i] = column << 16 | (top + from + down + kBias - Before) << 1 | (down >= kTurn ? 1U : 0U);
    }
    return static_cast<int>(stages);
  }
  __device__ __forceinline__ static Spot at(const std::uint32_t* table, int i) {
    const std::uint32_t v = table[i];
    return {static_cast<int>(v >> 16) * Span, static_cast<int>(v >> 1 & 0x7fff) - kBias, (v & 1) != 0};
  }
  // The blocks of a launch: one per SM while the table holds its stages.
  static constexpr unsigned blocks(int width, int rows, int sms) {
    const int all = (width + Span - 1) / Span * rows;
    int each = 1;
    while (all / (sms * each) + 1 + (all / (sms * each) / rows + 2) * kTurn > kMax) ++each;
    return static_cast<unsigned>(sms * each);
  }

 private:
  static constexpr int kBias = 8;  // rows above the image stay positive
};

// --- Geometry ---

inline constexpr int kWarps = 8, kThreads = kWarps * 32;

// Cin inputs, Cout outputs per block. Int8: sm_80+ IMMA.16832.S8 path for Cin >= 64.
template <Reach R, int Cin, int Cout, bool Int8 = false>
struct Shape {
  static constexpr bool kHalf = R == Reach::kHalf, kSame = R == Reach::kSame;
  static_assert((Cin == 16 || Cin % 64 == 0) && (kHalf || kSame));
  static_assert(!Int8 || Cin >= 64);
  static constexpr int kIn = Int8 ? Cin / 32 : Cin / 16;  // k steps
  // The shares of the warps that have the same outputs. Eight outputs: a fragment next to the other.
  static constexpr int kShares = Cout == 8 ? kWarps : 1, kGroups = kWarps / kShares;
  static constexpr int kOut = Cout / 8 / kGroups;  // the n8 tiles of a warp
  static_assert(kOut == 1 || kOut == 2);
  static constexpr int kUses = 3;  // the rows of the output a row of the input goes to
  static constexpr int kCols = 3;
  // The fragments of sixteen positions of a warp, as many as the registers and the slots leave room for.
  static constexpr int kFrags = Cin == 16 ? 4 : Cout == 8 || Cin * (kHalf ? 2 : 1) > 192 ? 1 : 2;
  static constexpr int kSpan = 16 * kFrags * kShares;
  static constexpr int kRowsIn = kHalf ? 2 : 1, kColumns = (kHalf ? 2 * kSpan : kSpan + 1) + 1;  // of a slot
  static constexpr int kLate = kHalf ? 1 : 2;               // sums under way from a stage to the next
  static constexpr int kPieces = Cin / 8, kLine = Cin * 2;  // of a pixel: 16 bytes each, bytes
  static constexpr int kSlot = kRowsIn * kColumns * kLine;  // bytes
  static constexpr int kAhead = 2, kSlots = kAhead + 1;
  static constexpr int kTable = kSlots * kSlot;
  using Way = Descent<kSpan, 1, kSame ? 1 : 0>;
  static constexpr int kScaleTable = kTable + Way::kBytes;
  static constexpr int kScaleSlot = Int8 ? ((kRowsIn * kColumns * kIn * 4 + 127) / 128 * 128) : 0;
  static constexpr int kShared = kScaleTable + kSlots * kScaleSlot;
  static constexpr int kCalls = kRowsIn * kColumns * kPieces, kCopies = (kCalls + kThreads - 1) / kThreads;
  static constexpr int kQCalls = kRowsIn * kColumns * kIn, kQCopies = (kQCalls + kThreads - 1) / kThreads;
  static constexpr int kWords = kUses * kCols * kIn * kOut * 2, kFours = (kWords + 3) / 4;
  static constexpr int kSpread = kHalf ? 2 : 1;  // columns of the input between two rows of a fragment
  // Whether the weights leave room for the places of the copies; otherwise each stage works them out again.
  static constexpr bool kKeeps = !Int8 && kWords < 192;
  // Where a slot keeps the piece c of a column: the eight rows an ldmatrix reads on distinct banks.
  __host__ __device__ static constexpr int at(int column, int c) {
    if constexpr (Cin == 16) {
      const int i = 2 * column + c;
      return (i ^ (i >> 3 & 1)) << 4;
    }
    return column * kLine + ((c ^ (column / kSpread & 7)) << 4);
  }
  __host__ __device__ static constexpr int scale_at(int row, int column, int k) {
    return ((row * kColumns + column) * kIn + k) * 4;
  }
};

struct Params {
  const char* in = nullptr;  // halves
  char* out = nullptr;
  Ring in_ring, out_ring;
  Stride in_at, out_at;
  const uint4* w = nullptr;  // pack
  const float* bias = nullptr;
  const float* w_scale = nullptr;  // INT8 per-output-channel weight scale
  int ih = 0, iw = 0, ow = 0;      // zeros around the input
  int y0 = 0, y1 = 0;              // the rows of the output to write
  float in_slope = 1.F, out_slope = 1.F;
};

// --- Kernel ---

struct Frag {
  std::uint32_t r[2];
  __device__ __forceinline__ void clear() { r[0] = r[1] = 0U; }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], const std::uint32_t (&b)[2]) {
    ptx::mma_f16(r, a, b[0], b[1]);
  }
};

// A thread of the block. blockIdx.y: the piece of Cout outputs.
template <Reach R, int Cin, int Cout, bool In, bool Out, bool Int8 = false>
struct Worker {
  using S = Shape<R, Cin, Cout, Int8>;
  const Params& p;
  const std::uint32_t base;
  const int tid;

  struct FragF32 {
    float r[2][2];
    __device__ __forceinline__ void clear() { r[0][0] = r[0][1] = r[1][0] = r[1][1] = 0.F; }
  };
  using AccFrag = std::conditional_t<Int8, FragF32, Frag>;

  __device__ __forceinline__ static float lds_f32(std::uint32_t addr) {
    float r;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(r) : "r"(addr) : "memory");
    return r;
  }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  __device__ __forceinline__ static std::uint32_t quant4_h2(std::uint32_t lo, std::uint32_t hi, __half2 inv) {
    const __half2 bias = __float2half2_rn(1536.F);
    return __byte_perm(as_word(__hfma2(as_half2(lo), inv, bias)), as_word(__hfma2(as_half2(hi), inv, bias)),
                       0x6420);
  }
#endif

  // The thread, and what each step derives from it: kept in registers where the weights leave room, otherwise
  // worked out again, from an identifier the compiler may not take out of the loop.
  struct Self {
    int warp, lane;
    // The first position of the warp.
    __device__ __forceinline__ int left() const { return warp / S::kGroups * (16 * S::kFrags); }
    // The first output of the lane: with two n8 tiles, its four values follow each other.
    __device__ __forceinline__ int channel() const {
      return static_cast<int>(blockIdx.y) * Cout + warp % S::kGroups * S::kOut * 8 +
             (S::kOut == 2 ? 4 : 2) * (lane & 3);
    }
  };
  __device__ __forceinline__ int thread() const {
    int id = tid;
    if constexpr (!S::kKeeps) asm volatile("mov.u32 %0, %1;" : "=r"(id) : "r"(tid));
    return id;
  }
  __device__ __forceinline__ Self self() const {
    const int id = thread();
    return {id >> 5, id & 31};
  }

  // --- Rows of the input ---
  // The copies of a thread: the piece rank of a slot, for each.
  __device__ __forceinline__ static constexpr int rank(int i, int tid) { return i * kThreads + tid; }
  __device__ __forceinline__ static constexpr bool calls(int i, int tid) {
    return i == 0 && S::kCalls >= kThreads ? true : rank(i, tid) < S::kCalls;
  }
  struct Copy {
    std::uint32_t to;  // in the first slot
    unsigned from;     // bytes from the first pixel of its row
  };
  __device__ __forceinline__ Copy copy(int i) const {
    const int id = thread();
    const int line = rank(i, id) / S::kPieces, piece = rank(i, id) % S::kPieces, x = line % S::kColumns;
    return {base + static_cast<std::uint32_t>(line / S::kColumns * S::kColumns * S::kLine + S::at(x, piece)),
            static_cast<unsigned>((x - 1) * p.in_at.pixel + piece * p.in_at.piece)};
  }
  __device__ __forceinline__ void call(const Copy (&copies)[S::kCopies], int slot, Spot s) const {
    const int x0 = S::kSpread * s.x, y0 = S::kRowsIn * s.y;
    const bool inside = x0 > 0 && x0 + S::kColumns - 1 <= p.iw && y0 >= 0 && y0 + S::kRowsIn <= p.ih;
    const auto one = [&](int i) {
      const int line = rank(i, tid) / S::kPieces, row = S::kRowsIn == 1 ? 0 : line / S::kColumns;
      const bool ok = inside || (within(x0 + line % S::kColumns - 1, p.iw) && within(y0 + row, p.ih));
      const Copy mine = S::kKeeps ? copies[i] : copy(i);
      ptx::cp_async16(
          mine.to + static_cast<std::uint32_t>(slot * S::kSlot),
          p.in + static_cast<unsigned long>(p.in_ring.at(y0 + row)) * static_cast<unsigned>(p.in_at.row) +
              static_cast<int>(static_cast<unsigned>(x0 * p.in_at.pixel) + mine.from),
          ok);
    };
    if constexpr (Int8) {
#pragma unroll 1
      for (int i = 0; i < S::kCopies; ++i) {
        if (!calls(i, tid)) break;
        one(i);
      }
    } else {
#pragma unroll
      for (int i = 0; i < S::kCopies; ++i) {
        if (!calls(i, tid)) break;
        one(i);
      }
    }
    ptx::cp_async_commit();
  }
  __device__ __forceinline__ void activate(const Copy (&copies)[S::kCopies], int slot) const {
    if constexpr (Int8) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
      const __half2 slope = __float2half2_rn(p.in_slope);
      const auto maybe_act = [&](std::uint32_t v) -> std::uint32_t {
        return In ? as_word(resident::rectified(as_half2(v), slope)) : v;
      };
      const auto abs2 = [](std::uint32_t v) { return as_half2(v & 0x7fff7fffU); };
      const std::uint32_t sbase = base + static_cast<std::uint32_t>(slot * S::kSlot);
      const std::uint32_t scbase = base + static_cast<std::uint32_t>(S::kScaleTable + slot * S::kScaleSlot);
#pragma unroll 1
      for (int i = 0; i < S::kQCopies; ++i) {
        const int idx = i * kThreads + tid;
        if (idx >= S::kQCalls) break;
        const int line = idx / S::kIn, k = idx - line * S::kIn;
        const int row = S::kRowsIn == 1 ? 0 : line / S::kColumns, x = line - row * S::kColumns;
        const std::uint32_t rbase = sbase + static_cast<std::uint32_t>(row * S::kColumns * S::kLine);
        const std::uint32_t a0 = rbase + static_cast<std::uint32_t>(S::at(x, 4 * k + 0));
        const std::uint32_t a1 = rbase + static_cast<std::uint32_t>(S::at(x, 4 * k + 1));
        const std::uint32_t a2 = rbase + static_cast<std::uint32_t>(S::at(x, 4 * k + 2));
        const std::uint32_t a3 = rbase + static_cast<std::uint32_t>(S::at(x, 4 * k + 3));
        uint4 v0 = ptx::lds128(a0), v1 = ptx::lds128(a1), v2 = ptx::lds128(a2), v3 = ptx::lds128(a3);
        v0 = make_uint4(maybe_act(v0.x), maybe_act(v0.y), maybe_act(v0.z), maybe_act(v0.w));
        v1 = make_uint4(maybe_act(v1.x), maybe_act(v1.y), maybe_act(v1.z), maybe_act(v1.w));
        v2 = make_uint4(maybe_act(v2.x), maybe_act(v2.y), maybe_act(v2.z), maybe_act(v2.w));
        v3 = make_uint4(maybe_act(v3.x), maybe_act(v3.y), maybe_act(v3.z), maybe_act(v3.w));
        __half2 top = __hmax2(__hmax2(abs2(v0.x), abs2(v0.y)), __hmax2(abs2(v0.z), abs2(v0.w)));
        top = __hmax2(top, __hmax2(__hmax2(abs2(v1.x), abs2(v1.y)), __hmax2(abs2(v1.z), abs2(v1.w))));
        top = __hmax2(top, __hmax2(__hmax2(abs2(v2.x), abs2(v2.y)), __hmax2(abs2(v2.z), abs2(v2.w))));
        top = __hmax2(top, __hmax2(__hmax2(abs2(v3.x), abs2(v3.y)), __hmax2(abs2(v3.z), abs2(v3.w))));
        const float2 tf = __half22float2(top);
        const float peak = fmaxf(fmaxf(tf.x, tf.y), 1.F / 256.F);
        const __half2 inv = __float2half2_rn(126.5F * ptx::inverse_fast(peak));
        const float scale = peak * (1.F / 126.5F);
        ptx::sts128(a0, make_uint4(quant4_h2(v0.x, v0.y, inv), quant4_h2(v0.z, v0.w, inv),
                                   quant4_h2(v1.x, v1.y, inv), quant4_h2(v1.z, v1.w, inv)));
        ptx::sts128(a1, make_uint4(quant4_h2(v2.x, v2.y, inv), quant4_h2(v2.z, v2.w, inv),
                                   quant4_h2(v3.x, v3.y, inv), quant4_h2(v3.z, v3.w, inv)));
        asm volatile("st.shared.f32 [%0], %1;" ::"r"(scbase +
                                                     static_cast<std::uint32_t>(S::scale_at(row, x, k))),
                     "f"(scale)
                     : "memory");
      }
#else
      (void)copies;
      (void)slot;
#endif
    } else if constexpr (In) {
      const __half2 slope = __float2half2_rn(p.in_slope);
      const auto bent = [&](std::uint32_t v) { return as_word(resident::rectified(as_half2(v), slope)); };
#pragma unroll
      for (int i = 0; i < S::kCopies; ++i) {
        if (!calls(i, tid)) break;
        const Copy mine = S::kKeeps ? copies[i] : copy(i);
        const std::uint32_t at = mine.to + static_cast<std::uint32_t>(slot * S::kSlot);
        const uint4 v = ptx::lds128(at);
        ptx::sts128(at, make_uint4(bent(v.x), bent(v.y), bent(v.z), bent(v.w)));
      }
    }
  }

  // --- Weights ---
  using Weights = std::uint32_t[S::kUses][S::kCols][S::kIn][S::kOut][2];
  __device__ __forceinline__ void weights(Weights& w) const {
    const uint4* const from = p.w + static_cast<std::size_t>(blockIdx.y) * (S::kFours * kThreads) + tid;
    std::uint32_t* const to = &w[0][0][0][0][0];
#pragma unroll
    for (int i = 0; i < S::kFours; ++i) {
      const uint4 v = __ldg(from + i * kThreads);
      to[4 * i] = v.x;
      to[4 * i + 1] = v.y;
      if (4 * i + 2 < S::kWords) {
        to[4 * i + 2] = v.z;
        to[4 * i + 3] = v.w;
      }
    }
  }
  __device__ __forceinline__ std::uint32_t bias(int o) const {
    const float* const from = p.bias + self().channel() + 2 * o;
    return as_word(__floats2half2_rn(__ldg(from), __ldg(from + 1)));
  }
  __device__ __forceinline__ float2 w_scale(int o) const {
    const float* const from = p.w_scale + self().channel() + 2 * o;
    return make_float2(__ldg(from), __ldg(from + 1));
  }

  // --- Sums ---
  using Late = AccFrag[S::kLate][S::kOut];
  __device__ __forceinline__ void sums(AccFrag (&done)[S::kOut], Late& late, const Weights& w,
                                       std::uint32_t v, int slot, int f) const {
    const Self me = self();
    constexpr int kAccRows = S::kHalf ? 2 : S::kUses;
    AccFrag sum[kAccRows][S::kOut];
#pragma unroll
    for (int u = 0; u < kAccRows; ++u)
#pragma unroll
      for (int o = 0; o < S::kOut; ++o)
        if (u < S::kLate)
          sum[u][o] = late[u][o];
        else
          sum[u][o].clear();
    const std::uint32_t scbase = base + static_cast<std::uint32_t>(S::kScaleTable + slot * S::kScaleSlot);
    constexpr std::uint32_t kS1Off = static_cast<std::uint32_t>(8 * S::kSpread * S::kIn * 4);
#pragma unroll
    for (int k = 0; k < S::kIn; ++k)
#pragma unroll
      for (int r = 0; r < S::kRowsIn; ++r)
#pragma unroll
        for (int c = 0; c < S::kCols; ++c) {
          std::uint32_t a[4];
          const int x = S::kSpread * (me.left() + 16 * f + (me.lane & 15)) + c;
          const int piece_c = Int8 ? (4 * k + (me.lane >> 4)) : (2 * k + (me.lane >> 4));
          ptx::ldmatrix4(a, v + static_cast<std::uint32_t>(r * S::kColumns * S::kLine + S::at(x, piece_c)));
          float s0 = 1.F, s1 = 1.F;
          if constexpr (Int8) {
            const int x_g = S::kSpread * (me.left() + 16 * f + (me.lane >> 2)) + c;
            const std::uint32_t s_addr = scbase + static_cast<std::uint32_t>(S::scale_at(r, x_g, k));
            s0 = lds_f32(s_addr);
            s1 = lds_f32(s_addr + kS1Off);
          }
#pragma unroll
          for (int u = 0; u < S::kUses; ++u) {
            if (S::kHalf && (u == 1) != (r == 0)) continue;
            const int dst = S::kHalf ? (u == 2 ? 1 : 0) : u;
#pragma unroll
            for (int o = 0; o < S::kOut; ++o) {
              if constexpr (Int8) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
                std::uint32_t d[4] = {0U, 0U, 0U, 0U};
                ptx::mma_s8(d, a, w[u][c][k][o][0], w[u][c][k][o][1]);
                sum[dst][o].r[0][0] = fmaf(static_cast<float>(static_cast<int>(d[0])), s0, sum[dst][o].r[0][0]);
                sum[dst][o].r[0][1] = fmaf(static_cast<float>(static_cast<int>(d[1])), s0, sum[dst][o].r[0][1]);
                sum[dst][o].r[1][0] = fmaf(static_cast<float>(static_cast<int>(d[2])), s1, sum[dst][o].r[1][0]);
                sum[dst][o].r[1][1] = fmaf(static_cast<float>(static_cast<int>(d[3])), s1, sum[dst][o].r[1][1]);
#endif
              } else {
                sum[dst][o].mma(a, w[u][c][k][o]);
              }
            }
          }
        }
#pragma unroll
    for (int o = 0; o < S::kOut; ++o) {
      done[o] = sum[0][o];
#pragma unroll
      for (int i = 0; i < S::kLate; ++i) late[i][o] = sum[kAccRows - S::kLate + i][o];
    }
  }

  __device__ __forceinline__ void store(const AccFrag (&done)[S::kOut], const std::uint32_t (&b)[S::kOut],
                                        Spot s, int f) const {
    const Self me = self();
    const int x = s.x + me.left() + 16 * f + (me.lane >> 2), line = S::kSame ? s.y - 1 : s.y;
    const __half2 slope = __float2half2_rn(p.out_slope);
    const auto row = [&](bool whole) {
      char* const first =
          p.out + static_cast<unsigned long>(p.out_ring.at(line)) * static_cast<unsigned>(p.out_at.row) +
          static_cast<unsigned>(x * p.out_at.pixel + me.channel() / 8 * p.out_at.piece +
                                me.channel() % 8 * 2);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        std::uint32_t v[S::kOut];
#pragma unroll
        for (int o = 0; o < S::kOut; ++o) {
          __half2 sum;
          if constexpr (Int8) {
            const float2 bf = __half22float2(as_half2(bias(o)));
            const float2 ws = w_scale(o);
            sum = ptx::to_half2(fmaf(done[o].r[h][0], ws.x, bf.x), fmaf(done[o].r[h][1], ws.y, bf.y));
          } else {
            sum = __hadd2(as_half2(done[o].r[h]), as_half2(b[o]));
          }
          v[o] = as_word(Out ? resident::rectified(sum, slope) : sum);
        }
        if (!whole && (line < p.y0 || line >= p.y1 || x + 8 * h >= p.ow)) continue;
        char* const to = first + static_cast<unsigned>(h * 8 * p.out_at.pixel);
        if constexpr (S::kOut == 2)
          *reinterpret_cast<uint2*>(to) = make_uint2(v[0], v[1]);
        else
          *reinterpret_cast<std::uint32_t*>(to) = v[0];
      }
    };
    if (line >= p.y0 && line < p.y1 && s.x + S::kSpan <= p.ow)
      row(true);
    else
      row(false);
  }
};

template <Reach R, int Cin, int Cout, bool In, bool Out, bool Int8 = false>
__global__ void __launch_bounds__(kThreads, 1) convolution(Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  if constexpr (Int8) {
    (void)p;
    return;
  }
#endif
  using S = Shape<R, Cin, Cout, Int8>;
  using W = Worker<R, Cin, Cout, In, Out, Int8>;
  extern __shared__ __align__(128) unsigned char raw[];
  auto* const table = reinterpret_cast<std::uint32_t*>(raw + S::kTable);
  const W worker{p, ptx::smem_u32(raw), static_cast<int>(threadIdx.x)};
  const int stages = S::Way::write(table, p.ow, p.y0, p.y1);
  if (stages == 0) return;
  __syncthreads();

  typename W::Copy copies[S::kCopies];
#pragma unroll
  for (int i = 0; i < S::kCopies; ++i)
    if (S::kKeeps) copies[i] = worker.copy(i);
#pragma unroll
  for (int i = 0; i < S::kAhead; ++i)
    if (i < stages) worker.call(copies, i, S::Way::at(table, i));
  typename W::Weights w;
  worker.weights(w);
  std::uint32_t b[S::kOut];
  if constexpr (!Int8)
#pragma unroll
    for (int o = 0; o < S::kOut; ++o) b[o] = worker.bias(o);
  typename W::Late late[S::kFrags];
#pragma unroll
  for (auto& f : late)
#pragma unroll
    for (auto& row : f)
#pragma unroll
      for (typename W::AccFrag& v : row) v.clear();
  if (stages > S::kAhead - 1)
    ptx::cp_async_wait<S::kAhead - 1>();
  else
    ptx::cp_async_wait<0>();
  if constexpr (Int8) __syncthreads();
  worker.activate(copies, 0);
  __syncthreads();

  int slot = 0;
#pragma unroll 1
  for (int s = 0; s < stages; ++s) {
    const int next = slot == S::kSlots - 1 ? 0 : slot + 1;
    // The slot read in the stage before takes the row two stages ahead.
    const bool more = s + S::kAhead < stages;
    if (more) worker.call(copies, slot == 0 ? S::kSlots - 1 : slot - 1, S::Way::at(table, s + S::kAhead));
    const Spot now = S::Way::at(table, s);
    const std::uint32_t v = worker.base + static_cast<std::uint32_t>(slot * S::kSlot);
#pragma unroll
    for (int f = 0; f < S::kFrags; ++f) {
      typename W::AccFrag done[S::kOut];
      worker.sums(done, late[f], w, v, slot, f);
      if (now.gives) worker.store(done, b, now, f);
    }
    if (more)
      ptx::cp_async_wait<S::kAhead - 1>();
    else
      ptx::cp_async_wait<0>();
    if constexpr (Int8) __syncthreads();
    if (s + 1 < stages) worker.activate(copies, next);
    __syncthreads();
    slot = next;
  }
}

using Kernel = void (*)(Params);
template <Reach R, int Cin, int Cout, bool Int8 = false>
Kernel kernel(bool in, bool out) {
  static constexpr Kernel kernels[2][2]{
      {convolution<R, Cin, Cout, false, false, Int8>, convolution<R, Cin, Cout, false, true, Int8>},
      {convolution<R, Cin, Cout, true, false, Int8>, convolution<R, Cin, Cout, true, true, Int8>}};
  return kernels[in][out];
}

// --- Weights ---

// The weights weight(output, tap, input) of so many pieces of Cout outputs, tap = 3 · row + column.
template <Reach R, int Cin, int Cout, class Weight>
inline std::vector<std::uint32_t> pack(const Weight& weight, int pieces) {
  using S = Shape<R, Cin, Cout, false>;
  std::vector<std::uint32_t> out(static_cast<std::size_t>(pieces) * S::kFours * kThreads * 4);
  // The tap by which a row of the input goes to its use u, at the column c.
  const auto tap = [](int u, int c) { return (2 - u) * 3 + c; };
  for (int piece = 0; piece < pieces; ++piece)
    for (int tid = 0; tid < kThreads; ++tid) {
      const int warp = tid >> 5, lane = tid & 31, n = lane >> 2;
      const int first = piece * Cout + warp % S::kGroups * S::kOut * 8;
      std::uint32_t* const to =
          out.data() + (static_cast<std::size_t>(piece) * S::kFours * kThreads + tid) * 4;
      int word = 0;
      for (int u = 0; u < S::kUses; ++u)
        for (int c = 0; c < S::kCols; ++c)
          for (int k = 0; k < S::kIn; ++k)
            for (int o = 0; o < S::kOut; ++o)
              for (int i = 0; i < 2; ++i, ++word) {
                const int channel = first + (S::kOut == 2 ? 4 * (n / 2) + 2 * o + n % 2 : n);
                const int input = 16 * k + 2 * (lane & 3) + 8 * i;
                const std::uint32_t low = weight(channel, tap(u, c), input);
                const std::uint32_t high = weight(channel, tap(u, c), input + 1);
                to[static_cast<std::size_t>(word / 4) * kThreads * 4 + word % 4] = low | high << 16U;
              }
    }
  return out;
}

template <Reach R, int Cin, int Cout, class WeightF32>
inline std::vector<std::uint32_t> pack_int8(const WeightF32& weight, int pieces,
                                            std::vector<float>& w_scales) {
  using S = Shape<R, Cin, Cout, true>;
  const int total_out = pieces * Cout;
  w_scales.assign(static_cast<std::size_t>(total_out), 1.F);
  for (int o = 0; o < total_out; ++o) {
    float peak = 0.F;
    for (int t = 0; t < 9; ++t)
      for (int c = 0; c < Cin; ++c) peak = std::max(peak, std::abs(weight(o, t, c)));
    w_scales[static_cast<std::size_t>(o)] = peak > 0.F ? (peak / 127.F) : 1.F;
  }
  const auto q8 = [&](int o, int t, int c) -> std::uint32_t {
    const float v = weight(o, t, c) / w_scales[static_cast<std::size_t>(o)];
    return static_cast<std::uint8_t>(std::clamp(static_cast<long>(std::lround(v)), -127L, 127L));
  };
  std::vector<std::uint32_t> out(static_cast<std::size_t>(pieces) * S::kFours * kThreads * 4);
  const auto tap = [](int u, int c) { return (2 - u) * 3 + c; };
  for (int piece = 0; piece < pieces; ++piece)
    for (int tid = 0; tid < kThreads; ++tid) {
      const int warp = tid >> 5, lane = tid & 31, n = lane >> 2;
      const int first = piece * Cout + warp % S::kGroups * S::kOut * 8;
      std::uint32_t* const to =
          out.data() + (static_cast<std::size_t>(piece) * S::kFours * kThreads + tid) * 4;
      int word = 0;
      for (int u = 0; u < S::kUses; ++u)
        for (int c = 0; c < S::kCols; ++c)
          for (int k = 0; k < S::kIn; ++k)
            for (int o = 0; o < S::kOut; ++o)
              for (int i = 0; i < 2; ++i, ++word) {
                const int channel = first + (S::kOut == 2 ? 4 * (n / 2) + 2 * o + n % 2 : n);
                const int input = 32 * k + 4 * (lane & 3) + 16 * i;
                const int t = tap(u, c);
                to[static_cast<std::size_t>(word / 4) * kThreads * 4 + word % 4] =
                    q8(channel, t, input) | (q8(channel, t, input + 1) << 8U) |
                    (q8(channel, t, input + 2) << 16U) | (q8(channel, t, input + 3) << 24U);
              }
    }
  return out;
}

}  // namespace kirari::gpu::cuda::strip
