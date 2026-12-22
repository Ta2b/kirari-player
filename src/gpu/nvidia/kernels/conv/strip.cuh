// The convolutions the resident Winograd (kernels/conv/winograd.cuh) does not take, direct, in f16: the 3×3
// of stride 2, the 4×4 transposed of stride 2, and the 3×3 of 16 inputs or of eight outputs
// (docs/engines.md).
//
// The weights stay in the registers of one block per SM. The block goes down a strip of the image, one row of
// the input per stage (two at stride 2), and keeps in registers the sums the next rows will finish: a row is
// read once, and no sum goes through memory. The rows come in the background, two stages ahead, into slots of
// shared memory that take turns; the thread that has called a piece of a row applies the activation to it.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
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
// units (what a row of the input finishes), and those the sums need before the first and after the last. In
// shared memory, written once.
struct Spot {
  int x, y;    // the first pixel of the strip; the row of units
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

// Cin inputs, Cout outputs per block.
template <Reach R, int Cin, int Cout>
struct Shape {
  static constexpr bool kDouble = R == Reach::kDouble, kHalf = R == Reach::kHalf, kSame = R == Reach::kSame;
  static_assert((Cin == 16 || Cin % 64 == 0) && (kDouble || kHalf || kSame));
  static constexpr int kIn = Cin / 16;  // k steps
  // The shares of the warps that have the same outputs. Transposed: the even columns of the output, and the
  // odd ones. Eight outputs: a fragment next to the other.
  static constexpr int kShares = kDouble ? 2 : Cout == 8 ? kWarps : 1, kGroups = kWarps / kShares;
  static constexpr int kOut = Cout / 8 / kGroups;  // the n8 tiles of a warp
  static_assert(kOut == 1 || kOut == 2);
  static constexpr int kUses = kDouble ? 4 : 3;  // the rows of units a row of the input goes to
  static constexpr int kCols = kDouble ? 2 : 3;
  // The fragments of sixteen positions of a warp, as many as the registers and the slots leave room for.
  static constexpr int kFrags = Cin == 16 ? 4 : Cout == 8 || Cin * (kHalf ? 2 : 1) > 192 ? 1 : 2;
  static constexpr int kSpan = 16 * kFrags * (kDouble ? 1 : kShares);
  static constexpr int kRowsIn = kHalf ? 2 : 1, kColumns = (kHalf ? 2 * kSpan : kSpan + 1) + 1;  // of a slot
  static constexpr int kGives = kDouble ? 2 : 1;            // rows of the output a stage finishes
  static constexpr int kLate = kHalf ? 1 : 2;               // sums under way from a stage to the next
  static constexpr int kPieces = Cin / 8, kLine = Cin * 2;  // of a pixel: 16 bytes each, bytes
  static constexpr int kSlot = kRowsIn * kColumns * kLine;  // bytes
  static constexpr int kAhead = 2, kSlots = kAhead + 1;
  static constexpr int kTable = kSlots * kSlot;
  using Way = Descent<kSpan, 1, kSame ? 1 : 0>;
  static constexpr int kShared = kTable + Way::kBytes;
  static constexpr int kCalls = kRowsIn * kColumns * kPieces, kCopies = (kCalls + kThreads - 1) / kThreads;
  static constexpr int kWords = kUses * kCols * kIn * kOut * 2, kFours = (kWords + 3) / 4;
  static constexpr int kSpread = kHalf ? 2 : 1;  // columns of the input between two rows of a fragment
  // Whether the weights leave room for the places of the copies; otherwise each stage works them out again.
  static constexpr bool kKeeps = kWords < 192;
  // Where a slot keeps the piece c of a column: the eight rows an ldmatrix reads on distinct banks.
  __host__ __device__ static constexpr int at(int column, int c) {
    if constexpr (Cin == 16) {
      const int i = 2 * column + c;
      return (i ^ (i >> 3 & 1)) << 4;
    }
    return column * kLine + ((c ^ (column / kSpread & 7)) << 4);
  }
};

struct Params {
  const char* in = nullptr;  // halves
  char* out = nullptr;
  Ring in_ring, out_ring;
  Stride in_at, out_at;
  const uint4* w = nullptr;  // pack
  const float* bias = nullptr;
  int ih = 0, iw = 0, ow = 0;  // zeros around the input
  int y0 = 0, y1 = 0;          // the rows of the output to write
  float in_slope = 1.F, out_slope = 1.F;
};

// The rows of units of a launch: rows of the output; transposed, the row y of the input is that of the rows
// 2y − 1 and 2y of the output.
struct Units {
  int top, bottom;
};
template <class S>
__host__ __device__ constexpr Units units(int y0, int y1) {
  return S::kDouble ? Units{(y0 + 1) >> 1, (y1 >> 1) + 1} : Units{y0, y1};
}
template <class S>
__host__ __device__ constexpr int across(const Params& p) {
  return S::kDouble ? p.iw : p.ow;
}

// --- Kernel ---

struct Frag {
  std::uint32_t r[2];
  __device__ __forceinline__ void clear() { r[0] = r[1] = 0U; }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], const std::uint32_t (&b)[2]) {
    ptx::mma_f16(r, a, b[0], b[1]);
  }
};

// A thread of the block. blockIdx.y: the piece of Cout outputs.
template <Reach R, int Cin, int Cout, bool In, bool Out>
struct Worker {
  using S = Shape<R, Cin, Cout>;
  const Params& p;
  const std::uint32_t base;
  const int tid;

  // The thread, and what each step derives from it: kept in registers where the weights leave room, otherwise
  // worked out again, from an identifier the compiler may not take out of the loop.
  struct Self {
    int warp, lane;
    // The parity of the columns of the output, the first position of the warp.
    __device__ __forceinline__ int column() const { return S::kDouble ? warp / S::kGroups : 0; }
    __device__ __forceinline__ int left() const {
      return S::kDouble ? 0 : warp / S::kGroups * (16 * S::kFrags);
    }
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
#pragma unroll
    for (int i = 0; i < S::kCopies; ++i) {
      if (!calls(i, tid)) break;
      const int line = rank(i, tid) / S::kPieces, row = S::kRowsIn == 1 ? 0 : line / S::kColumns;
      const bool ok = inside || (within(x0 + line % S::kColumns - 1, p.iw) && within(y0 + row, p.ih));
      const Copy mine = S::kKeeps ? copies[i] : copy(i);
      ptx::cp_async16(
          mine.to + static_cast<std::uint32_t>(slot * S::kSlot),
          p.in + static_cast<unsigned long>(p.in_ring.at(y0 + row)) * static_cast<unsigned>(p.in_at.row) +
              static_cast<int>(static_cast<unsigned>(x0 * p.in_at.pixel) + mine.from),
          ok);
    }
    ptx::cp_async_commit();
  }
  __device__ __forceinline__ void activate(const Copy (&copies)[S::kCopies], int slot) const {
    if constexpr (In) {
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

  // --- Sums ---
  // The row in v goes to kUses rows of units. Same size: it finishes the one above, continues its own, begins
  // the one below. Stride 2: its two rows finish theirs, the second begins the next. Transposed: it finishes
  // the rows 2y − 1 and 2y of the output, begins 2y + 1 and 2y + 2.
  using Late = Frag[S::kLate][S::kOut];
  __device__ __forceinline__ void sums(Frag (&done)[S::kGives][S::kOut], Late& late, const Weights& w,
                                       std::uint32_t v, int f) const {
    const Self me = self();
    Frag sum[S::kUses][S::kOut];
#pragma unroll
    for (int u = 0; u < S::kUses; ++u)
#pragma unroll
      for (int o = 0; o < S::kOut; ++o)
        if (u < S::kLate)
          sum[u][o] = late[u][o];
        else
          sum[u][o].clear();
#pragma unroll
    for (int k = 0; k < S::kIn; ++k)
#pragma unroll
      for (int r = 0; r < S::kRowsIn; ++r)
#pragma unroll
        for (int c = 0; c < S::kCols; ++c) {
          std::uint32_t a[4];
          const int x = S::kSpread * (me.left() + 16 * f + (me.lane & 15)) + c + me.column();
          ptx::ldmatrix4(a, v + static_cast<std::uint32_t>(r * S::kColumns * S::kLine +
                                                           S::at(x, 2 * k + (me.lane >> 4))));
#pragma unroll
          for (int u = 0; u < S::kUses; ++u) {
            if (S::kHalf && (u == 1) != (r == 0)) continue;
#pragma unroll
            for (int o = 0; o < S::kOut; ++o) sum[S::kHalf && u == 1 ? 0 : u][o].mma(a, w[u][c][k][o]);
          }
        }
#pragma unroll
    for (int o = 0; o < S::kOut; ++o) {
#pragma unroll
      for (int e = 0; e < S::kGives; ++e) done[e][o] = sum[e][o];
#pragma unroll
      for (int i = 0; i < S::kLate; ++i) late[i][o] = sum[S::kUses - S::kLate + i][o];
    }
  }

  __device__ __forceinline__ void store(const Frag (&done)[S::kGives][S::kOut],
                                        const std::uint32_t (&b)[S::kOut], Spot s, int f) const {
    const Self me = self();
    const int width = across<S>(p), x = s.x + me.left() + 16 * f + (me.lane >> 2);
    const int line = S::kDouble ? 2 * s.y - 1 : S::kSame ? s.y - 1 : s.y;
    const __half2 slope = __float2half2_rn(p.out_slope);
    const auto rows = [&](bool whole) {
#pragma unroll
      for (int e = 0; e < S::kGives; ++e) {
        char* const row =
            p.out +
            static_cast<unsigned long>(p.out_ring.at(line + e)) * static_cast<unsigned>(p.out_at.row) +
            static_cast<unsigned>((S::kDouble ? 2 * x + me.column() : x) * p.out_at.pixel +
                                  me.channel() / 8 * p.out_at.piece + me.channel() % 8 * 2);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          std::uint32_t v[S::kOut];
#pragma unroll
          for (int o = 0; o < S::kOut; ++o) {
            const __half2 sum = __hadd2(as_half2(done[e][o].r[h]), as_half2(b[o]));
            v[o] = as_word(Out ? resident::rectified(sum, slope) : sum);
          }
          if (!whole && (line + e < p.y0 || line + e >= p.y1 || x + 8 * h >= width)) continue;
          char* const to = row + static_cast<unsigned>(h * 8 * (S::kDouble ? 2 : 1) * p.out_at.pixel);
          if constexpr (S::kOut == 2)
            *reinterpret_cast<uint2*>(to) = make_uint2(v[0], v[1]);
          else
            *reinterpret_cast<std::uint32_t*>(to) = v[0];
        }
      }
    };
    if (line >= p.y0 && line + S::kGives <= p.y1 && s.x + S::kSpan <= width)
      rows(true);
    else
      rows(false);
  }
};

template <Reach R, int Cin, int Cout, bool In, bool Out>
__global__ void __launch_bounds__(kThreads, 1) convolution(Params p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor the registers to spare
  using S = Shape<R, Cin, Cout>;
  using W = Worker<R, Cin, Cout, In, Out>;
  extern __shared__ __align__(128) unsigned char raw[];
  auto* const table = reinterpret_cast<std::uint32_t*>(raw + S::kTable);
  const W worker{p, ptx::smem_u32(raw), static_cast<int>(threadIdx.x)};
  const Units rows = units<S>(p.y0, p.y1);
  const int stages = S::Way::write(table, across<S>(p), rows.top, rows.bottom);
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
#pragma unroll
  for (int o = 0; o < S::kOut; ++o) b[o] = worker.bias(o);
  typename W::Late late[S::kFrags];
#pragma unroll
  for (auto& f : late)
#pragma unroll
    for (auto& row : f)
#pragma unroll
      for (Frag& v : row) v.clear();
  if (stages > S::kAhead - 1)
    ptx::cp_async_wait<S::kAhead - 1>();
  else
    ptx::cp_async_wait<0>();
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
      Frag done[S::kGives][S::kOut];
      worker.sums(done, late[f], w, v, f);
      if (now.gives) worker.store(done, b, now, f);
    }
    if (more)
      ptx::cp_async_wait<S::kAhead - 1>();
    else
      ptx::cp_async_wait<0>();
    if (s + 1 < stages) worker.activate(copies, next);
    __syncthreads();
    slot = next;
  }
#endif
}

using Kernel = void (*)(Params);
template <Reach R, int Cin, int Cout>
Kernel kernel(bool in, bool out) {
  static constexpr Kernel kernels[2][2]{
      {convolution<R, Cin, Cout, false, false>, convolution<R, Cin, Cout, false, true>},
      {convolution<R, Cin, Cout, true, false>, convolution<R, Cin, Cout, true, true>}};
  return kernels[in][out];
}

// --- Weights ---

// The weights weight(output, tap, input) of so many pieces of Cout outputs: 3×3, tap = 3 · row + column;
// transposed, tap = 4 · row + column of the kernel that spreads an input over the output.
template <Reach R, int Cin, int Cout, class Weight>
inline std::vector<std::uint32_t> pack(const Weight& weight, int pieces) {
  using S = Shape<R, Cin, Cout>;
  std::vector<std::uint32_t> out(static_cast<std::size_t>(pieces) * S::kFours * kThreads * 4);
  // The tap by which a row of the input goes to its use u, at the column c.
  const auto tap = [](int u, int c, int column) {
    // The output (2y + py, 2x + px) reads the input (y + py − 1 + ty, x + px − 1 + tx) with the weight
    // (3 − py − 2 · ty, 3 − px − 2 · tx).
    if (S::kDouble) return (3 - (u + 1) % 2 - 2 * (u < 2 ? 1 : 0)) * 4 + (3 - column - 2 * c);
    if (S::kHalf) return (u == 0 ? 2 : u == 1 ? 1 : 0) * 3 + c;
    return (2 - u) * 3 + c;
  };
  for (int piece = 0; piece < pieces; ++piece)
    for (int tid = 0; tid < kThreads; ++tid) {
      const int warp = tid >> 5, lane = tid & 31, n = lane >> 2;
      const int column = S::kDouble ? warp / S::kGroups : 0;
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
                const std::uint32_t low = weight(channel, tap(u, c, column), input);
                const std::uint32_t high = weight(channel, tap(u, c, column), input + 1);
                to[static_cast<std::size_t>(word / 4) * kThreads * 4 + word % 4] = low | high << 16U;
              }
    }
  return out;
}

}  // namespace kirari::gpu::cuda::strip
