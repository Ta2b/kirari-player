// Sections: Geometry; Parameters; Block; Between the warps; Image; Features; Loop; The image as it is;
// Weights.
//
// The encoder of an image that RIFE, DistilDRBA and TemporalFix share: a 3 × 3 convolution of stride 2 from
// the three colours to sixteen channels, two that keep them, then the network's own last layer. One launch
// makes the four: between two layers, only a few rows exist, in the shared memory of a block.
//
// A block keeps all the weights in the registers of each of its warps, and goes down strips of 128 columns,
// one row of the features a step. Each warp makes sixteen columns of every layer: the row v of the first, v
// - 2 of the second, v - 4 of the third, and what the last one makes of the row v - 5. A row of inputs is
// read once: a warp adds it at once to the three rows of outputs that take it.
//
// Net, the network, gives the colours to the first layer and takes the third one's outputs
// (nets/rife/encoder.cu).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>
#include <span>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/texel.cuh"
#include "gpu/nvidia/kernels/texel.h"

namespace kirari::gpu::cuda::encoder {

using conv_native::Acc;
using conv_native::Frag;
using resident::as_half2;
using resident::as_word;
using resident::sts64;
using resident::within;
using residual::over;

// --- Geometry ---

inline constexpr int kWarps = 8, kThreads = kWarps * 32;
inline constexpr int kTile = 16, kAcross = kWarps * kTile;  // columns of a warp, of a strip
// The layers after the first lose three columns on each side, and need three rows more.
inline constexpr int kEdge = 4, kUseful = kAcross - 2 * kEdge, kMore = 3;
inline constexpr int kChannels = 16, kPixel = kChannels * 2;  // bytes

// Shared memory: rows of each layer, with a column on each side, then rows of the image by twos, for one of
// the features. The sixteen bytes of a feature there: red and green of the pixel before its two, the blues of
// this one and of the one before it, then red and green of its first pixel and of its second.
inline constexpr int kRow = (kAcross + 2) * kPixel;
inline constexpr int kTwo = 16, kImageRow = (kAcross + 1) * kTwo;
inline constexpr int kFirst = 2, kSecond = 2, kThird = 4, kImage = 4;
inline constexpr int kSecondAt = kFirst * kRow, kThirdAt = kSecondAt + kSecond * kRow;
inline constexpr int kImageAt = kThirdAt + kThird * kRow, kShared = kImageAt + kImage * 2 * kImageRow;

// The rows of the image come to the L2 this many units before a block asks them: a wait on the card's memory
// would stop its products.
inline constexpr int kSoon = 2;

// --- Parameters ---

struct Params {
  const char* in = nullptr;  // three planes of halves
  long in_plane = 0;         // bytes from a plane to the next, from a row to the next
  int in_row = 0;
  // Where the image is in what the network reads, in features, zeros around it.
  int top = 0, left = 0, rows = 0, columns = 0;
  std::uint32_t* colours = nullptr;  // the texels of the image, in rows of texel_row(2 · width)
  int height = 0, width = 0;         // of the features: half of the image's
  // The rows of all the strips, from the left one: each has a row of zeros above it, as the convolutions
  // want outside the image.
  int units = 0;
  unsigned by_rows = 0;      // residual::inverse(height + 1)
  const uint4* w = nullptr;  // pack
  float slope = 1.F;         // at most 1
};
inline void cut(Params& p, int height, int width) {
  p.height = p.rows = height;
  p.width = p.columns = width;
  p.units = (height + 1) * ((width + kUseful - 1) / kUseful);
  p.by_rows = residual::inverse(height + 1);
}

// --- Block ---

// Two pixels next to each other.
struct Two {
  std::uint32_t r, g, b;
};

// The words of the weights of a lane: the common ones, then those of the network, which it loads by four.
inline constexpr int kOneAt = 0, kSameAt = 8, kBiasAt = kSameAt + 72, kLastAt = kBiasAt + 6;
constexpr int lines(int more) {
  return (kLastAt + more + 3) / 4;
}
template <int More>
struct Held {
  std::uint32_t of[4 * lines(More)];
  __device__ __forceinline__ std::uint32_t operator[](int at) const { return of[at]; }
};
// The features that the products of a warp read: its columns, then those at their right by one and by two,
// from the one before them.
using Columns = std::uint32_t[3][4];

template <class Net>
struct Worker {
  // The first layer sums in f32: the products of its colours, all positive, cancel each other the most.
  using First = Frag<Acc::kF32>;
  using Sum = Frag<Acc::kF16>;
  using Held = encoder::Held<Net::kWords>;
  static constexpr int kLines = lines(Net::kWords);

  const typename Net::Params& p;
  const std::uint32_t base;
  const int warp, lane;
  int first = 0, count = 0;  // the units of the block

  __device__ __forceinline__ Worker(const typename Net::Params& params, unsigned char* raw)
      : p(params),
        base(ptx::smem_u32(raw)),
        warp(static_cast<int>(threadIdx.x) >> 5),
        lane(static_cast<int>(threadIdx.x) & 31) {
    const resident::Share mine = resident::share(p.units);
    first = static_cast<int>(mine.first);
    count = static_cast<int>(mine.count);
  }

  // A unit in the image: its strip and its row there, -1 for the zeros.
  struct Spot {
    int strip, y;
  };
  __device__ __forceinline__ Spot spot(int i) const {
    const int from = max(i, 0), strip = over(from, p.by_rows);
    return {strip, from - strip * (p.height + 1) - 1};
  }
  // The column of the image under the column x of the block.
  __device__ __forceinline__ static int column(int strip, int x) { return strip * kUseful - kEdge + x; }
  // The same number, which the compiler keeps in a register instead of finding it again at each step.
  __device__ __forceinline__ static int held(int v) {
    asm volatile("" : "+r"(v));
    return v;
  }
  // Whether the block gives the outputs of the column x of the unit i.
  __device__ __forceinline__ bool gives(int i, const Spot& at, int x) const {
    return within(i - first, count) && at.y >= 0 && within(x - kEdge, kUseful) &&
           within(column(at.strip, x), p.width);
  }
  // A word or two in the card's memory, if given. Without a branch: what makes them runs during the products.
  __device__ __forceinline__ static void give(bool given, void* to, std::uint32_t a) {
    asm volatile(
        "{ .reg .pred p;\n setp.ne.u32 p, %0, 0;\n @p st.global.u32 [%1], %2; }" ::"r"(given ? 1U : 0U),
        "l"(to), "r"(a)
        : "memory");
  }
  __device__ __forceinline__ static void give(bool given, void* to, std::uint32_t a, std::uint32_t b) {
    asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %0, 0;\n @p st.global.v2.u32 [%1], {%2,%3}; }" ::"r"(
                     given ? 1U : 0U),
                 "l"(to), "r"(a), "r"(b)
                 : "memory");
  }
  // What a lane multiplies its outputs by, of its two pixels, by their sign: nothing outside the image.
  struct Factors {
    std::uint32_t positive[2], negative[2];
  };
  __device__ __forceinline__ Factors factors(const Spot& at) const {
    Factors f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool in = at.y >= 0 && within(column(at.strip, warp * kTile + (lane >> 2) + 8 * h), p.width);
      f.positive[h] = in ? 0x3c003c00U : 0U;
      f.negative[h] = in ? as_word(__float2half2_rn(p.slope)) : 0U;
    }
    return f;
  }

  // --- Between the warps ---

  // A warp waits for its two neighbours only, whose columns it reads: they come to its barrier once they have
  // left the rows of a step, and it waits there before the next one. Two barriers in turn: a neighbour can
  // be a step ahead. Nobody else waits, and nothing has to be flushed, as it would with a count in memory.
  // The first warp and the last one are neighbours too, though they share nothing: a barrier is the same for
  // all.
  __device__ __forceinline__ static int barrier(int of, int n) { return 2 * (of & (kWarps - 1)) + (n & 1); }
  __device__ __forceinline__ void left(int n) const {
    asm volatile("bar.arrive %0, 96;" ::"r"(barrier(warp - 1, n)) : "memory");
    asm volatile("bar.arrive %0, 96;" ::"r"(barrier(warp + 1, n)) : "memory");
  }
  __device__ __forceinline__ void wait(int n) const {
    asm volatile("bar.sync %0, 96;" ::"r"(barrier(warp, n)) : "memory");
  }

  // --- Image ---

  __device__ __forceinline__ int loaded() const { return warp * kTile + (lane & 15); }
  // The place of the rows that the step n brings.
  __device__ __forceinline__ std::uint32_t image(int n) const {
    return base + kImageAt + (static_cast<unsigned>(n) % kImage) * (2 * kImageRow);
  }
  __device__ __forceinline__ void put(int n, const Two& v) const {
    const std::uint32_t at = image(n) + static_cast<std::uint32_t>((lane >> 4) * kImageRow + loaded() * kTwo);
    const std::uint32_t one = __byte_perm(v.r, v.g, 0x5410), other = __byte_perm(v.r, v.g, 0x7632);
    sts64(at + 8, one, other);
    sts64(at + kTwo, other, v.b);
  }
  // The nine pixels of the outputs of the step n, by rows of ten halves, one of which has no weight: eight of
  // each of the first two rows for a product, then those of the third and the last two of each.
  __device__ __forceinline__ void colours(std::uint32_t (&a)[2][4], int n) const {
    const std::uint32_t above = image(n - 2) + kImageRow, here = image(n - 1), below = here + kImageRow;
    const auto x = static_cast<std::uint32_t>(loaded() * kTwo);
    ptx::ldmatrix4(a[0], (lane < 16 ? above : here) + x);
    std::uint32_t third[2];
    ptx::ldmatrix2(third, below + x);
    a[1][0] = third[0];
    a[1][1] = third[1];
    const int t = lane & 3;
    const std::uint32_t last = (t == 0   ? above
                                : t == 1 ? here
                                         : below) +
                               static_cast<std::uint32_t>((warp * kTile + (lane >> 2) + 1) * kTwo + 4);
#pragma unroll
    for (int h = 0; h < 2; ++h)
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(a[1][2 + h]) : "r"(last + 8 * kTwo * h));
  }

  // --- Features ---

  __device__ __forceinline__ std::uint32_t row(int layer, int n) const {
    const auto at = static_cast<unsigned>(n);
    return base + (layer == 0   ? at % kFirst * kRow
                   : layer == 1 ? kSecondAt + at % kSecond * kRow
                                : kThirdAt + at % kThird * kRow);
  }
  __device__ __forceinline__ void read(Columns& a, std::uint32_t from, int dx) const {
    ptx::ldmatrix4(a[dx], from + static_cast<std::uint32_t>((warp * kTile + (lane & 15) + dx) * kPixel +
                                                            (lane >> 4) * 16));
  }
  __device__ __forceinline__ static std::uint32_t biased(const Sum& sum, std::uint32_t bias, int h) {
    return as_word(__hadd2(as_half2(sum.r[h]), as_half2(bias)));
  }
  __device__ __forceinline__ static std::uint32_t biased(const First& sum, std::uint32_t bias, int h) {
    const float2 v = sum.pair(h), more = ptx::unpack_half2(bias);
    return ptx::half2_bits(v.x + more.x, v.y + more.y);
  }
  // A row of a layer. A lane has four channels of the pixels lane / 4 and lane / 4 + 8.
  template <class S>
  __device__ __forceinline__ void leave(const S (&sum)[2], const Held& b, int layer, const Factors& f,
                                        std::uint32_t to) const {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      std::uint32_t v[2];
#pragma unroll
      for (int e = 0; e < 2; ++e)
        v[e] = resident::by_sign(biased(sum[e], b[kBiasAt + 2 * layer + e], h), f.positive[h], f.negative[h]);
      const int x = warp * kTile + (lane >> 2) + 8 * h;
      sts64(to + static_cast<std::uint32_t>((x + 1) * kPixel + (lane & 3) * 8), v[0], v[1]);
    }
  }
  // sum += a tap of a layer that keeps the channels.
  __device__ __forceinline__ static void add(Sum (&sum)[2], const Columns& a, const Held& b, int layer,
                                             int dy, int dx) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int at = kSameAt + 4 * (9 * layer + 3 * dy + dx) + 2 * e;
      sum[e].mma(a[dx], b[at], b[at + 1]);
    }
  }

  // --- Loop ---

  // What a warp keeps from a step to the next: for each of the layers that keep the channels, its inputs, a
  // row of outputs that lacks these, and one that lacks one more; the pixels of the first layer; the last
  // layer's own; the pixels asked.
  struct State {
    Columns rows[2];
    Sum same[2][2][2];
    std::uint32_t pixels[2][4];
    typename Net::Sums last;
    typename Net::Asked next;
  };
  template <class S>
  __device__ __forceinline__ static void clear(S (&sum)[2]) {
    sum[0].clear();
    sum[1].clear();
  }
  // A row of outputs is over: the next one lacks these inputs.
  __device__ __forceinline__ static void turn(Sum (&sum)[2][2]) {
    sum[0][0] = sum[1][0];
    sum[0][1] = sum[1][1];
    clear(sum[1]);
  }
  // The other rows of outputs of the inputs of a step, for a column of taps.
  __device__ __forceinline__ static void others(State& s, const Held& b, int layer, int dx) {
    add(s.same[layer][0], s.rows[layer], b, layer, 1, dx);
    add(s.same[layer][1], s.rows[layer], b, layer, 0, dx);
  }

  // Units next to each other, all in the image and in the same strip: that of the row zero + 1 + y is y.
  struct Same {
    int strip, zero;
    Factors factors;
  };
  // What a step finds to do, by its place in the block. Steady: everything, for units of a same strip. The
  // other steps are the first ones and the last ones of a block or of a strip.
  struct Work {
    bool put, ask;               // the pixels asked at the step before, others to ask
    bool one, two, three, last;  // of the four layers
    bool more_two, more_three;   // at the next step
  };
  template <bool Steady>
  __device__ __forceinline__ Work work(int n) const {
    if constexpr (Steady) return {true, true, true, true, true, true, true, true};
    return {.put = n <= count + 4,
            .ask = n <= count + 3,
            .one = n <= count + 5,
            .two = within(n - 1, count + 6),
            .three = within(n - 4, count + 4),
            .last = n >= 7,
            .more_two = within(n, count + 6),
            .more_three = within(n - 3, count + 4)};
  }

  // The rows that the neighbours wait for: pixels, and what a step ends of the three common layers.
  template <class Kept>
  __device__ __forceinline__ void end_rows(int n, const Work& has, const Held& b, State& s,
                                           const Kept& kept) const {
    if (has.put) put(n, Net::pixels(s.next));
    First sum[2];
    clear(sum);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    std::uint32_t part[2][2] = {{0U, 0U}, {0U, 0U}};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      if (has.two) add(s.same[0][0], s.rows[0], b, 0, 2, k);
      if (has.three) add(s.same[1][0], s.rows[1], b, 1, 2, k);
      if (has.one && k < 2) {
#pragma unroll
        for (int e = 0; e < 2; ++e)
          ptx::mma_f16(part[e], s.pixels[k], b[kOneAt + 4 * k + 2 * e], b[kOneAt + 4 * k + 2 * e + 1]);
      }
    }
    if (has.one) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float2 lo = ptx::unpack_half2(part[e][0]), hi = ptx::unpack_half2(part[e][1]);
        sum[e].r[0] = lo.x;
        sum[e].r[1] = lo.y;
        sum[e].r[2] = hi.x;
        sum[e].r[3] = hi.y;
      }
      leave(sum, b, 0, kept(0), row(0, n));
    }
#else
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      if (has.two) add(s.same[0][0], s.rows[0], b, 0, 2, k);
      if (has.three) add(s.same[1][0], s.rows[1], b, 1, 2, k);
      if (has.one && k < 2) {
#pragma unroll
        for (int e = 0; e < 2; ++e)
          sum[e].mma(s.pixels[k], b[kOneAt + 4 * k + 2 * e], b[kOneAt + 4 * k + 2 * e + 1]);
      }
    }
    if (has.one) leave(sum, b, 0, kept(0), row(0, n));
#endif
#pragma unroll
    for (int layer = 0; layer < 2; ++layer) {
      if (!(layer == 0 ? has.two : has.three)) continue;
      leave(s.same[layer][0], b, layer + 1, kept(layer + 1), row(layer + 1, n));
      turn(s.same[layer]);
      others(s, b, layer, 0);
    }
  }
  // The inputs of the next step come in during the last products of this one.
  __device__ __forceinline__ void next_rows(int n, const Work& has, const Held& b, State& s) const {
#pragma unroll
    for (int dx = 0; dx < 3; ++dx) {
      if (dx == 2) {
        if (has.put) colours(s.pixels, n + 1);
        if (has.two) others(s, b, 0, 2);
        if (has.three) others(s, b, 1, 2);
      }
      if (has.more_two) read(s.rows[0], row(0, n), dx);
      if (has.more_three) read(s.rows[1], row(1, n), dx);
    }
  }
  template <bool Steady>
  __device__ __forceinline__ void step(int n, const Held& b, State& s, const Same& same) const {
    const Work has = work<Steady>(n);
    const int v = first - kMore + n;  // the unit of the first layer's row
    const auto at = [&](int i) {
      if constexpr (Steady) {
        const Spot in{same.strip, i - same.zero - 1};
        __builtin_assume(in.y >= 0);
        return in;
      } else {
        return spot(i);
      }
    };
    end_rows(n, has, b, s, [&](int layer) { return Steady ? same.factors : factors(spot(v - 2 * layer)); });
    left(n);
    if (has.put) Net::image(*this, s.next, v + 1, at(v + 1));
    if (has.ask) s.next = Net::ask(*this, at(v + 2));
    Columns more;
#pragma unroll
    for (int dx = 0; dx < 3; ++dx)
      if (has.last) read(more, row(2, n - 1), dx);
    if (has.two) others(s, b, 0, 1);
    if (has.three) others(s, b, 1, 1);
    if (has.last) Net::last(*this, s.last, more, b, v - 5, at);
    wait(n);
    next_rows(n, has, b, s);
  }

  __device__ __forceinline__ void run() const {
    State s;
    typename Net::Asked v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) v[k] = Net::ask(*this, spot(first - kMore - 1 + k));
    s.next = Net::ask(*this, spot(first - kMore + 1));
    Held b;
#pragma unroll
    for (int k = 0; k < kLines; ++k) {
      const uint4 w = __ldg(p.w + (k * 32 + lane));
      b.of[4 * k] = w.x, b.of[4 * k + 1] = w.y, b.of[4 * k + 2] = w.z, b.of[4 * k + 3] = w.w;
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) put(k - 2, Net::pixels(v[k]));
    Net::start(*this);
    left(-1);
    wait(-1);
    colours(s.pixels, 0);
#pragma unroll
    for (int layer = 0; layer < 2; ++layer) {
      clear(s.same[layer][0]);
      clear(s.same[layer][1]);
    }
    Net::clear(s.last);
#pragma unroll 1
    for (int n = 0; n < count + 9;) {
      // The units of a step go from the sixth before the row of the first layer to the second after it.
      const Spot top = spot(first - kMore + n - 6);
      const int end = top.y >= 0 && n >= 7 ? min(n + p.height - 8 - top.y, count + 4) : 0;
      if (n < end) {
        const Same same{held(top.strip), held(first - kMore + n - 7 - top.y), factors(top)};
#pragma unroll 1
        do step<true>(n, b, s, same);
        while (++n < end);
      } else {
        step<false>(n, b, s, {});
        ++n;
      }
    }
  }
};

// --- The image as it is ---

// The texels of the two pixels of a lane in the unit i, which is at `at`.
template <class W>
__device__ __forceinline__ void keep_colours(const W& w, uint2 texels, int i, const typename W::Spot& at) {
  const int to = (2 * at.y + (w.lane >> 4)) * texel_row(2 * w.p.width) + 2 * w.column(at.strip, w.loaded());
  w.give(w.gives(i, at, w.loaded()), w.p.colours + to, texels.x, texels.y);
}

// What a network that sees the whole image does with it: each of the features has two of its pixels by two.
struct Whole {
  using Asked = Two;
  template <class W>
  __device__ __forceinline__ static void start(const W& /*w*/) {}
  __device__ __forceinline__ static const Two& pixels(const Two& v) { return v; }

  // The two pixels of a lane in the unit `at`, zeros outside the image.
  template <class W>
  __device__ __forceinline__ static Two ask(const W& w, const typename W::Spot& at) {
    const int x = w.column(at.strip, w.loaded()) - w.p.left, y = at.y - w.p.top;
    Two v{0U, 0U, 0U};
    if (within(y, w.p.rows) && within(x, w.p.columns)) {
      const char* const from = w.p.in + ((2 * y + (w.lane >> 4)) * w.p.in_row + 4 * x);
      v.r = __ldg(reinterpret_cast<const std::uint32_t*>(from));
      v.g = __ldg(reinterpret_cast<const std::uint32_t*>(from + w.p.in_plane));
      v.b = __ldg(reinterpret_cast<const std::uint32_t*>(from + 2 * w.p.in_plane));
#pragma unroll
      for (int c = 0; c < 3; ++c)
        ptx::prefetch_l2(from + c * w.p.in_plane + 2L * kSoon * w.p.in_row, y + kSoon < w.p.rows);
    }
    return v;
  }
  template <class W>
  __device__ __forceinline__ static void image(const W& w, const Two& v, int i, const typename W::Spot& at) {
    keep_colours(w, ten_bits_by_two(v.r, v.g, v.b), i, at);
  }
};

// --- Weights ---

inline constexpr int kLayers = 4;

// Whether these are the three common layers, with one slope for all their outputs, and a last one.
inline bool takes(std::span<const RifeNativeConv> layers) {
  if (layers.size() != kLayers || layers[0].slope.empty()) return false;
  const float slope = layers[0].slope.front();
  const auto common = [&](const RifeNativeConv& l, int inputs, int stride) {
    return l.cin == inputs && l.cout == kChannels && l.stride == stride && !l.transposed &&
           !l.slope.empty() && std::ranges::all_of(l.slope, [&](float s) { return s == slope; });
  };
  return slope <= 1.F && common(layers[0], 3, 2) && common(layers[1], kChannels, 1) &&
         common(layers[2], kChannels, 1) && layers[3].cin == kChannels && layers[3].slope.empty() &&
         std::ranges::all_of(layers,
                             [](const RifeNativeConv& l) { return l.scale.empty() && l.depth.empty(); });
}

// The output channel of a lane's row n of the products e of a layer: what a lane has of both is in a row.
constexpr int output_of(int e, int n) {
  return n / 2 * 4 + 2 * e + n % 2;
}

// The words of every lane: those of the three common layers, then last(word, lane), the network's.
template <class Net, class Last>
std::vector<std::uint32_t> pack(std::span<const conv_native::Dense> layers, const Last& last) {
  constexpr int kLines = lines(Net::kWords);
  const auto layer_of = [&](int layer) -> const conv_native::Dense& {
    return layers[static_cast<std::size_t>(layer)];
  };
  const auto tap = [&](int layer, int output, int at, int input) -> std::uint32_t {
    return layer_of(layer).bits(output, at, input);
  };
  const auto bias = [&](int layer, int output) -> std::uint32_t {
    return __half_as_ushort(__float2half_rn(layer_of(layer).bias[static_cast<std::size_t>(output)]));
  };
  std::vector<std::uint32_t> to(static_cast<std::size_t>(kLines) * 32 * 4);
  // The halves of the three rows of pixels, as Worker::colours reads them. Static: MSVC does not see a
  // constant of a lambda from the ones inside it.
  static constexpr int kColour[10] = {0, 1, -1, 2, 0, 1, 0, 1, 2, 2},
                       kColumn[10] = {0, 0, 0, 0, 1, 1, 2, 2, 1, 2};
  const auto word = [&](int at, int lane) -> std::uint32_t {
    const int n = lane / 4, t = lane % 4;
    if (at < kSameAt) {
      const int output = output_of(at / 2 % 2, n), row = at / 4 * 2 + at % 2;
      const bool ends = row == 3;
      const auto of = [&](int k) -> std::uint32_t {
        const int j = (ends ? 8 : 2 * t) + k, dy = ends ? t : row;
        return dy > 2 || kColour[j] < 0 ? 0U : tap(0, output, 3 * dy + kColumn[j], kColour[j]);
      };
      return of(0) | of(1) << 16U;
    }
    if (at < kBiasAt) {
      const int from = at - kSameAt, input = 2 * t + 8 * (from % 2), output = output_of(from / 2 % 2, n);
      const auto of = [&](int c) { return tap(1 + from / 36, output, from / 4 % 9, c); };
      return of(input) | of(input + 1) << 16U;
    }
    if (at < kLastAt) {
      const int layer = (at - kBiasAt) / 2, output = 4 * t + (at - kBiasAt) % 2 * 2;
      return bias(layer, output) | bias(layer, output + 1) << 16U;
    }
    return at < kLastAt + Net::kWords ? last(at - kLastAt, lane) : 0U;
  };
  for (int line = 0; line < kLines; ++line)
    for (int lane = 0; lane < 32; ++lane)
      for (int k = 0; k < 4; ++k)
        to[static_cast<std::size_t>((line * 32 + lane) * 4 + k)] = word(4 * line + k, lane);
  return to;
}

}  // namespace kirari::gpu::cuda::encoder
