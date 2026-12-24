// The image in the shared memory of a block of ArtCNN's kernel (nets/artcnn/stream.cuh), and what the layers
// at both ends of the network read of its luma.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/nets/artcnn/block.cuh"
#include "gpu/nvidia/nets/artcnn/rows.cuh"

namespace kirari::gpu::cuda::artcnn {

// --- Rings ---

// A pixel of the image: its luma, red and blue. at: that of its red.
struct Pixel {
  unsigned short red, green, blue;
  __device__ __forceinline__ void ask(const char* at, long plane) {
    red = __ldg(reinterpret_cast<const unsigned short*>(at));
    green = __ldg(reinterpret_cast<const unsigned short*>(at + plane));
    blue = __ldg(reinterpret_cast<const unsigned short*>(at + 2 * plane));
  }
  // The same from `bytes` after the start of the planes: fewer instructions.
  __device__ __forceinline__ void ask(const Params& p, unsigned bytes) {
    red = __ldg(reinterpret_cast<const unsigned short*>(p.in + bytes));
    green = __ldg(reinterpret_cast<const unsigned short*>(p.second + bytes));
    blue = __ldg(reinterpret_cast<const unsigned short*>(p.third + bytes));
  }
  // The luma; then what red and blue have more than it.
  __device__ __forceinline__ float luma(const Params& p, __half2& colours) const {
    const float2 rg = __half22float2(as_half2(red | static_cast<unsigned>(green) << 16U));
    const float b = __half22float2(as_half2(blue)).x;
    const float v = fmaf(p.luma[2], b, fmaf(p.luma[1], rg.y, p.luma[0] * rg.x));
    colours = __floats2half2_rn(rg.x - v, b - v);
    return v;
  }
};

// The image as it comes in: the luma less a half, zero outside being minus a half; red and blue less the
// luma, that of the nearest pixel outside. A stage brings the two rows that its first layer lacks.
template <class S>
struct Rings {
  const Block<S>& b;

  // The luma of the row `up` rows after the first one of the stage n, down to kAbove before it.
  __device__ __forceinline__ std::uint32_t light(int n, int up, int column) const {
    return b.base + static_cast<unsigned>(S::kLightAt + (S::kAbove + n % S::kTurns * kRows + up) * S::kLight +
                                          2 * (S::kLeft + column));
  }
  __device__ __forceinline__ std::uint32_t colour(int n, int up, int column) const {
    const int at = n % S::kTurns * kRows + up;
    return b.base + S::kColourAt + (at < 0 ? at + S::kRing : at) * S::kColour + 4 * (S::kBefore + column);
  }

  // What a warp of the two brings of a stage: 32 columns out of 64.
  static constexpr int kRounds = (S::kBefore + S::kColumns + 63) / 64;
  using Asked = Pixel[kRounds][kRows];
  __device__ __forceinline__ int column(int round, int half) const {
    return 64 * round + 32 * half + b.lane - S::kBefore;
  }
  __device__ __forceinline__ void ask(Asked& a, const Stage& s, int half) const {
#pragma unroll
    for (int i = 0; i < kRounds; ++i) {
      const int c = column(i, half);
      if (c >= S::kColumns) continue;
      const int x = min(max(s.x - 2 + c, 0), b.p.width - 1);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int y = min(max(s.y + 7 + r, 0), b.p.height - 1);
        if (S::kBrief)
          a[i][r].ask(b.p, 2U * (static_cast<unsigned>(y) * static_cast<unsigned>(b.p.width) +
                                 static_cast<unsigned>(x)));
        else
          a[i][r].ask(b.p.in + (static_cast<long>(y) * b.p.width + x) * 2, b.p.plane);
      }
    }
  }
  __device__ __forceinline__ void put(Asked& a, const Stage& s, int n, int half) const {
    const bool above = n % S::kTurns * kRows >= S::kRing - S::kAbove;
#pragma unroll(S::kBrief ? 1 : kRounds)
    for (int round = 0; round < kRounds; ++round) {
      const int c = column(round, half), i = S::kBrief ? 0 : round;
      if (c >= S::kColumns) continue;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        __half2 colours;
        const float luma = a[i][r].luma(b.p, colours);
        const bool in = within(s.x - 2 + c, b.p.width) && within(s.y + 7 + r, b.p.height);
        const std::uint32_t v = as_word(__float2half2_rn(in ? luma - .5F : -.5F)) & 0xffffU,
                            to = light(n, r, c);
#pragma unroll
        for (int k = 0; k < (S::kTwice ? 2 : 1); ++k) {
          sts16(to + k * S::kOdd, v);
          if (above) sts16(to + k * S::kOdd - S::kRing * S::kLight, v);
        }
        if (S::kColours) sts32(colour(n, r, c), as_word(colours));
      }
#pragma unroll
      for (int q = 1; q < (S::kBrief ? kRounds : 0); ++q)
#pragma unroll
        for (int r = 0; r < kRows; ++r) a[q - 1][r] = a[q][r];
    }
  }
};

// --- Borders ---

// A fold is wrong at the borders of the image: it goes through pixels of its middle tensor that are outside,
// where the network has zeros. What it has too much depends on the pixels of the border only.
struct Border {
  int row, column;  // 0: inside; 1: first, 2: last
  __device__ __forceinline__ explicit Border(int i) : row((i + 1) / 3), column((i + 1) % 3) {}
};
// Those that `rows` rows from the row y on and the pairs of a warp from the column x on meet, a bit each.
__device__ __forceinline__ unsigned borders_at(const Params& p, int y, int rows, int x) {
  const unsigned columns =
      1U | (within(-x, 2 * kPairs) ? 2U : 0U) | (within(p.width - 1 - x, 2 * kPairs) ? 4U : 0U);
  return (columns | (within(-y, rows) ? columns << 3U : 0U) |
          (within(p.height - 1 - y, rows) ? columns << 6U : 0U)) >>
         1U;
}
// The next one, taken out of them.
__device__ __forceinline__ int next(unsigned& borders) {
  const int i = __ffs(static_cast<int>(borders)) - 1;
  borders &= borders - 1;
  return i;
}
// The weights of a lane for the borders (pack_borders).
template <class S>
struct BorderWeights {
  const uint4* from;
  __device__ __forceinline__ BorderWeights(const Block<S>& b, int half)
      : from(b.p.weights + (S::kBordersAt + half * S::kBorders * S::kBorderFours) * 32 + b.lane) {}
  __device__ __forceinline__ uint4 four(int border, int i) const {
    return __ldg(from + (border * S::kBorderFours + i) * 32);
  }
};

// --- Windows ---

// The luma as the products take it: windows of five rows by six columns, for pairs of pixels, then a one that
// brings the bias: thirty-two inputs. The word i of a window: row i / 3, columns 2 · (i % 3) and the next
// one.
inline constexpr std::uint32_t kOne = 0x3c00;

template <class S>
struct Luma {
  const Rings<S> rings;
  const int pair, k;       // of the lane: its row of an mma, its inputs
  std::uint32_t at[2][2];  // by chunk of the inputs and by two of them: from the centre of the first window

  __device__ __forceinline__ explicit Luma(const Block<S>& b) : rings{b}, pair(b.lane >> 2), k(b.lane & 3) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = 4 * j + k;
      at[j >> 1][j & 1] = static_cast<unsigned>((min(i / 3, 4) - 2) * S::kLight + 4 * (pair + i % 3 - 1));
    }
  }

  // The inputs 2k, 2k + 1 and those eight further on, of the window centred on the pair. from: the first pair
  // of its row in the rings. kOdd: on an odd column.
  template <bool kOdd>
  __device__ __forceinline__ void window(std::uint32_t (&a)[4], int chunk, std::uint32_t from) const {
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const std::uint32_t there = from + (chunk == 0 ? at[0][q] : at[1][q]) + 32 * h;
        const std::uint32_t v = !kOdd       ? lds32(there)
                                : S::kTwice ? lds32(there + S::kOdd)
                                            : lds16(there) | lds16(there + 2) << 16U;
        a[2 * q + h] = chunk == 1 && q == 1 && k == 3 ? kOne : v;
      }
  }

  // The eight inputs of a border, of a row of the rings. x: of the image, the first column of the warp's
  // pairs.
  __device__ __forceinline__ void border(std::uint32_t (&a)[2], Border b, int n, int up, int left,
                                         int x) const {
    const int column = (b.column == 1 ? 0 : rings.b.p.width - 1) - x;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j = pair + 8 * h;
      const auto light = [&](int dy, int dx) { return lds16(rings.light(n, up + dy, left + dx)); };
      std::uint32_t v = k == 3 ? kOne : 0U;
      if (b.column == 0) {
        if (k < 3) v = light(0, 2 * j - 2 + 2 * k) | light(0, 2 * j - 1 + 2 * k) << 16U;
      } else if (column >> 1 != j) {
        v = 0U;
      } else if (b.row != 0) {
        if (k == 0) v = light(0, column);
      } else if (k < 3) {
        v = light(2 * k - 2, column) | (k < 2 ? light(2 * k - 1, column) << 16U : 0U);
      }
      a[h] = v;
    }
  }
};

// What the phases take from the luma without the wide layers: the network adds its first activation to the
// last one. With 32 channels, each warp of the last layer has half of the inputs.
template <class S>
struct Skip {
  static constexpr int kInputs = S::kGroups;  // by sixteen
  const Block<S>& b;
  const BorderWeights<S> borders;
  const int half;
  std::uint32_t w[kInputs][2];

  __device__ __forceinline__ Skip(const Block<S>& block, int which)
      : b(block), borders(block, which), half(which) {
    load_words(
        &w[0][0], S::kLuma,
        b.p.weights + static_cast<long>(S::kEndsAt + half * S::kEndFours + (S::kFirst + S::kLast) / 4) * 32,
        b.lane);
  }
  // To two rows of the image, for 32 columns of a unit from the column `across` on.
  __device__ __forceinline__ void add(Frag (&to)[kRows], const Luma<S>& luma, int n, int side, int across,
                                      bool inside) const {
    const int left = -3 + S::kUnit * side + across;  // in the rings
    const std::uint32_t from = luma.rings.light(n, -7, left);
#pragma unroll(S::kBrief ? 1 : kRows)
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
      for (int c = 0; c < kInputs; ++c) {
        std::uint32_t a[4];
        luma.template window<true>(a, S::kGroups == 1 ? half : c, from + r * S::kLight);
        to[S::kBrief ? 0 : r].mma(a, w[c][0], w[c][1]);
      }
      if (S::kBrief) {
        const Frag other = to[1];
        to[1] = to[0];
        to[0] = other;
      }
    }
    if (inside || (S::kGroups == 1 && half == 1)) return;
    const Stage s = b.stage(n);
    const int x = s.x - S::kReach + S::kUnit * side + across;
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll 1
      for (unsigned met = borders_at(b.p, s.y + r, 1, x); met != 0;) {
        const int i = next(met);
        std::uint32_t a[2];
        luma.border(a, Border(i), n, r - 7, left, x);
        to[r].mma(a, borders.four(i, S::kBorderLight / 4).x);
      }
  }
};

}  // namespace kirari::gpu::cuda::artcnn
