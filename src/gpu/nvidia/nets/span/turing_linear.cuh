// The linear layers around SPAN's blocks on an RTX 20 (nets/span/turing.cu), one kernel for the three:
// conv_1, a 3×3 of the image; conv_cat, a 1×1 over three tensors to which conv_1 comes as the 3×3 of the
// image that it is; to_pixel, a 3×3 whose 48 outputs are the 4 × 4 pixels of the three colours.
//
// The weights stay in shared memory. Each warp works alone, on a tile of 32 × 2 pixels for which it has all
// the outputs: a fragment of weights read once serves its four times sixteen pixels. A line of a tensor is an
// operand as it comes (nets/span/lines.h), and so is a word of the image, two neighbours of a row, once each
// lane has chosen its own. Sums in f32, as on the other cards: most of the noise that f16 left in the image
// came from these layers, which are a tenth of the products.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/io/pixel_kernels.cuh"
#include "gpu/nvidia/io/ring_surface.h"
#include "gpu/nvidia/nets/span/turing_block.cuh"

namespace kirari::gpu::cuda::span_native::turing {

using cuda::resident::Share;
using cuda::resident::share;

// --- Geometry ---

enum class Layer : std::uint8_t { kFirst, kConcat, kPixel };

inline constexpr int kHigh = 2, kPairs = 2;  // rows of a tile; sixteen pixels of a row, twice
inline constexpr int kLinearWarps = 8, kLinearThreads = kLinearWarps * 32;
inline constexpr int kTensors = 3;  // of conv_cat

// The words of the image that a pixel takes, two halves each: three rows and three columns of pixels, two
// rows of halves in a pixel, three planes. A product of eight inputs takes four of them, one in each lane of
// a pixel. Three lanes share the columns of a row; the fourth one takes, step after step, what is left of the
// last rows, then nothing.
inline constexpr int kImageSteps = 14, kImageWords = 54;
struct Word {
  int down, half, plane, across;
  bool used;
};
__host__ __device__ constexpr Word word(int step, int j) {
  const int i = j < 3 ? 3 * step + j : 3 * kImageSteps + step, row = i / 3;
  return {row / 6 - 1, row / 3 % 2, row % 3, i % 3 - 1, i < kImageWords};
}

template <int C, Layer L>
struct LinearShape {
  static constexpr int kGroups = C / 8, kOut = L == Layer::kPixel ? 48 : C, kOuts = kOut / 8;
  // Products of eight inputs: the tensors', then the image's.
  static constexpr int kLines = L == Layer::kPixel    ? kGroups * 9
                                : L == Layer::kConcat ? kGroups * kTensors
                                                      : 0;
  static constexpr int kSteps = kLines + (L == Layer::kPixel ? 0 : kImageSteps);
  // Shared memory: for each step a line per group of outputs, then the biases. The end is two lines at least:
  // an ldmatrix of two takes the addresses of 32 lanes, though it only reads for 16.
  static constexpr int kBias = kSteps * kOuts * kLine, kShared = kBias + std::max(kOut * 4, 2 * kLine);
};

struct LinearParams {
  const char* image = nullptr;    // halves, 3 planes of 2·fh rows of 2·fw
  const char* in[kTensors] = {};  // by lines
  char* out = nullptr;            // by lines; to_pixel: halves, 3 planes of 4·fh rows of 4·fw, or null
  const uint4* w = nullptr;       // pack_linear
  int fh = 0, fw = 0;
  unsigned row = 0;       // bytes of a row of a tensor
  RingSurface surface{};  // to_pixel: ring slot, object 0: none
  int surf_w = 0, surf_h = 0;
};

// --- A tile ---

template <int C, Layer L>
class LinearWarp {
  using S = LinearShape<C, L>;
  using Sums = float[kHigh][kPairs][S::kOuts][4];

 public:
  __device__ __forceinline__ LinearWarp(const LinearParams& p, int lane) : p_(p), me_(lane), j_(lane & 3) {}

  __device__ __forceinline__ void tile(int strip, int y0) const {
    const int x0 = strip * kSpan;
    const unsigned long at = static_cast<unsigned long>(y0 + span_lines::kAbove) * p_.row +
                             static_cast<unsigned long>(strip * Shape<C>::kBlock + me_.lane * 4);
    Sums sum;
    begin(sum);
    if constexpr (L == Layer::kPixel) {
      add_taps(sum, p_.in[0] + at - p_.row);
      store_pixels(sum, x0, y0);
    } else {
      if constexpr (L == Layer::kConcat)
#pragma unroll
        for (int t = 0; t < kTensors; ++t) add_lines(sum, t * S::kGroups, p_.in[t] + at);
      add_image(sum, x0, y0);
      store_lines(sum, p_.out + at, x0, y0);
    }
  }

 private:
  // --- Sums ---
  // A lane has two outputs of each group, of the pixels of a pair: those of its line, then of the next one.
  __device__ __forceinline__ void begin(Sums& sum) const {
#pragma unroll
    for (int h = 0; h < S::kOuts; ++h) {
      const uint2 v =
          cuda::resident::lds64_words(static_cast<std::uint32_t>(S::kBias + (8 * h + 2 * j_) * 4));
#pragma unroll
      for (int i = 0; i < kHigh * kPairs * 2; ++i) {
        float* const to = sum[i >> 2][i >> 1 & 1][h] + 2 * (i & 1);
        to[0] = __uint_as_float(v.x);
        to[1] = __uint_as_float(v.y);
      }
    }
  }
  __device__ __forceinline__ void weights(std::uint32_t (&w)[S::kOuts], int step) const {
    const auto at = static_cast<std::uint32_t>(step * S::kOuts * kLine + me_.lane * 16);
    std::uint32_t four[4];
    ptx::ldmatrix4(four, at);
#pragma unroll
    for (int h = 0; h < 4; ++h) w[h] = four[h];
    if constexpr (S::kOuts == 8) {
      ptx::ldmatrix4(four, at + 4 * kLine);
#pragma unroll
      for (int h = 0; h < 4; ++h) w[4 + h] = four[h];
    } else {
      static_assert(S::kOuts == 6);
      std::uint32_t two[2];
      ptx::ldmatrix2(two, at + 4 * kLine);
      w[4] = two[0];
      w[5] = two[1];
    }
  }
  // The pixels of a tile, four to a row: a pair is the operand.
  __device__ __forceinline__ void add(Sums& sum, const std::uint32_t (&x)[kHigh][4], int step) const {
    std::uint32_t w[S::kOuts];
    weights(w, step);
#pragma unroll
    for (int y = 0; y < kHigh; ++y)
#pragma unroll
      for (int i = 0; i < kPairs; ++i) {
        const std::uint32_t a[2] = {x[y][2 * i], x[y][2 * i + 1]};
#pragma unroll
        for (int h = 0; h < S::kOuts; ++h) ptx::mma_f32(sum[y][i][h], a, w[h]);
      }
  }

  // --- Inputs ---
  __device__ __forceinline__ static std::uint32_t load(const char* from) {
    return __ldg(reinterpret_cast<const std::uint32_t*>(from));
  }
  // A 1×1 of the tensor at from, two groups of channels ahead of the products.
  __device__ __forceinline__ void add_lines(Sums& sum, int step, const char* from) const {
    constexpr int kAhead = 2;
    std::uint32_t next[kAhead][kHigh][4];
    const auto call = [&](int g) {
#pragma unroll
      for (int y = 0; y < kHigh; ++y)
#pragma unroll
        for (int x = 0; x < 4; ++x)
          next[g % kAhead][y][x] = load(from + static_cast<unsigned long>(y) * p_.row + (g * 4 + x) * kLine);
    };
#pragma unroll
    for (int g = 0; g < kAhead; ++g) call(g);
#pragma unroll
    for (int g = 0; g < S::kGroups; ++g) {
      std::uint32_t x[kHigh][4];
      std::memcpy(x, next[g % kAhead], sizeof(x));
      if (g + kAhead < S::kGroups) call(g + kAhead);
      add(sum, x, step + g);
    }
  }
  // The 3×3 of the image, a step ahead.
  __device__ __forceinline__ void add_image(Sums& sum, int x0, int y0) const {
    std::uint32_t next[kHigh][4];
    const auto call = [&](int step) {
      const Word w = word(step, j_);
#pragma unroll
      for (int y = 0; y < kHigh; ++y) {
        const int down = y0 + y + w.down;
        const long row = static_cast<long>(w.plane * 2 * p_.fh + 2 * down + w.half) * p_.fw;
        const bool ok = w.used && cuda::resident::within(down, p_.fh);
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          const int across = x0 + 4 * me_.cell + x + w.across;
          next[y][x] = ok && cuda::resident::within(across, p_.fw) ? load(p_.image + (row + across) * 4) : 0U;
        }
      }
    };
    call(0);
#pragma unroll 1
    for (int step = 0; step < kImageSteps; ++step) {
      std::uint32_t x[kHigh][4];
      std::memcpy(x, next, sizeof(x));
      if (step + 1 < kImageSteps) call(step + 1);
      add(sum, x, S::kLines + step);
    }
  }
  // The 3×3 of the tensor whose row above the tile is at from, a row of taps ahead: the pixels of three
  // columns are the same lines, one further each time.
  __device__ __forceinline__ void add_taps(Sums& sum, const char* from) const {
    std::uint32_t next[kHigh][6];
    const auto call = [&](const char* at) {
#pragma unroll
      for (int y = 0; y < kHigh; ++y) {
        const char* const row = at + static_cast<unsigned long>(y) * p_.row;
        next[y][0] = load(row + me_.left);
#pragma unroll
        for (int x = 0; x < 4; ++x) next[y][1 + x] = load(row + x * kLine);
        next[y][5] = load(row + me_.right);
      }
    };
    call(from);
#pragma unroll 1
    for (int g = 0; g < S::kGroups; ++g) {
      const char* const after = from + 4 * kLine;
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        std::uint32_t wide[kHigh][6];
        std::memcpy(wide, next, sizeof(wide));
        if (t < 2)
          call(from + static_cast<unsigned long>(t + 1) * p_.row);
        else if (g + 1 < S::kGroups)
          call(after);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          std::uint32_t x[kHigh][4];
#pragma unroll
          for (int y = 0; y < kHigh; ++y) std::memcpy(x[y], wide[y] + c, sizeof(x[y]));
          add(sum, x, (g * 3 + t) * 3 + c);
        }
      }
      from = after;
    }
  }

  // --- Outputs ---
  // The image stays finite, whatever overflowed in the blocks.
  __device__ __forceinline__ static __half2 pair(const Sums& sum, int y, int x, int h) {
    const float* const v = sum[y][x >> 1][h] + 2 * (x & 1);
    return L == Layer::kPixel ? ptx::to_half2(v[0], v[1]) : __floats2half2_rn(v[0], v[1]);
  }
  __device__ __forceinline__ void store_lines(const Sums& sum, char* to, int x0, int y0) const {
#pragma unroll
    for (int y = 0; y < kHigh; ++y)
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        const bool ok = y0 + y < p_.fh && x0 + 4 * me_.cell + x < p_.fw;
#pragma unroll
        for (int h = 0; h < S::kOuts; ++h) {
          const __half2 v = pair(sum, y, x, h);
          if (ok)
            *reinterpret_cast<__half2*>(to + static_cast<unsigned long>(y) * p_.row + (h * 4 + x) * kLine) =
                v;
        }
      }
  }
  // DepthToSpace(4, CRD): the output 16 c + 4 i + j is the pixel (4 y + i, 4 x + j) of the plane c. A lane
  // has two neighbours of a row, in the three colours.
  __device__ __forceinline__ void store_pixels(const Sums& sum, int x0, int y0) const {
    const long wide = 4L * p_.fw, plane = wide * 4 * p_.fh;
#pragma unroll
    for (int y = 0; y < kHigh; ++y)
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        const int px = x0 + 4 * me_.cell + x, py = y0 + y;
        if (py >= p_.fh || px >= p_.fw) continue;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int ox = 4 * px + 2 * (j_ & 1), oy = 4 * py + 2 * i + (j_ >> 1);
          const __half2 r = pair(sum, y, x, i), g = pair(sum, y, x, 2 + i), b = pair(sum, y, x, 4 + i);
          if (p_.out != nullptr) {
            auto* const to = reinterpret_cast<__half2*>(p_.out + (oy * wide + ox) * 2);
            to[0] = r;
            to[plane / 2] = g;
            to[plane] = b;
          }
          if (p_.surface.object == 0 || oy >= p_.surf_h) continue;
          if (ox < p_.surf_w) store_ring(p_.surface, ox, oy, __low2half(r), __low2half(g), __low2half(b));
          if (ox + 1 < p_.surf_w)
            store_ring(p_.surface, ox + 1, oy, __high2half(r), __high2half(g), __high2half(b));
        }
      }
  }

  const LinearParams& p_;
  const Mover<C> me_;
  const int j_;  // the lane's pair of channels
};

// --- Kernel ---

template <int C, Layer L>
__global__ void __launch_bounds__(kLinearThreads, 1) linear(const LinearParams p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  using S = LinearShape<C, L>;
  extern __shared__ __align__(128) unsigned char raw[];
  const int thread = static_cast<int>(threadIdx.x), rank = thread >> 5;
#pragma unroll 1
  for (int i = thread; i < S::kShared / 16; i += kLinearThreads)
    reinterpret_cast<uint4*>(raw)[i] = __ldg(p.w + i);
  __syncthreads();
  const LinearWarp<C, L> warp(p, thread & 31);
  const int strips = (p.fw + kSpan - 1) / kSpan, highs = (p.fh + kHigh - 1) / kHigh;
  const Share mine = share(strips * highs);
#pragma unroll 1
  for (auto n = static_cast<unsigned>(rank); n < mine.count; n += kLinearWarps) {
    const int i = static_cast<int>(mine.first + n), strip = i / highs;
    warp.tile(strip, (i - strip * highs) * kHigh);
  }
#endif
}

// --- Weights ---

// For each step and each group of outputs, a line: its eight outputs, of eight inputs each. tensors:
// [output][3×3][C] for to_pixel, [output][tensor][C] for conv_cat; image: [output][3×3][3 planes of 2 × 2
// halves].
template <int C, Layer L>
std::vector<std::uint32_t> pack_linear(const float* tensors, const float* image, const float* bias) {
  using S = LinearShape<C, L>;
  std::vector<std::uint32_t> packed(static_cast<std::size_t>(S::kShared) / 4);
  const auto put = [&](int step, int output, int input, float v) {
    const int at = (step * S::kOuts + output / 8) * kLine + output % 8 * 16 + input * 2;
    packed[static_cast<std::size_t>(at) / 4] |=
        static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(v))) << (at % 4 * 8);
  };
  for (int o = 0; o < S::kOut; ++o) {
    std::memcpy(&packed[static_cast<std::size_t>(S::kBias / 4 + o)], &bias[o], sizeof(float));
    for (int step = 0; step < S::kLines; ++step)
      for (int k = 0; k < 8; ++k) {
        // to_pixel goes by groups of channels, then by taps; conv_cat by tensors, then by groups.
        const int i = L == Layer::kPixel ? step % 9 * C + step / 9 * 8 + k : step * 8 + k;
        put(step, o, k, tensors[static_cast<std::size_t>(o * (L == Layer::kPixel ? 9 : kTensors)) * C + i]);
      }
    for (int step = S::kLines; step < S::kSteps; ++step)
      for (int k = 0; k < 8; ++k) {
        const Word w = word(step - S::kLines, k / 2);
        const int tap = (w.down + 1) * 3 + w.across + 1;
        if (w.used) put(step, o, k, image[(o * 9 + tap) * 12 + w.plane * 4 + w.half * 2 + k % 2]);
      }
  }
  return packed;
}

}  // namespace kirari::gpu::cuda::span_native::turing
