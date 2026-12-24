// Sections: Textures; The reduced sizes.
//
// The frames of TemporalFix (frame.h). A reduced size is, in the graph, a blur over five pixels by five, 1 4
// 6 4 1, with zeros outside the image, then a linear Resize: together, six pixels in a row and in a column,
// which three fetches between two pixels bring. The features go through the same after they were enlarged
// twice: six of their enlarged points in a row are a sum of five of the points there were before.
#include <array>
#include <cstddef>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/texel.cuh"
#include "gpu/nvidia/kernels/texel.h"
#include "gpu/nvidia/nets/tfix/frame.h"

namespace kirari::gpu::cuda::tfix {
namespace {

static_assert(kernels::kTfixTexelRow == 8 && texel_row(1) == kernels::kTfixTexelRow);

// --- Textures ---

// Far more than the buffers of a stage: beyond, addresses that nothing uses any more.
constexpr std::size_t kMostFrames = 64;

std::byte* aligned(const void* buffer) {
  const auto at = reinterpret_cast<std::uintptr_t>(buffer) + kernels::kTfixTexelBase - 1;
  return reinterpret_cast<std::byte*>(at / kernels::kTfixTexelBase * kernels::kTfixTexelBase);
}

// --- The reduced sizes ---

constexpr int kSizes = kernels::kTfixLevels;
// A block makes thirty-two columns of a size and, of its rows, those that cover kCover rows of the image. It
// starts with the sums along the rows of the image, for the half size, and of the encoding.
constexpr int kWarps = 8, kThreads = 32 * kWarps, kCover = 32;
constexpr int kPixelRows = kCover + kWarps, kPointRows = kCover / 2 + kWarps;
__host__ __device__ constexpr int rows_in(int size) {
  return kCover / 8 << size;
}

struct LevelsParams {
  const std::uint32_t* texels = nullptr;
  cudaTextureObject_t image = 0;  // the same
  const uint2* encoded = nullptr;
  Kept to;
  int height = 0, width = 0;
  // Of each size, NOLINTNEXTLINE(modernize-avoid-c-arrays): read in a kernel
  int heights[kSizes] = {}, widths[kSizes] = {}, across[kSizes] = {}, before[kSizes] = {};  // blocks
  int mixed = 0;  // the first blocks, of which the odd ones are for the half size
};

// The six pixels in a row that a row or a column of a reduced size weighs: those of the blur around the pixel
// before its centre, times 1 - t, and around the one after, times t.
struct Six {
  int first;  // inside the image or not
  float t;
};
__device__ __forceinline__ Six six(int point, int from, int to) {
  const float s = fminf(
      fmaxf((static_cast<float>(point) + .5F) * (static_cast<float>(from) / static_cast<float>(to)) - .5F,
            0.F),
      static_cast<float>(from - 1));
  const float down = floorf(s);
  return {static_cast<int>(down) - 2, s - down};
}
// The first of six pixels, and of five points of the encoding, that hold all of these inside.
__device__ __forceinline__ int first_pixel(const Six& at, int from) {
  return min(max(at.first, 0), from - 6);
}
__device__ __forceinline__ int first_point(const Six& at, int from) {
  return min(max((at.first - 1) >> 1, 0), from / 2 - 5);
}

// Their weights: in 4096ths, or by three fetches, each between two pixels; and those of the points, halves by
// twos.
struct alignas(16) Weights {
  int pixel, point;
  std::uint32_t points[5];
  union {
    struct {
      std::uint32_t of[6], sum;
    } pixels;
    struct {
      float at[3], of[3];
    } fetches;
  };
};
// A pixel is worth three quarters of the nearest point of the encoding, half its size, and a quarter of the
// next one. Pixels outside the image are worth nothing; the encoding has its borders repeated.
__device__ __forceinline__ Weights weights(int point, int from, int to, bool fetched) {
  const Six at = six(point, from, to);
  const float t = at.t / 16.F, u = 1.F / 16.F - t;
  const float blur[6] = {u, fmaf(4.F, u, t), fmaf(6.F, u, 4.F * t), fmaf(4.F, u, 6.F * t), fmaf(4.F, t, u),
                         t};
  Weights w{.pixel = first_pixel(at, from), .point = first_point(at, from), .points = {}, .pixels = {}};
  float pixels[6] = {}, points[5] = {};
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const int pixel = at.first + j, near = pixel >> 1;
    const int next = min(max(near + 2 * (pixel & 1) - 1, 0), from / 2 - 1);
    const float v = pixel >= 0 && pixel < from ? blur[j] : 0.F;
#pragma unroll
    for (int k = 0; k < 6; ++k)
      if (pixel == w.pixel + k) pixels[k] = v;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      if (near == w.point + k) points[k] += .75F * v;
      if (next == w.point + k) points[k] += .25F * v;
    }
  }
#pragma unroll
  for (int k = 0; k < 5; ++k) w.points[k] = ptx::half2_bits(points[k], points[k]);
  if (fetched) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      w.fetches.of[k] = blur[2 * k] + blur[2 * k + 1];
      w.fetches.at[k] =
          static_cast<float>(at.first + 2 * k) + .5F + blur[2 * k + 1] * ptx::inverse_fast(w.fetches.of[k]);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      w.pixels.of[k] = static_cast<std::uint32_t>(pixels[k] * 4096.F + .5F);
      w.pixels.sum += w.pixels.of[k];
    }
  }
  return w;
}

// Of a row of the image, in whole numbers: red and green on sixteen bits each, six of them after the point;
// blue, with the alpha above it, and four bits after the point.
__device__ __forceinline__ uint2 row_of_image(const uint2 (&v)[3], const Weights& columns) {
  std::uint32_t r = 32U, g = 32U << 10U, b = 128U;  // to round
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const std::uint32_t t = k % 2 == 0 ? v[k / 2].x : v[k / 2].y, w = columns.pixels.of[k];
    r += (t & 0x3ffU) * w;
    g += (t & 0xffc00U) * w;
    b += (t >> 20U) * w;
  }
  return {(g & 0xffff0000U) | r >> 6U, b >> 8U};
}
// Of six such rows, a texel. The alpha, three in every pixel, goes from the blue.
__device__ __forceinline__ std::uint32_t texel_of_rows(const uint2 (&v)[6], const Weights& rows,
                                                       const Weights& columns) {
  std::uint32_t r = 1U << 17U, g = 1U << 17U, b = (1U << 15U) - 12U * rows.pixels.sum * columns.pixels.sum;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    r += (v[k].x & 0xffffU) * rows.pixels.of[k];
    g += (v[k].x >> 16U) * rows.pixels.of[k];
    b += v[k].y * rows.pixels.of[k];
  }
  return r >> 18U | (g >> 8U & 0xffc00U) | (b << 4U & 0x3ff00000U) | 3U << 30U;
}
// The four features of five points in a row of the encoding, then of five such rows.
__device__ __forceinline__ uint2 of_encoding(const uint2 (&v)[5], const Weights& weights) {
  __half2 a{}, b{};
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const __half2 w = resident::as_half2(weights.points[k]);
    a = k == 0 ? __hmul2(resident::as_half2(v[k].x), w) : __hfma2(resident::as_half2(v[k].x), w, a);
    b = k == 0 ? __hmul2(resident::as_half2(v[k].y), w) : __hfma2(resident::as_half2(v[k].y), w, b);
  }
  return {resident::as_word(a), resident::as_word(b)};
}
__device__ __forceinline__ float3 fetched(cudaTextureObject_t image, const Weights& rows,
                                          const Weights& columns) {
  float4 v[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) v[k] = tex2D<float4>(image, columns.fetches.at[k % 3], rows.fetches.at[k / 3]);
  float3 sum{};
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    const float w = rows.fetches.of[k / 3] * columns.fetches.of[k % 3];
    sum = {fmaf(w, v[k].x, sum.x), fmaf(w, v[k].y, sum.y), fmaf(w, v[k].z, sum.z)};
  }
  return sum;
}

__global__ void __launch_bounds__(kThreads) levels(const LevelsParams p) {
  const int thread = static_cast<int>(threadIdx.x), warp = thread / 32, lane = thread % 32;
  // The half size keeps the arithmetic units busy, the two others the texture units: they take turns.
  const int turn = static_cast<int>(blockIdx.x);
  const int block = turn < p.mixed ? turn / 2 + turn % 2 * p.before[2] : turn;
  const int size = block >= p.before[2] ? 2 : block >= p.before[1] ? 1 : 0;
  const bool half = size == 2;
  const auto of = [size](const int (&v)[kSizes]) { return size == 0 ? v[0] : size == 1 ? v[1] : v[2]; };
  const int height = of(p.heights), width = of(p.widths), blocks = of(p.across), before = of(p.before);
  const int down = (block - before) / blocks, x = (block - before - down * blocks) * 32 + lane;
  const int count = rows_in(size), top = down * count;

  // The columns weigh the same for all the warps, the rows for all the columns.
  __shared__ Weights axes[2][32];
  __shared__ uint2 pixels[kPixelRows][32], points[kPointRows][32];
  if (warp == 0) axes[0][lane] = weights(x, p.width, width, !half);
  if (warp == 1) axes[1][lane] = weights(top + lane, p.height, height, !half);
  __syncthreads();
  const Weights columns = axes[0][lane];
  const Six start = six(top, p.height, height);
  const int pixel = first_pixel(start, p.height), point = first_point(start, p.height);
  if (half) {
    constexpr int kEach = kPixelRows / kWarps;
    uint2 v[kEach][3];
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
      const long y = min(pixel + warp * kEach + i, p.height - 1);
      const auto* const from =
          reinterpret_cast<const uint2*>(p.texels + y * texel_row(p.width) + columns.pixel);
#pragma unroll
      for (int k = 0; k < 3; ++k) v[i][k] = __ldg(from + k);
    }
#pragma unroll
    for (int i = 0; i < kEach; ++i) pixels[warp * kEach + i][lane] = row_of_image(v[i], columns);
  }
  {
    constexpr int kEach = kPointRows / kWarps;
    uint2 v[kEach][5];
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
      const long y = min(point + warp * kEach + i, p.height / 2 - 1);
#pragma unroll
      for (int k = 0; k < 5; ++k) v[i][k] = __ldg(p.encoded + y * (p.width / 2) + columns.point + k);
    }
#pragma unroll
    for (int i = 0; i < kEach; ++i) points[warp * kEach + i][lane] = of_encoding(v[i], columns);
  }
  __syncthreads();
  if (x >= width) return;

  const long row = texel_row(width);
  // The second image starts where a texture may.
  constexpr long kBase = kernels::kTfixTexelBase / sizeof(std::uint32_t);
  const long second = (height * row + kBase - 1) / kBase * kBase;
  std::uint32_t* const colours = (size == 1 ? p.to.colours[0] : p.to.colours[1]) + x;
  std::uint32_t* const traits = (size == 1 ? p.to.traits[0] : p.to.traits[1]) + x;
#pragma unroll 1
  for (int i = warp * count / kWarps, end = min((warp + 1) * count / kWarps, height - top); i < end; ++i) {
    const Weights rows = axes[1][i];
    const long y = top + i;
    uint2 v[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) v[k] = points[rows.point - point + k][lane];
    const uint2 features = of_encoding(v, rows);
    if (size == 0) {
      const float3 c = fetched(p.image, rows, columns);
      static_cast<uint4*>(p.to.coarse)[y * width + x] =
          make_uint4(ptx::half2_bits(c.x, c.y), ptx::half2_bits(c.z, 0.F), features.x, features.y);
      continue;
    }
    if (half) {
      uint2 sums[6];
#pragma unroll
      for (int k = 0; k < 6; ++k) sums[k] = pixels[rows.pixel - pixel + k][lane];
      colours[y * row] = texel_of_rows(sums, rows, columns);
    } else {
      colours[y * row] = ten_bits(fetched(p.image, rows, columns));
    }
    traits[y * row] = features.x;
    traits[y * row + second] = features.y;
  }
}

}  // namespace

Kept kept_in(void* buffer, int height, int width) {
  std::byte* const from = aligned(buffer);
  const kernels::TfixTexels at = kernels::tfix_texels(height, width);
  const auto texels = [&](std::size_t bytes) { return reinterpret_cast<std::uint32_t*>(from + bytes); };
  return {.image = texels(at.image),
          .colours = {texels(at.colours[0]), texels(at.colours[1])},
          .traits = {texels(at.traits[0]), texels(at.traits[1])},
          .coarse = from + at.coarse};
}

Frames::~Frames() {
  forget();
}
void Frames::forget() {
  if (known_.empty()) return;
  static_cast<void>(cudaDeviceSynchronize());  // no launch reads the textures any more
  for (const auto& [buffer, frame] : known_) {
    for (const cudaTextureObject_t texture :
         {frame.image, frame.levels[0].colours, frame.levels[0].traits[0], frame.levels[0].traits[1],
          frame.levels[1].colours, frame.levels[1].traits[0], frame.levels[1].traits[1]})
      if (texture != 0) static_cast<void>(cudaDestroyTextureObject(texture));
  }
  known_.clear();
}

cudaError_t Frames::find(const void* buffer, Frame& frame) {
  if (const auto known = known_.find(buffer); known != known_.end()) {
    frame = known->second;
    return cudaSuccess;
  }
  if (known_.size() >= kMostFrames) forget();
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): the textures only read
  const Kept kept = kept_in(const_cast<void*>(buffer), height_, width_);
  Frame made;
  made.coarse = kept.coarse;
  const auto texture = [&](const std::uint32_t* texels, int height, int width, Texels kind,
                           cudaTextureObject_t& to) {
    return texture_on(texels, {.height = height, .width = width, .texels = kind}, Outside::kZeros, to);
  };
  cudaError_t error = texture(kept.image, height_, width_, Texels::kColours, made.image);
  for (int i = 0; i < 2 && error == cudaSuccess; ++i) {
    const kernels::TfixDims size = kernels::tfix_level(i + 1, height_, width_);
    const std::size_t next = kernels::tfix_texel_bytes(size.height, size.width) / sizeof(std::uint32_t);
    Level& level = made.levels[i];
    error = texture(kept.colours[i], size.height, size.width, Texels::kColours, level.colours);
    for (std::size_t k = 0; k < 2 && error == cudaSuccess; ++k)
      error = texture(kept.traits[i] + k * next, size.height, size.width, Texels::kHalves, level.traits[k]);
  }
  known_.emplace(buffer, made);  // even in part: to destroy
  if (error != cudaSuccess) {
    forget();
    return error;
  }
  frame = made;
  return cudaSuccess;
}

cudaError_t launch_levels(cudaTextureObject_t image, const void* encoded, const Kept& to, int height,
                          int width, cudaStream_t stream) {
  LevelsParams p{.texels = to.image,
                 .image = image,
                 .encoded = static_cast<const uint2*>(encoded),
                 .to = to,
                 .height = height,
                 .width = width};
  int blocks = 0;
  for (int i = 0; i < kSizes; ++i) {
    const kernels::TfixDims size = kernels::tfix_level(i, height, width);
    p.heights[i] = size.height;
    p.widths[i] = size.width;
    p.across[i] = (size.width + 31) / 32;
    p.before[i] = blocks;
    blocks += p.across[i] * ((size.height + rows_in(i) - 1) / rows_in(i));
  }
  const int others = p.before[2];
  p.mixed = blocks >= 2 * others ? 2 * others : 0;
  levels<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::tfix
