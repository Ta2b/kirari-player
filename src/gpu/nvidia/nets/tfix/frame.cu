// Sections: Textures; The image; The reduced sizes.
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

// --- The image ---

constexpr int kThreads = 256;

template <bool Half>
__global__ void __launch_bounds__(kThreads) image(const ImageParams p) {
  const int i = static_cast<int>(blockIdx.x * kThreads + threadIdx.x);
  if (i >= p.height * p.width) return;
  const int y = i / p.width, x = i - y * p.width;
  const long plane = static_cast<long>(p.height) * p.width;
  const auto* const rgb = static_cast<const __half*>(p.rgb);
  const auto colour = [&](int c) {
    if constexpr (!Half) return __half2float(rgb[c * plane + i]);
    const int wide = 2 * p.width;
    const __half* const at = rgb + c * 4 * plane + 2L * y * wide + 2 * x;
    return .25F *
           (__half2float(at[0]) + __half2float(at[1]) + __half2float(at[wide]) + __half2float(at[wide + 1]));
  };
  const float3 v = {colour(0), colour(1), colour(2)};
  p.texels[static_cast<long>(y) * texel_row(p.width) + x] = ten_bits(v);
  if constexpr (Half) {
    auto* const to = static_cast<__half*>(p.planes) + i;
    to[0] = __float2half_rn(v.x);
    to[plane] = __float2half_rn(v.y);
    to[2 * plane] = __float2half_rn(v.z);
  }
}

// --- The reduced sizes ---

constexpr int kTileWidth = 32, kTileHeight = 8;
constexpr int kSizes = kernels::kTfixLevels;

struct LevelsParams {
  cudaTextureObject_t image = 0;
  const uint2* encoded = nullptr;
  Kept to;
  int height = 0, width = 0;
  // Of each size, NOLINTNEXTLINE(modernize-avoid-c-arrays): read in a kernel
  int heights[kSizes] = {}, widths[kSizes] = {}, across[kSizes] = {}, before[kSizes] = {};  // blocks
};

// The six pixels in a row that a point of a reduced size weighs, from the pixel `first`: those of the blur
// around the pixel before its centre, times 1 - t, and around the one after, times t.
struct Six {
  int first;
  float of[6];
};
__device__ __forceinline__ Six six(int point, int from, int to) {
  const float s = fminf(
      fmaxf((static_cast<float>(point) + .5F) * (static_cast<float>(from) / static_cast<float>(to)) - .5F,
            0.F),
      static_cast<float>(from - 1));
  const float down = floorf(s), t = (s - down) / 16.F, u = 1.F / 16.F - t;
  return {static_cast<int>(down) - 2,
          {u, fmaf(4.F, u, t), fmaf(6.F, u, 4.F * t), fmaf(4.F, u, 6.F * t), fmaf(4.F, t, u), t}};
}

// The same by twos: where a fetch weighs two pixels as they must be, and how much it counts.
struct Fetches {
  float at[3], weight[3];
};
__device__ __forceinline__ Fetches by_twos(const Six& s) {
  Fetches f;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    f.weight[k] = s.of[2 * k] + s.of[2 * k + 1];
    f.at[k] = static_cast<float>(s.first + 2 * k) + .5F + s.of[2 * k + 1] * ptx::inverse_fast(f.weight[k]);
  }
  return f;
}

// The same over the points of the encoding, half the size of the image: a pixel is worth three quarters of
// the nearest one and a quarter of the next one. Pixels outside the image are worth nothing; the encoding
// has its borders repeated.
struct Five {
  int first;
  float of[5];
};
__device__ __forceinline__ Five of_encoding(const Six& s, int pixels) {
  // From an odd pixel, 2 q + 1, which comes after the point q.
  const int late = s.first & 1 ? 0 : 1, start = s.first - late;
  float v[8];
  v[7] = 0.F;
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    const float here = j < 6 ? s.of[j < 6 ? j : 0] : 0.F, before = j > 0 ? s.of[j > 0 ? j - 1 : 0] : 0.F;
    const int pixel = start + j;
    v[j] = pixel >= 0 && pixel < pixels ? .25F * (late != 0 ? before : here) : 0.F;
  }
  return {(start - 1) / 2,
          {fmaf(3.F, v[0], v[1]), fmaf(3.F, v[1] + v[2], v[0] + v[3]), fmaf(3.F, v[3] + v[4], v[2] + v[5]),
           fmaf(3.F, v[5] + v[6], v[4] + v[7]), v[6]}};
}

struct Traits {
  float2 a, b;
};
__device__ __forceinline__ Traits traits_at(const LevelsParams& p, const Six& down, const Six& across) {
  const int height = p.height / 2, width = p.width / 2;
  const Five rows = of_encoding(down, p.height), columns = of_encoding(across, p.width);
  Traits sum{};
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const long row = static_cast<long>(min(max(rows.first + i, 0), height - 1)) * width;
    Traits of_row{};
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const uint2 v = __ldg(p.encoded + (row + min(max(columns.first + j, 0), width - 1)) * (kEncoded / 4));
      const float2 a = ptx::unpack_half2(v.x), b = ptx::unpack_half2(v.y);
      const float w = columns.of[j];
      of_row = {{fmaf(w, a.x, of_row.a.x), fmaf(w, a.y, of_row.a.y)},
                {fmaf(w, b.x, of_row.b.x), fmaf(w, b.y, of_row.b.y)}};
    }
    const float w = rows.of[i];
    sum = {{fmaf(w, of_row.a.x, sum.a.x), fmaf(w, of_row.a.y, sum.a.y)},
           {fmaf(w, of_row.b.x, sum.b.x), fmaf(w, of_row.b.y, sum.b.y)}};
  }
  return sum;
}
__device__ __forceinline__ float3 colours_at(const LevelsParams& p, const Six& down, const Six& across) {
  const Fetches rows = by_twos(down), columns = by_twos(across);
  float3 sum{};
#pragma unroll
  for (int i = 0; i < 3; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const float4 v = tex2D<float4>(p.image, columns.at[j], rows.at[i]);
      const float w = rows.weight[i] * columns.weight[j];
      sum = {fmaf(w, v.x, sum.x), fmaf(w, v.y, sum.y), fmaf(w, v.z, sum.z)};
    }
  return sum;
}

__global__ void __launch_bounds__(kTileWidth* kTileHeight) levels(const LevelsParams p) {
  const int block = static_cast<int>(blockIdx.x);
  const int size = block >= p.before[1] ? (block >= p.before[2] ? 2 : 1) : 0;
  const int height = size == 0   ? p.heights[0]
                     : size == 1 ? p.heights[1]
                                 : p.heights[2],
            width = size == 0   ? p.widths[0]
                    : size == 1 ? p.widths[1]
                                : p.widths[2],
            blocks = size == 0   ? p.across[0]
                     : size == 1 ? p.across[1]
                                 : p.across[2],
            before = size == 0   ? 0
                     : size == 1 ? p.before[1]
                                 : p.before[2];
  const int down = (block - before) / blocks, across = block - before - down * blocks;
  const int thread = static_cast<int>(threadIdx.x);
  const int y = down * kTileHeight + thread / kTileWidth, x = across * kTileWidth + thread % kTileWidth;
  if (y >= height || x >= width) return;
  const Six rows = six(y, p.height, height), columns = six(x, p.width, width);
  const float3 c = colours_at(p, rows, columns);
  const Traits t = traits_at(p, rows, columns);
  if (size == 0) {
    const long plane = static_cast<long>(height) * width;
    auto* const to = static_cast<__half*>(p.to.coarse) + static_cast<long>(y) * width + x;
    const float values[] = {c.x, c.y, c.z, t.a.x, t.a.y, t.b.x, t.b.y};
#pragma unroll
    for (int i = 0; i < kernels::kTfixPyramid; ++i) to[i * plane] = __float2half_rn(values[i]);
    return;
  }
  const long at = static_cast<long>(y) * texel_row(width) + x;
  (size == 1 ? p.to.colours[0] : p.to.colours[1])[at] = ten_bits(c);
  auto* const traits = (size == 1 ? p.to.traits[0] : p.to.traits[1]) + at;
  traits[0] = ptx::half2_bits(t.a.x, t.a.y);
  // The second image starts where a texture may.
  constexpr long kBase = kernels::kTfixTexelBase / sizeof(std::uint32_t);
  traits[(static_cast<long>(height) * texel_row(width) + kBase - 1) / kBase * kBase] =
      ptx::half2_bits(t.b.x, t.b.y);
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

cudaError_t launch_image(const ImageParams& params, cudaStream_t stream) {
  const auto blocks = static_cast<unsigned>((params.height * params.width + kThreads - 1) / kThreads);
  if (params.planes != nullptr)
    image<true><<<blocks, kThreads, 0, stream>>>(params);
  else
    image<false><<<blocks, kThreads, 0, stream>>>(params);
  return cudaGetLastError();
}

cudaError_t launch_levels(cudaTextureObject_t image, const void* encoded, const Kept& to, int height,
                          int width, cudaStream_t stream) {
  LevelsParams p{.image = image,
                 .encoded = static_cast<const uint2*>(encoded),
                 .to = to,
                 .height = height,
                 .width = width};
  int blocks = 0;
  for (int i = 0; i < kSizes; ++i) {
    const kernels::TfixDims size = kernels::tfix_level(i, height, width);
    p.heights[i] = size.height;
    p.widths[i] = size.width;
    p.across[i] = (size.width + kTileWidth - 1) / kTileWidth;
    p.before[i] = blocks;
    blocks += p.across[i] * ((size.height + kTileHeight - 1) / kTileHeight);
  }
  levels<<<static_cast<unsigned>(blocks), kTileWidth * kTileHeight, 0, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::tfix
