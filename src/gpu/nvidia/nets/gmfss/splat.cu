// The kernels of GMFSS's splatting (nets/gmfss/splat.h). The weights, the sums and the normalization are in
// floats, rounded to halves once, at the end. Nearly all the time goes to bringing the features from the
// memory: a block reads those of neighbouring pixels, four in a row for each one written, and the L1 has most
// of them.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <limits>
#include <memory>
#include <string>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/gmfss/splat.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::cuda::splat {
namespace {

using resident::within;

// A contribution to a pixel.
struct Entry {
  int source;
  float weight;
};

}  // namespace

struct Index {
  unsigned* counts;  // the contributions to each pixel
  Entry* listed;     // the first ones: [rank][pixel]
  int* heads;        // the last one of the others, from which they follow each other
  Entry* chained;    // four per source; `source` is there the contribution before this one
  unsigned* crowds;  // how many pixels have too many to be followed
  unsigned* ranks;   // of such a pixel among them
  float* sums;       // of such a pixel: the weight, then the channels
};

namespace {

// --- Index ---

// The first contributions to a pixel have a place each, the next ones follow each other; a motion that takes
// more than kFollowed sources to a pixel makes a crowd of it, whose sums are made apart, by atomics.
constexpr unsigned kListed = 12, kFollowed = 128;
constexpr int kThreads = 256;
constexpr int kImage = kernels::kGmfssImagePlanes;

// The sums of a crowded pixel: the weight, the image at the first level, the features.
__host__ __device__ constexpr int before_features(int level) {
  return level == 0 ? 1 + kImage : 1;
}
// Each source gives four contributions at most.
constexpr std::int64_t most_crowds(std::int64_t pixels) {
  return 4 * pixels / (kFollowed + 1);
}

__host__ __device__ __forceinline__ Index placed(unsigned* counts, unsigned* crowds, char* rest, int pixels) {
  const std::int64_t n = pixels;
  auto* listed = reinterpret_cast<Entry*>(rest);
  Entry* chained = listed + kListed * n;
  auto* heads = reinterpret_cast<int*>(chained + 4 * n);
  auto* ranks = reinterpret_cast<unsigned*>(heads + n);
  return {.counts = counts,
          .listed = listed,
          .heads = heads,
          .chained = chained,
          .crowds = crowds,
          .ranks = ranks,
          .sums = reinterpret_cast<float*>(ranks + n)};
}

struct IndexParams {
  const __half* motions[2][kLevels];
  const __half* images[2];
  const char* features[2][kLevels];
  float s[2];
  unsigned* counts;  // of all the motions
  unsigned* crowds;  // one number per motion
  __half* instant;
  char* rest;
  std::int64_t first_byte[kLevels], bytes[kLevels];
  int first_count[kLevels];
  int first_block[kLevels];
  int channels[kLevels];
  int height, width;
};

// The element of a level, or of a side: the parameters cannot be indexed without a copy in memory.
template <class T>
__device__ __forceinline__ T of_level(const T (&v)[kLevels], int level) {
  return level == 0 ? v[0] : level == 1 ? v[1] : v[2];
}
template <class T>
__device__ __forceinline__ T of_side(const T (&v)[2], int side) {
  return side == 0 ? v[0] : v[1];
}

struct Motion {
  Index index;
  const __half* planes;
  float s;
  int height, width, pixels;
  int sums;  // of a crowded pixel
};
__device__ __forceinline__ Motion motion_of(const IndexParams& p, int side, int level) {
  Motion m;
  m.height = p.height >> level;
  m.width = p.width >> level;
  m.pixels = m.height * m.width;
  m.planes = side == 0 ? of_level(p.motions[0], level) : of_level(p.motions[1], level);
  m.s = of_side(p.s, side);
  m.sums = (level == 0 ? before_features(0) : before_features(1)) + of_level(p.channels, level);
  m.index =
      placed(p.counts + of_level(p.first_count, level) + side * m.pixels, p.crowds + side * kLevels + level,
             p.rest + of_level(p.first_byte, level) + side * of_level(p.bytes, level), m.pixels);
  return m;
}

// Where a source goes: between four pixels, and the share of each.
struct Landing {
  bool in = false;
  int left = 0, top = 0;
  float west = 0.F, east = 0.F, north = 0.F, south = 0.F;
  float factor = 0.F;

  __device__ __forceinline__ float weight(int right, int down) const {
    return factor * ((right == 0 ? west : east) * (down == 0 ? north : south));
  }
};
__device__ __forceinline__ Landing land(const Motion& m, int source) {
  Landing to;
  if (source >= m.pixels) return to;
  const int y = source / m.width, x = source - y * m.width;
  const float tx = static_cast<float>(x) + m.s * __half2float(__ldg(m.planes + source)),
              ty = static_cast<float>(y) + m.s * __half2float(__ldg(m.planes + m.pixels + source));
  if (!(tx > -1.F && ty > -1.F && tx < static_cast<float>(m.width) && ty < static_cast<float>(m.height)))
    return to;
  to.in = true;
  to.left = __float2int_rd(tx);
  to.top = __float2int_rd(ty);
  to.east = tx - static_cast<float>(to.left);
  to.south = ty - static_cast<float>(to.top);
  to.west = static_cast<float>(to.left + 1) - tx;
  to.north = static_cast<float>(to.top + 1) - ty;
  constexpr float kLimit = kernels::kGmfssMetricLimit;
  constexpr float kLog2E = 1.442695041F;
  to.factor = ptx::exp2_fast(kLog2E * m.s *
                             fminf(fmaxf(__half2float(__ldg(m.planes + 2 * m.pixels + source)), -kLimit),
                                   kLimit));
  return to;
}

// The contribution `node` (its source and its corner) to a pixel, of rank `rank` there. Each writes places of
// its own, which are only read once the launch is over.
__device__ __forceinline__ void put(const Motion& m, int pixel, unsigned rank, int node, float weight) {
  if (rank < kListed) {
    m.index.listed[static_cast<std::int64_t>(rank) * m.pixels + pixel] = {node / 4, weight};
  } else if (rank < kFollowed) {
    const int before = atomicExch(m.index.heads + pixel, node);
    m.index.chained[node] = {before, weight};
  } else if (rank == kFollowed) {
    const unsigned crowd = atomicAdd(m.index.crowds, 1U);
    m.index.ranks[pixel] = crowd;
    float* sums = m.index.sums + static_cast<std::int64_t>(crowd) * m.sums;
    for (int c = 0; c < m.sums; ++c) sums[c] = 0.F;
  }
}

__global__ void index_sources(const IndexParams p) {
  const auto block = static_cast<int>(blockIdx.x), side = static_cast<int>(blockIdx.y),
             lane = static_cast<int>(threadIdx.x % 32);
  const int level = block < p.first_block[1] ? 0 : block < p.first_block[2] ? 1 : 2;
  const Motion m = motion_of(p, side, level);
  const int source = (block - of_level(p.first_block, level)) * kThreads + static_cast<int>(threadIdx.x);
  if (side == 0 && level == 0 && source == 0) *p.instant = __float2half_rn(p.s[0]);
  const Landing to = land(m, source);
#pragma unroll
  for (int down = 0; down < 2; ++down) {
    const bool in = to.in && within(to.top + down, m.height);
    const bool west = in && to.left >= 0, east = in && to.left + 1 < m.width;
    const int left = (to.top + down) * m.width + to.left;
    // The right pixel of a source is most often the left one of the next: a single atomic then counts both.
    const int before = __shfl_up_sync(0xffffffffU, east ? left + 1 : -1, 1);
    const bool both = west && lane > 0 && before == left;
    const unsigned rank = west ? atomicAdd(m.index.counts + left, both ? 2U : 1U) : 0U;
    constexpr unsigned kNone = ~0U;
    const unsigned given = __shfl_down_sync(0xffffffffU, both ? rank + 1 : kNone, 1);
    const int node = 4 * source + 2 * down;
    if (west) put(m, left, rank, node, to.weight(0, down));
    if (east) {
      const unsigned other = lane < 31 && given != kNone ? given : atomicAdd(m.index.counts + left + 1, 1U);
      put(m, left + 1, other, node + 1, to.weight(1, down));
    }
  }
}

// value += v, once for the warp if it all goes to the same place.
__device__ void add(float* value, float v, bool together) {
  if (together) {
    for (int d = 16; d > 0; d /= 2) v += __shfl_down_sync(0xffffffffU, v, d);
    if (threadIdx.x % 32 != 0) return;
  }
  atomicAdd(value, v);
}

// The sums of the crowded pixels, a motion per row of the grid. A scene hardly ever has any: the blocks are
// few, and leave at once.
constexpr int kCrowdBlocks = 96;
__global__ void sum_crowds(const IndexParams p) {
  const int side = static_cast<int>(blockIdx.y) / kLevels, level = static_cast<int>(blockIdx.y) % kLevels;
  const Motion m = motion_of(p, side, level);
  if (*m.index.crowds == 0) return;
  const int channels = of_level(p.channels, level);
  const __half* image = of_side(p.images, side);
  const char* features = side == 0 ? of_level(p.features[0], level) : of_level(p.features[1], level);
  for (int source = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); source < m.pixels;
       source += static_cast<int>(gridDim.x * blockDim.x)) {
    const Landing to = land(m, source);
    if (!to.in) continue;
    for (int corner = 0; corner < 4; ++corner) {
      const int down = corner / 2, right = corner % 2;
      if (!within(to.top + down, m.height) || !within(to.left + right, m.width)) continue;
      const int pixel = (to.top + down) * m.width + to.left + right;
      if (m.index.counts[pixel] <= kFollowed) continue;
      const unsigned crowd = m.index.ranks[pixel];
      const unsigned active = __activemask();
      const bool together =
          active == 0xffffffffU && __all_sync(active, crowd == __shfl_sync(active, crowd, 0));
      float* sums = m.index.sums + static_cast<std::int64_t>(crowd) * m.sums;
      const float weight = to.weight(right, down);
      add(sums++, weight, together);
      if (level == 0)
        for (int c = 0; c < kImage; ++c)
          add(sums++, __half2float(image[static_cast<std::int64_t>(c) * m.pixels + source]) * weight,
              together);
      for (int c = 0; c < channels; ++c) {
        const std::int64_t at = static_cast<std::int64_t>(c / 8) * m.pixels + source;
        add(sums++, __half2float(reinterpret_cast<const __half*>(features)[at * 8 + c % 8]) * weight,
            together);
      }
    }
  }
}

// --- Sums ---

// A block: a row of pixels per warp.
constexpr int kAcross = 32, kHigh = 4;

// What the sums of a pixel come from.
struct Reached {
  const Index& index;
  int pixels, pixel;
  unsigned count;

  __device__ __forceinline__ bool crowded() const { return count > kFollowed; }
  // f(source, weight) for each contribution, outside a crowd.
  template <class F>
  __device__ __forceinline__ void each(F&& f) const {
    if (crowded()) return;
    const Entry* listed = index.listed + pixel;
    int node = count > kListed ? __ldg(index.heads + pixel) : 0;
#pragma unroll 1
    for (unsigned rank = 0; rank < count; ++rank) {
      int source;
      float weight;
      if (rank < kListed) {
        const uint2 e = __ldg(reinterpret_cast<const uint2*>(listed));
        source = static_cast<int>(e.x);
        weight = __uint_as_float(e.y);
        listed += pixels;
      } else {
        const uint2 e = __ldg(reinterpret_cast<const uint2*>(index.chained + node));
        source = node / 4;
        weight = __uint_as_float(e.y);
        node = static_cast<int>(e.x);
      }
      f(source, weight);
    }
  }
};
__device__ __forceinline__ Reached reached(const Index& index, int pixels, int pixel) {
  return {index, pixels, pixel, __ldg(index.counts + pixel)};
}
__device__ __forceinline__ float normalized_by(float weight) {
  return 1.F / (weight + kernels::kGmfssNormalizeEpsilon);
}
__device__ __forceinline__ Index of_side(const Index& a, const Index& b, int side) {
  return {.counts = side == 0 ? a.counts : b.counts,
          .listed = side == 0 ? a.listed : b.listed,
          .heads = side == 0 ? a.heads : b.heads,
          .chained = side == 0 ? a.chained : b.chained,
          .crowds = nullptr,
          .ranks = side == 0 ? a.ranks : b.ranks,
          .sums = side == 0 ? a.sums : b.sums};
}

struct RowsOut {
  char* data;
  resident::Ring ring;
  resident::Stride at;
  int from, to;

  __device__ __forceinline__ char* pixel(int y, int x) const {
    return data + static_cast<std::int64_t>(ring.at(y)) * at.row + x * at.pixel;
  }
};

// The groups of eight channels a block sums.
constexpr int kPass = 4;
struct FeatureParams {
  Index first, second;
  const char* from[2];
  int height, width;
  int groups;        // of a side
  int before, sums;  // of a crowded pixel: what comes before the features, and all of it
  RowsOut out;
};
__global__ void sum_features(const FeatureParams p) {
  const auto pass = static_cast<int>(blockIdx.z), passes = p.groups / kPass;
  const int side = pass < passes ? 0 : 1, group = (pass - side * passes) * kPass;
  const int x = static_cast<int>(blockIdx.x) * kAcross + static_cast<int>(threadIdx.x) % 32,
            y = p.out.from + static_cast<int>(blockIdx.y) * kHigh + static_cast<int>(threadIdx.x) / 32;
  if (x >= p.width || y >= p.out.to) return;
  const Index index = of_side(p.first, p.second, side);
  const int pixels = p.height * p.width;
  const Reached r = reached(index, pixels, y * p.width + x);
  const std::int64_t plane = std::int64_t{16} * pixels;
  const char* const from = of_side(p.from, side) + group * plane;

  float sum[8 * kPass]{}, weight = 0.F;
  r.each([&](int source, float w) {
    uint4 v[kPass];
#pragma unroll
    for (int g = 0; g < kPass; ++g) v[g] = __ldg(reinterpret_cast<const uint4*>(from + g * plane) + source);
#pragma unroll
    for (int g = 0; g < kPass; ++g) {
      const std::uint32_t words[4] = {v[g].x, v[g].y, v[g].z, v[g].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 pair = ptx::unpack_half2(words[j]);
        sum[8 * g + 2 * j] = fmaf(pair.x, w, sum[8 * g + 2 * j]);
        sum[8 * g + 2 * j + 1] = fmaf(pair.y, w, sum[8 * g + 2 * j + 1]);
      }
    }
    weight += w;
  });
  if (r.crowded()) {
    const float* sums = index.sums + static_cast<std::int64_t>(index.ranks[r.pixel]) * p.sums;
    weight = sums[0];
#pragma unroll
    for (int c = 0; c < 8 * kPass; ++c) sum[c] = sums[p.before + 8 * group + c];
  }

  const float scale = normalized_by(weight);
  char* const to = p.out.pixel(y, x) + static_cast<std::int64_t>(side * p.groups + group) * p.out.at.piece;
#pragma unroll
  for (int g = 0; g < kPass; ++g) {
    const auto word = [&](int j) {
      return ptx::half2_bits(sum[8 * g + 2 * j] * scale, sum[8 * g + 2 * j + 1] * scale);
    };
    *reinterpret_cast<uint4*>(to + static_cast<std::int64_t>(g) * p.out.at.piece) =
        make_uint4(word(0), word(1), word(2), word(3));
  }
}

struct ImageParams {
  Index first, second;
  const __half* from[2];
  const __half* middle;
  int height, width;
  int sums;  // of a crowded pixel
  RowsOut out;
};
__global__ void sum_images(const ImageParams p) {
  const int x = static_cast<int>(blockIdx.x) * kAcross + static_cast<int>(threadIdx.x) % 32,
            y = p.out.from + static_cast<int>(blockIdx.y) * kHigh + static_cast<int>(threadIdx.x) / 32;
  if (x >= p.width || y >= p.out.to) return;
  const int pixels = p.height * p.width, pixel = y * p.width + x;
  float3 image[2];
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const Index& index = side == 0 ? p.first : p.second;
    const Reached r = reached(index, pixels, pixel);
    const __half* const from = p.from[side];
    float3 sum{};
    float weight = 0.F;
    r.each([&](int source, float w) {
      sum.x = fmaf(__half2float(__ldg(from + source)), w, sum.x);
      sum.y = fmaf(__half2float(__ldg(from + pixels + source)), w, sum.y);
      sum.z = fmaf(__half2float(__ldg(from + 2 * pixels + source)), w, sum.z);
      weight += w;
    });
    if (r.crowded()) {
      const float* sums = index.sums + static_cast<std::int64_t>(index.ranks[pixel]) * p.sums;
      weight = sums[0];
      sum = make_float3(sums[1], sums[2], sums[3]);
    }
    const float scale = normalized_by(weight);
    image[side] = make_float3(sum.x * scale, sum.y * scale, sum.z * scale);
  }
  const float r = __half2float(__ldg(p.middle + pixel)), g = __half2float(__ldg(p.middle + pixels + pixel)),
              b = __half2float(__ldg(p.middle + 2 * pixels + pixel));
  char* const to = p.out.pixel(y, x);
  *reinterpret_cast<uint4*>(to) =
      make_uint4(ptx::half2_bits(image[0].x, image[0].y), ptx::half2_bits(image[0].z, r),
                 ptx::half2_bits(g, b), ptx::half2_bits(image[1].x, image[1].y));
  *reinterpret_cast<uint4*>(to + p.out.at.piece) = make_uint4(ptx::half2_bits(image[1].z, 0.F), 0U, 0U, 0U);
}

constexpr std::int64_t aligned(std::int64_t bytes) {
  return (bytes + 255) / 256 * 256;
}
unsigned blocks_of(int count, int size) {
  return static_cast<unsigned>((count + size - 1) / size);
}

}  // namespace

// --- Launches ---

GridInputs::GridInputs(int height, int width, const std::array<int, kLevels>& channels)
    : height_(height), width_(width), channels_(channels) {
  std::int64_t rest = 0;
  for (int level = 0; level < kLevels; ++level) {
    const auto l = static_cast<std::size_t>(level);
    const std::int64_t pixels = static_cast<std::int64_t>(height >> level) * (width >> level);
    first_count_[l] = counts_;
    counts_ += 2 * pixels;
    bytes_[l] = aligned(pixels * static_cast<std::int64_t>((kListed + 4) * sizeof(Entry) + 2 * sizeof(int)) +
                        most_crowds(pixels) * (before_features(level) + channels[l]) *
                            static_cast<std::int64_t>(sizeof(float)));
    first_byte_[l] = rest;
    rest += 2 * bytes_[l];
  }
}

std::unique_ptr<GridInputs> GridInputs::create(int height, int width,
                                               const std::array<int, kLevels>& channels, std::string& error) {
  constexpr int kWhole = 8 * kPass, kFactor = 1 << (kLevels - 1);
  const bool whole = std::ranges::all_of(channels, [](int c) { return c > 0 && c % kWhole == 0; });
  const std::int64_t pixels = static_cast<std::int64_t>(height) * width;
  // The number of a contribution, four per source, is an int.
  if (!whole || height <= 0 || width <= 0 || height % kFactor != 0 || width % kFactor != 0 ||
      pixels > std::numeric_limits<int>::max() / 16) {
    error = "size of the splats";
    return nullptr;
  }
  std::unique_ptr<GridInputs> made(new GridInputs(height, width, channels));
  const std::int64_t bytes = aligned(made->counted()) + made->first_byte_.back() + 2 * made->bytes_.back();
  cudaError_t result = made->memory_.allocate(static_cast<std::size_t>(bytes));
  if (result == cudaSuccess)
    result = made->middle_.allocate(static_cast<std::size_t>(kImage * pixels) * sizeof(__half));
  if (result != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    error = std::string("index of the splats: ") + cudaGetErrorString(result);
    return nullptr;
  }
  return made;
}

Index GridInputs::of(int side, int level) const {
  const auto l = static_cast<std::size_t>(level);
  const int pixels = (height_ >> level) * (width_ >> level);
  auto* const counts = memory_.as<unsigned>();
  char* const rest = memory_.as<char>() + aligned(counted());
  return placed(counts + first_count_[l] + static_cast<std::int64_t>(side) * pixels,
                counts + counts_ + side * kLevels + level, rest + first_byte_[l] + side * bytes_[l], pixels);
}

cudaError_t GridInputs::index(cudaStream_t stream, const std::array<Side, 2>& sides, float t) const {
  IndexParams p;
  int blocks = 0;
  for (int level = 0; level < kLevels; ++level) {
    const auto l = static_cast<std::size_t>(level);
    for (std::size_t side = 0; side < 2; ++side) {
      p.motions[side][level] = static_cast<const __half*>(sides[side].motions[l]);
      p.features[side][level] = static_cast<const char*>(sides[side].features[l]);
    }
    p.first_byte[level] = first_byte_[l];
    p.bytes[level] = bytes_[l];
    p.first_count[level] = static_cast<int>(first_count_[l]);
    p.first_block[level] = blocks;
    p.channels[level] = channels_[l];
    blocks += static_cast<int>(blocks_of((height_ >> level) * (width_ >> level), kThreads));
  }
  for (int side = 0; side < 2; ++side) {
    p.images[side] = static_cast<const __half*>(sides[static_cast<std::size_t>(side)].image);
    p.s[side] = kernels::gmfss_side_time(side, t);
  }
  p.counts = memory_.as<unsigned>();
  p.crowds = p.counts + counts_;
  p.instant = reinterpret_cast<__half*>(p.crowds + 2 * kLevels);
  p.rest = memory_.as<char>() + aligned(counted());
  p.height = height_;
  p.width = width_;
  const cudaError_t result = cudaMemsetAsync(p.counts, 0, static_cast<std::size_t>(counted()), stream);
  if (result != cudaSuccess) return result;
  index_sources<<<dim3(static_cast<unsigned>(blocks), 2), kThreads, 0, stream>>>(p);
  sum_crowds<<<dim3(kCrowdBlocks, 2 * kLevels), kThreads, 0, stream>>>(p);
  return cudaGetLastError();
}

void GridInputs::fill(cudaStream_t stream, int input, const void* first, const void* second,
                      const resident::Place& to, bands::Rows rows) const {
  const int level = std::max(input - 1, 0), channels = channels_[static_cast<std::size_t>(level)];
  const int height = height_ >> level, width = width_ >> level;
  const RowsOut out{.data = to.data, .ring = to.ring, .at = to.at, .from = rows.from, .to = rows.to};
  dim3 grid(blocks_of(width, kAcross), blocks_of(rows.count(), kHigh));
  if (input == 0) {
    const ImageParams p{.first = of(0, level),
                        .second = of(1, level),
                        .from = {static_cast<const __half*>(first), static_cast<const __half*>(second)},
                        .middle = middle_.as<const __half>(),
                        .height = height,
                        .width = width,
                        .sums = before_features(level) + channels,
                        .out = out};
    sum_images<<<grid, 32 * kHigh, 0, stream>>>(p);
    return;
  }
  const FeatureParams p{.first = of(0, level),
                        .second = of(1, level),
                        .from = {static_cast<const char*>(first), static_cast<const char*>(second)},
                        .height = height,
                        .width = width,
                        .groups = channels / 8,
                        .before = before_features(level),
                        .sums = before_features(level) + channels,
                        .out = out};
  grid.z = static_cast<unsigned>(2 * channels / (8 * kPass));
  sum_features<<<grid, 32 * kHigh, 0, stream>>>(p);
}

bands::Cost GridInputs::cost(int input) const {
  const int level = std::max(input - 1, 0);
  const int passes = input == 0 ? 1 : 2 * channels_[static_cast<std::size_t>(level)] / (8 * kPass);
  return {.launches = 1,
          .pieces = 1,
          .high = kHigh,
          .across = static_cast<int>(blocks_of(width_ >> level, kAcross)) * passes,
          .tile = input == 0 ? 3100. : 2650.,
          .start = 2500.};
}

}  // namespace kirari::gpu::cuda::splat
