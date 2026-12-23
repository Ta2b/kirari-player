// Sections: Sums; The image; The supports; Launch.
//
// The kernel of blend.h.
//
// A warp goes down a strip of 32 columns of the flow, one per lane, the 30 in the middle its own. A lane
// makes the pixels of the network around its point: two columns, and at its step n the rows 2 n - 1 and 2 n,
// which lie between the rows n - 1 and n of the flow. For each support, the flow and the confidence at these
// four pixels, then four fetches, which are added up while those of the next support are on their way.
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/texel.cuh"
#include "gpu/nvidia/nets/tfix/blend.h"
#include "gpu/nvidia/nets/tfix/flow.cuh"

namespace kirari::gpu::cuda::tfix {
namespace {

using resident::as_half2;
using resident::as_word;
using resident::within;
using residual::inverse;
using residual::over;

constexpr int kSupports = kernels::kTfixSupports, kColours = kernels::kTfixImage;
constexpr int kSide = 1, kUseful = 32 - 2 * kSide;  // columns of a strip
constexpr int kWarps = 8, kThreads = kWarps * 32;
// The lanes of a warp exchange lines of sixteen bytes each. Those of the ends read the free places next to
// them: nothing of what they make of that is kept. An exchange takes two lines, other ones than the exchange
// before, which the lanes may still be reading: the supports go by two pairs, the image has a third one.
constexpr int kLine = (kSide + 32 + kSide) * 16, kPair = 2 * kLine, kLines = 3 * kPair;
constexpr float kFar = 1.e6F;  // pixels: a flow beyond leads outside any image

struct Params {
  const Table* table = nullptr;
  LastFlow flow;
  const __half* confidence = nullptr;
  int strips = 0, rows = 0;  // rows of a strip: one more than the flow has
  int each = 0, more = 0;    // of a warp; the first `more` have another one
  unsigned by_rows = 0;      // inverse() of rows
};

// A lane: its point in the flow, and the sixteen bytes that are its own in shared memory.
struct Lane {
  int x;
  bool mine;  // whether its pixels are to write
  std::uint32_t line;
};

// --- Sums ---

__device__ __forceinline__ float sigmoid(float v) {
  constexpr float kLog2OfE = 1.44269504F;
  return ptx::inverse_fast(1.F + ptx::exp2_fast(-kLog2OfE * v));
}

// What the supports add up to at a pixel of the network.
struct Sum {
  float3 colours;
  float weight, trust;

  // `inside`: how much of the four texels around a position is in the image. A confidence that is not a
  // number gives nothing to its support.
  __device__ __forceinline__ void add(const Texel& texel, float confidence) {
    const float2 a = ptx::unpack_half2(texel.pair(0)), b = ptx::unpack_half2(texel.pair(1));
    const float inside = b.y, w = fmaxf(inside * sigmoid(confidence), 0.F),
                kept = sigmoid((w - .60009765625F) * 12.F), part = w * kept;
    colours = {fmaf(part, a.x, colours.x), fmaf(part, a.y, colours.y), fmaf(part, b.x, colours.z)};
    weight += part;
    trust += kept;
  }
  // What to add to this pixel of the middle frame.
  __device__ __forceinline__ float3 correction(float3 pixel) const {
    const float part = sigmoid((trust - .5F) * 4.F) * ptx::inverse_fast(1.F + weight);
    return {part * fmaf(-weight, pixel.x, colours.x), part * fmaf(-weight, pixel.y, colours.y),
            part * fmaf(-weight, pixel.z, colours.z)};
  }
};
// By rows, by columns.
using Sums = Sum[2][2];

// --- The image ---

// The network's image is the whole one.
class Whole {
 public:
  static constexpr int kBefore = 0;  // steps before the first one whose rows are written

  __device__ __forceinline__ Whole(const Params& params, const Lane& of)
      : p(params),
        lane(of),
        rgb(static_cast<const char*>(p.table->rgb)),
        out(static_cast<char*>(p.table->out)) {}

  // The pixels of the step n, on their way: by rows and colours, two columns at once.
  struct Asked {
    std::uint32_t of[2][kColours];
  };
  __device__ __forceinline__ Asked ask(int n) const {
    Asked a;
#pragma unroll
    for (int i = 0; i < 2 * kColours; ++i)
      a.of[i / kColours][i % kColours] = __ldg(reinterpret_cast<const std::uint32_t*>(
          rgb + at(i % kColours, min(max(2 * n - 1 + i / kColours, 0), 2 * p.flow.height - 1))));
    return a;
  }
  __device__ __forceinline__ void write(int n, const Asked& a, const Sums& sums, bool) {
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      const float2 r = ptx::unpack_half2(a.of[row][0]), g = ptx::unpack_half2(a.of[row][1]),
                   b = ptx::unpack_half2(a.of[row][2]);
      const float3 left = sums[row][0].correction({r.x, g.x, b.x}),
                   right = sums[row][1].correction({r.y, g.y, b.y});
      const std::uint32_t to[kColours] = {ptx::half2_bits(r.x + left.x, r.y + right.x),
                                          ptx::half2_bits(g.x + left.y, g.y + right.y),
                                          ptx::half2_bits(b.x + left.z, b.y + right.z)};
      const int y = 2 * n - 1 + row;
      if (!lane.mine || !within(y, 2 * p.flow.height)) continue;
#pragma unroll
      for (int c = 0; c < kColours; ++c) *reinterpret_cast<std::uint32_t*>(out + at(c, y)) = to[c];
    }
  }

 private:
  __device__ __forceinline__ long at(int colour, int y) const {
    const int width = 2 * p.flow.width, x = 2 * min(max(lane.x, 0), p.flow.width - 1);
    return ((colour * 2L * p.flow.height + y) * width + x) * 2;
  }

  const Params& p;
  const Lane& lane;
  const char* const rgb;
  char* const out;
};

// The network's image is the whole one with its pixels averaged by fours. What the network adds to it is
// enlarged twice, linear, half-pixel, and added to the whole image: at the step n, the rows 4 n - 3 to 4 n.
class Halved {
 public:
  static constexpr int kBefore = 1;

  __device__ __forceinline__ Halved(const Params& params, const Lane& of)
      : p(params),
        lane(of),
        rgb(static_cast<const char*>(p.table->rgb)),
        out(static_cast<char*>(p.table->out)) {}

  // The rows 4 n - 2 to 4 n + 1, four columns at once.
  struct Asked {
    uint2 of[4][kColours];
  };
  __device__ __forceinline__ Asked ask(int n) const {
    Asked a;
#pragma unroll
    for (int i = 0; i < 4 * kColours; ++i)
      a.of[i / kColours][i % kColours] = __ldg(reinterpret_cast<const uint2*>(
          rgb + at(i % kColours, min(max(4 * n - 2 + i / kColours, 0), 4 * p.flow.height - 1))));
    return a;
  }
  __device__ __forceinline__ void write(int n, const Asked& a, const Sums& sums, bool ready) {
    float3 more[2][2];
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      const float2 r = averages(a, row, 0), g = averages(a, row, 1), b = averages(a, row, 2);
      more[row][0] = sums[row][0].correction({r.x, g.x, b.x});
      more[row][1] = sums[row][1].correction({r.y, g.y, b.y});
    }
    // Outside the image, the border again.
#pragma unroll
    for (int column = 0; column < 2; ++column) {
      if (n == 0) more[0][column] = more[1][column];
      if (n == p.flow.height) more[1][column] = more[0][column];
    }
    Wide next[2];
    across(more[0], more[1], next);
#pragma unroll
    for (int row = 0; row < 4; ++row) {
      const int y = 4 * n - 3 + row;
      const Wide &first = row < 2 ? before : next[0], &second = row < 2 ? next[0] : next[1];
      const __half2 far = __float2half2_rn(row % 2 == 0 ? .25F : .75F),
                    near = __float2half2_rn(row % 2 == 0 ? .75F : .25F);
      const bool here = ready && lane.mine && within(y, 4 * p.flow.height);
#pragma unroll
      for (int c = 0; c < kColours; ++c) {
        const uint2 v = row == 0 ? last[c] : a.of[row - 1][c];
        const auto enlarged = [&](std::uint32_t pixels, int i) {
          return as_word(__hfma2(far, second.of[c][i], __hfma2(near, first.of[c][i], as_half2(pixels))));
        };
        const uint2 to = make_uint2(enlarged(v.x, 0), enlarged(v.y, 1));
        if (here) *reinterpret_cast<uint2*>(out + at(c, y)) = to;
      }
    }
    before = next[1];
#pragma unroll
    for (int c = 0; c < kColours; ++c) last[c] = a.of[3][c];
  }

 private:
  // Of a row of the network, what the four columns of a lane receive: by colours, two at once.
  struct Wide {
    __half2 of[kColours][2];
  };

  __device__ __forceinline__ static float2 averages(const Asked& a, int row, int colour) {
    const uint2 &u = a.of[2 * row][colour], &v = a.of[2 * row + 1][colour];
    const float2 left = ptx::unpack_half2(as_word(__hadd2(as_half2(u.x), as_half2(v.x)))),
                 right = ptx::unpack_half2(as_word(__hadd2(as_half2(u.y), as_half2(v.y))));
    return {.25F * (left.x + left.y), .25F * (right.x + right.y)};
  }
  // Two rows of corrections, with those of the lanes around.
  __device__ __forceinline__ void across(const float3 (&top)[2], const float3 (&bottom)[2],
                                         Wide (&to)[2]) const {
    uint4 mine[2];
#pragma unroll
    for (int column = 0; column < 2; ++column)
      mine[column] = make_uint4(ptx::half2_bits(top[column].x, top[column].y),
                                ptx::half2_bits(top[column].z, bottom[column].x),
                                ptx::half2_bits(bottom[column].y, bottom[column].z), 0U);
    const std::uint32_t line = lane.line + 2 * kPair;
    ptx::sts128(line, mine[0]);
    ptx::sts128(line + kLine, mine[1]);
    __syncwarp();
    uint4 left = ptx::lds128(line + kLine - 16), right = ptx::lds128(line + 16);
    if (lane.x <= 0) left = mine[0];
    if (lane.x >= p.flow.width - 1) right = mine[1];
    const auto halves = [](const uint4& v, int i) {
      const std::uint32_t word = i < 2 ? v.x : (i < 4 ? v.y : v.z);
      return __byte_perm(word, 0U, i % 2 == 0 ? 0x1010 : 0x3232);
    };
#pragma unroll
    for (int i = 0; i < 2 * kColours; ++i) {
      const std::uint32_t a = halves(mine[0], i), b = halves(mine[1], i),
                          around = __byte_perm(halves(left, i), b, 0x5410),
                          other = __byte_perm(a, halves(right, i), 0x5410);
      const __half2 near = __float2half2_rn(.75F), far = __float2half2_rn(.25F);
      __half2(&v)[2] = to[i / kColours].of[i % kColours];
      v[0] = __hfma2(near, as_half2(a), __hmul2(far, as_half2(around)));
      v[1] = __hfma2(near, as_half2(b), __hmul2(far, as_half2(other)));
    }
  }
  __device__ __forceinline__ long at(int colour, int y) const {
    const int width = 4 * p.flow.width, x = 4 * min(max(lane.x, 0), p.flow.width - 1);
    return ((colour * 4L * p.flow.height + y) * width + x) * 2;
  }

  const Params& p;
  const Lane& lane;
  const char* const rgb;
  char* const out;
  Wide before;           // the last row of the network
  uint2 last[kColours];  // and of the whole image
};

// --- The supports ---

template <class Image>
class Strip {
 public:
  __device__ __forceinline__ Strip(const Params& params, const Lane& of)
      : p(params), lane(of), flow(p.flow, 0, lane.x), pixel(2.F * lane.x + .5F) {}

  // The steps from `from` to `end`.
  __device__ __forceinline__ void run(int from, int end) const {
    Image image(p, lane);
    const int first = from - Image::kBefore;
    State z;
#pragma unroll
    for (int k = 0; k < kSupports; ++k) z.above[k] = value(ask(k, first - 1), first - 1);
    z.asked = ask(0, first);
    clear(z.sums);
#pragma unroll 1
    for (int n = first; n < end; ++n) {
      step<0>(n, z);
      step<1>(n, z);
      step<2>(n, z);
      step<3>(n, z);
      step<4>(n, z);
      step<5>(n, z);
      const typename Image::Asked pixels = image.ask(n);
      add(z);
      image.write(n, pixels, z.sums, n >= from);
      clear(z.sums);
    }
  }

 private:
  // Of a support at a row of the flow, on their way.
  struct Asked {
    Column::Asked<std::uint32_t> table[2];  // by rows
    std::uint32_t given;
    __half confidence;
    cudaTextureObject_t image;
  };
  // Three: twice the flow, then the confidence.
  struct State {
    Three above[kSupports];  // on the row before
    Asked asked;             // of the next support
    Texel texels[2][2];      // of the last one, by rows and by columns, on their way
    float confidence[2][2];
    Sums sums;
  };

  __device__ __forceinline__ Between down(int n) const {
    return between(n, p.flow.height, p.flow.down, p.flow.table_height);
  }
  __device__ __forceinline__ Asked ask(int k, int n) const {
    const Column column = flow.beside(p.flow, k);
    const int row = down(n).before;
    const long y = min(max(n, 0), p.flow.height - 1), x = min(max(lane.x, 0), p.flow.width - 1);
    return {{column.ask<std::uint32_t>(p.flow, row), column.ask<std::uint32_t>(p.flow, row + 1)},
            column.ask_given(p.flow, n),
            __ldg(p.confidence + (static_cast<long>(k) * p.flow.height + y) * p.flow.width + x),
            __ldg(&p.table->frames[frame_of(k)].image)};
  }
  __device__ __forceinline__ Three value(const Asked& a, int n) const {
    const float t = down(n).t;
    const float2 top = flow.value(a.table[0]), bottom = flow.value(a.table[1]),
                 given = ptx::unpack_half2(a.given);
    const auto twice = [](float v) { return fminf(fmaxf(2.F * v, -kFar), kFar); };
    return {twice(fmaf(t, bottom.x - top.x, top.x) + given.x),
            twice(fmaf(t, bottom.y - top.y, top.y) + given.y), __half2float(a.confidence)};
  }
  // Two rows of pixels, from what they are at the points of the lanes.
  __device__ __forceinline__ void across(std::uint32_t line, const Three (&rows)[2],
                                         Three (&to)[2][2]) const {
    ptx::sts128(line, make_uint4(__float_as_uint(rows[0].x), __float_as_uint(rows[0].y),
                                 __float_as_uint(rows[1].x), __float_as_uint(rows[1].y)));
    resident::sts64(line + kLine, __float_as_uint(rows[0].z), __float_as_uint(rows[1].z));
    __syncwarp();
#pragma unroll
    for (int column = 0; column < 2; ++column) {
      const std::uint32_t from = column == 0 ? line - 16U : line + 16U;
      const uint4 flows = ptx::lds128(from);
      const uint2 sure = resident::lds64_words(from + kLine);
      to[0][column] =
          mix(.25F, rows[0], {__uint_as_float(flows.x), __uint_as_float(flows.y), __uint_as_float(sure.x)});
      to[1][column] =
          mix(.25F, rows[1], {__uint_as_float(flows.z), __uint_as_float(flows.w), __uint_as_float(sure.y)});
    }
  }

  template <int K>
  __device__ __forceinline__ void step(int n, State& z) const {
    const Three now = value(z.asked, n);
    const cudaTextureObject_t image = z.asked.image;
    z.asked = ask((K + 1) % kSupports, K + 1 < kSupports ? n : n + 1);
    Three v[2][2];
    across(lane.line + K % 2 * kPair, {mix(.25F, z.above[K], now), mix(.75F, z.above[K], now)}, v);
    z.above[K] = now;
    if constexpr (K > 0) add(z);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = i / 2, column = i % 2;
      const Three& at = v[row][column];
      z.texels[row][column] = texel(image, pixel + static_cast<float>(column) + at.x,
                                    2.F * n - .5F + static_cast<float>(row) + at.y);
      z.confidence[row][column] = at.z;
    }
  }
  __device__ __forceinline__ static void add(State& z) {
#pragma unroll
    for (int i = 0; i < 4; ++i) z.sums[i / 2][i % 2].add(z.texels[i / 2][i % 2], z.confidence[i / 2][i % 2]);
  }
  __device__ __forceinline__ static void clear(Sums& sums) {
#pragma unroll
    for (int i = 0; i < 4; ++i) sums[i / 2][i % 2] = {{0.F, 0.F, 0.F}, 0.F, 0.F};
  }

  const Params& p;
  const Lane& lane;
  const Column flow;
  const float pixel;  // where its first pixel is, in the textures
};

template <class Image>
__global__ void __launch_bounds__(kThreads, 1) blend(const Params p) {
  extern __shared__ __align__(16) unsigned char raw[];
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int rank = static_cast<int>(blockIdx.x) * kWarps + warp;
  int from = rank * p.each + min(rank, p.more), left = p.each + (rank < p.more ? 1 : 0);
#pragma unroll 1
  while (left > 0) {
    const int strip = over(from, p.by_rows), row = from - strip * p.rows, count = min(left, p.rows - row);
    const int x = strip * kUseful - kSide + lane;
    const Lane at = {x, lane >= kSide && lane < kSide + kUseful && x < p.flow.width,
                     ptx::smem_u32(raw) + static_cast<std::uint32_t>(warp * kLines + (kSide + lane) * 16)};
    Strip<Image>(p, at).run(row, row + count);
    from += count;
    left -= count;
  }
}

}  // namespace

// --- Launch ---

cudaError_t launch_blend(const BlendParams& params, int blocks, cudaStream_t stream) {
  Params p;
  p.table = params.table;
  p.flow = params.flow;
  p.flow.scale();
  p.confidence = static_cast<const __half*>(params.confidence);
  p.strips = (p.flow.width + kUseful - 1) / kUseful;
  p.rows = p.flow.height + 1;
  p.by_rows = inverse(p.rows);
  const int warps = blocks * kWarps;
  p.each = p.strips * p.rows / warps;
  p.more = p.strips * p.rows % warps;
  if (params.half)
    blend<Halved><<<blocks, kThreads, kWarps * kLines, stream>>>(p);
  else
    blend<Whole><<<blocks, kThreads, kWarps * kLines, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::tfix
