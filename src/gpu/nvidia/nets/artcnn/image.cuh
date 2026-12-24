// The image comes in and goes out of a block of ArtCNN's kernel (nets/artcnn/stream.cuh).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/nets/artcnn/block.cuh"
#include "gpu/nvidia/nets/artcnn/luma.cuh"
#include "gpu/nvidia/nets/artcnn/points.cuh"
#include "gpu/nvidia/nets/artcnn/rows.cuh"

namespace kirari::gpu::cuda::artcnn {

// Red and blue less the luma around the pixels that a warp writes, from the image itself when the rings do
// not have them. The rows of a stage are asked for ahead.
template <class S>
struct Colours {
  const Block<S>& b;
  Pixel v[kRows + 2]
         [2];  // by row, in the column of the lane, and further out for the first and the last lane

  __device__ __forceinline__ bool edge() const { return b.lane == 0 || b.lane == 31; }
  __device__ __forceinline__ void ask(const Stage& s, int side) {
    const int x = s.x - S::kReach + S::kUnit * side + b.lane;
#pragma unroll
    for (int r = 0; r < kRows + 2; ++r) {
      const long row = static_cast<long>(min(max(s.y + r - 1, 0), b.p.height - 1)) * b.p.width;
#pragma unroll
      for (int i = 0; i < 2; ++i)
        if (i == 0 || edge())
          v[r][i].ask(b.p.in + (row + min(max(i == 0        ? x
                                              : b.lane == 0 ? x - 1
                                                            : x + 1,
                                              0),
                                          b.p.width - 1)) *
                                   2,
                      b.p.plane);
    }
  }
  // The columns before and after that of the lane, and its own between them.
  __device__ __forceinline__ void get(__half2 (&to)[kRows + 2][3]) const {
#pragma unroll
    for (int r = 0; r < kRows + 2; ++r) {
      __half2 out;
      v[r][0].luma(b.p, to[r][1]);
      v[r][1].luma(b.p, out);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const std::uint32_t of = __shfl_sync(~0U, as_word(to[r][1]), (b.lane + 31 + 2 * i) & 31);
        to[r][2 * i] = b.lane == 31 * i ? out : as_half2(of);
      }
    }
  }
};

// A warp brings half of the columns of a stage in, and writes those of a unit.
template <class S>
struct ImageWorker {
  const Block<S>& b;
  const int side, stages;
  const Luma<S> luma;
  const Skip<S> skipped;  // with 16 channels; the same for both halves of a unit
  typename Rings<S>::Asked asked;
  Colours<S> colours;

  __device__ __forceinline__ ImageWorker(const Block<S>& block, int which)
      : b(block), side(which), stages(block.stages()), luma(block), skipped(block, 0), colours{block, {}} {
    const Stage s = b.stage(0);
    luma.rings.ask(asked, s, side);
    if (!S::kColours) colours.ask(s, side);
  }
  // The rows of a stage come from the memory of the card while the warp does something else.
  __device__ __forceinline__ void in(int n) {
    if (n >= stages) return;
    b.wait(b.kWritten, n - S::kBack + 1);
    luma.rings.put(asked, b.stage(n), n, side);
    b.count(b.kLit + side).done();
    luma.rings.ask(asked, b.stage(min(n + 1, stages - 1)), side);
  }
  // The rows of the image that a stage gives: the bilinear colour, its share of the luma, and the enlarged
  // luma.
  __device__ __forceinline__ void out(int n) {
    if (n < 0) return;
    const Stage s = b.stage(n);
    if (S::kGroups == 1 || !s.gives) b.wait(b.given(b.kSumsOf), 2 * n + side + 1);
    if (s.gives) {
#pragma unroll(kShort ? 1 : S::kGroups)
      for (int g = 0; g < S::kGroups; ++g) write(s, n, g);
    } else {
      done();
    }
    if (!S::kColours) colours.ask(b.stage(min(n + 1, stages - 1)), side);
  }

 private:
  // The warp has read what it needs of the sums, and of the rings.
  __device__ __forceinline__ void done() const { b.count(b.kWritten + side).done(); }

  // The first column that a strip gives: its first ten lack their neighbours, unless the block has kept them.
  __device__ __forceinline__ static int first(const Stage& s) {
    return s.x > 0 && !s.follows ? s.x + S::kReach : 0;
  }
  // Two pixels of a colour. They are the first to leave the L2 where they would drive out the columns that
  // the blocks keep.
  __device__ __forceinline__ static void store(char* to, __half2 pixels) {
    auto* const at = reinterpret_cast<__half2*>(to);
    if (S::kKeeps)
      __stcs(at, pixels);
    else
      *at = pixels;
  }

  // The colour around the pixels of a lane, by row.
  using Around = __half2[kRows + 2][3];
  __device__ __forceinline__ void around(Around& to, int n, int across) const {
    if (S::kColours)
#pragma unroll
      for (int r = 0; r < kRows + 2; ++r)
#pragma unroll
        for (int c = 0; c < 3; ++c)
          // kBrief: two addresses for the twelve. The lanes that find nothing on their left give no pixel.
          to[r][c] = as_half2(
              lds32(S::kBrief ? luma.rings.colour(n, r / 2 * 2 - 8, across - 4) + r % 2 * S::kColour + 4 * c
                              : luma.rings.colour(n, r - 8, max(across - 4 + c, -S::kBefore))));
    else
      colours.get(to);
  }
  // Of the two warps of the last layer, or of one: a word per row, of the upper phases, then the lower ones.
  using Sums = uint4[S::kChunks];
  // The four pixels of the image that the row `row` of the stage gives in the columns of the lane. r: where
  // it is in what the lane has read.
  __device__ __forceinline__ void phases(const Stage& s, const Around& colour, const Sums& sums, int row,
                                         int r, int x) const {
    const Params& p = b.p;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      __half2 v[3];
#pragma unroll
      for (int c = 0; c < 3; ++c)
        v[c] = __hfma2(__float2half2_rn(.25F), colour[r + 2 * i][c],
                       __hmul2(__float2half2_rn(.75F), colour[r + 1][c]));
      const auto word = [&](const uint4& u) { return i == 0 ? r == 0 ? u.x : u.y : r == 0 ? u.z : u.w; };
      float2 light = __half22float2(as_half2(word(sums[0])));
      if (S::kChunks == 2) {
        const float2 more = __half22float2(as_half2(word(sums[S::kChunks - 1])));
        light = {light.x + more.x, light.y + more.y};
      }
      const __half2 middle = __hmul2(__float2half2_rn(.75F), v[1]);
      float out[3][2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float2 rb = __half22float2(__hfma2(__float2half2_rn(.25F), v[2 * e], middle));
        const float l = fminf(fmaxf(e == 0 ? light.x : light.y, p.low), p.high);
        out[0][e] = __saturatef(l + rb.x);
        out[1][e] = __saturatef(fmaf(p.blue, rb.y, fmaf(p.red, rb.x, l)));
        out[2][e] = __saturatef(l + rb.y);
      }
      char* const to = p.out + (static_cast<long>(2 * (s.y + row) + i) * p.width + x) * 4;
#pragma unroll
      for (int c = 0; c < 3; ++c) store(to + 4 * c * p.plane, __floats2half2_rn(out[c][0], out[c][1]));
    }
  }
  // kBrief: the second row where the first one was.
  __device__ __forceinline__ static void turn(Around& colour, Sums& sums) {
#pragma unroll
    for (int r = 1; r < kRows + 2; ++r)
#pragma unroll
      for (int c = 0; c < 3; ++c) colour[r - 1][c] = colour[r][c];
#pragma unroll
    for (uint4& u : sums) u.x = u.y, u.z = u.w;
  }

  __device__ __forceinline__ void write(const Stage& s, int n, int g) const {
    const int across = S::kUnit * side + 32 * g + b.lane, x = s.x - S::kReach + across;
    Around colour;
    around(colour, n, across);
    Sums sums;
    const std::uint32_t from = b.sums(n, side) + b.lane * (S::kPart / 64);
    if (S::kGroups == 2) {
      Frag light[kRows];
#pragma unroll
      for (Frag& v : light) v.r[0] = v.r[1] = 0U;
      skipped.add(light, luma, n, side, 32 * g, s.inside(side));
      if (g == 0) b.wait(b.given(b.kSumsOf), 2 * n + side + 1);
      // In place, by lane of the sums, then by column of the image.
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const std::uint32_t at = from - b.lane * (S::kPart / 128) + g * (S::kPart / 2) + h * (S::kPart / 4);
        const uint2 v = resident::lds64_words(at);
        sts64(at, {as_half2(plus(v.x, light[0].r[h])), as_half2(plus(v.y, light[1].r[h]))});
      }
      __syncwarp();
    }
#pragma unroll
    for (int w = 0; w < S::kChunks; ++w)
      sums[w] = ptx::lds128(from + (S::kGroups == 2 ? g : w) * (S::kPart / 2));
    if (g == S::kGroups - 1) done();
    if (x < first(s) || x >= b.p.width) return;
#pragma unroll(S::kBrief ? 1 : kRows)
    for (int row = 0; row < kRows; ++row) {
      if (s.y + row >= b.p.height) break;
      phases(s, colour, sums, row, S::kBrief ? 0 : row, x);
      if (S::kBrief) turn(colour, sums);
    }
  }
};

// The image goes out kLag stages after it came in: about the time that its rows take through the network,
// whose layers are a stage or less behind each other. In between, with 32 channels, the same warps make two
// activations, or one (Shape::kFinished).
template <class S>
__device__ __forceinline__ void image(const Block<S>& b, int half) {
  ImageWorker<S> work(b, half);
  if constexpr (S::kFollowed) {
    Follower<S, 1> second(b, half);
    Follower<S, 2> third(b, half);
    std::uint32_t words[4]{0U, 0U, 0U, b.word(0)};  // of the stages n - 3 to n
#pragma unroll 1
    for (int n = 0; n < work.stages + S::kLag; ++n) {
      __syncwarp();  // as in Block::skip
#pragma unroll(kUnits)
      for (int side = 0; side < 2; ++side) {
        if (!S::kFinished) third.unit(n - 3, side, words[0], words[1]);
        second.unit(n - 2, side, words[1], words[2]);
        if (side == 0)
          work.in(n);
        else
          work.out(n - S::kLag);
      }
#pragma unroll
      for (int i = 0; i < 3; ++i) words[i] = words[i + 1];
      words[3] = n < work.stages ? b.word(n + 1) : 0U;
    }
  } else {
#pragma unroll 1
    for (int n = 0; n < work.stages + S::kLag; ++n) {
      __syncwarp();  // as in Block::skip
      work.in(n);
      work.out(n - S::kLag);
    }
  }
}

}  // namespace kirari::gpu::cuda::artcnn
