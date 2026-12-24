// The last layer of ArtCNN (nets/artcnn/stream.cuh): from the last activation, the four phases of the
// enlarged luma.
#pragma once

#include <cstdint>

#include "gpu/nvidia/nets/artcnn/block.cuh"
#include "gpu/nvidia/nets/artcnn/luma.cuh"
#include "gpu/nvidia/nets/artcnn/points.cuh"
#include "gpu/nvidia/nets/artcnn/rows.cuh"

namespace kirari::gpu::cuda::artcnn {

// The two new rows of the activation give to six rows of the phases, as a product of polynomials: two of
// these are then done, the others wait in `late` for the next stage.
template <class S>
struct LastWorker {
  using Sums = std::uint32_t[4][2];  // by row, then by half of the mma
  const Block<S>& b;
  const int half;
  const Luma<S> luma;
  const Skip<S> skipped;  // with 32 channels: with 16, the warps of the image add it
  std::uint32_t w[kSums][S::kTaps][2];
  Sums late[2];  // by unit, or that of the turn first

  __device__ __forceinline__ LastWorker(const Block<S>& block, int which)
      : b(block), half(which), luma(block), skipped(block, which) {
    load_words(&w[0][0][0], S::kLast,
               b.p.weights + static_cast<long>(S::kEndsAt + half * S::kEndFours + S::kFirst / 4) * 32,
               b.lane);
    forget();
  }
  // inside: no border near.
  __device__ __forceinline__ void unit(int n, int side, bool inside, const Words&) {
    std::uint32_t done[kRows][2];
    rows(done, late[kShort ? 0 : side], n, side, inside);
    if (kShort)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t v = late[0][i >> 1][i & 1];
        late[0][i >> 1][i & 1] = late[1][i >> 1][i & 1];
        late[1][i >> 1][i & 1] = v;
      }
    // Where the image has read those of two stages before. By column of the enlarged pixels' pair, then the
    // upper phases and the lower ones.
    b.count(b.kWritten + side).wait(32 * (n - 1));
    const std::uint32_t at =
        b.sums(again(n), side) + half * (S::kPart / 2) + again(b.lane) * (S::kPart / 128);
#pragma unroll
    for (int h = 0; h < 2; ++h) sts64(at + h * (S::kPart / 4), {as_half2(done[0][h]), as_half2(done[1][h])});
    b.count(b.given(b.kSumsOf) + half).done();
  }
  __device__ __forceinline__ void skip(int, const Words&) {
    forget();
    if (S::kFinished) b.skip(b.come(kWide) + half);
    b.skip(b.done(kWide) + half);
    b.skip(b.given(b.kSumsOf) + half);
  }

 private:
  __device__ __forceinline__ void forget() {
#pragma unroll
    for (int i = 0; i < 16; ++i) late[i >> 3][i >> 1 & 3][i & 1] = 0U;
  }

  // The rows of a tap column at the point j of the product: 0, 1, −1, 1/2, −1/2 and infinity.
  __device__ __forceinline__ static void evaluate(int j, const std::uint32_t (&x)[kRows][4],
                                                  std::uint32_t (&v)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = j == 0   ? x[0][i]
             : j == 1 ? plus(x[0][i], x[1][i])
             : j == 2 ? minus(x[0][i], x[1][i])
             : j == 3 ? fma(.5F, x[1][i], x[0][i])
             : j == 4 ? fma(-.5F, x[1][i], x[0][i])
                      : x[1][i];
  }
  // The coefficients of the product from its values, some of which pack() has scaled.
  __device__ __forceinline__ static void interpolate(const std::uint32_t (&m)[kSums],
                                                     std::uint32_t (&s)[kSums]) {
    const std::uint32_t even = plus(m[1], m[2]), odd = minus(m[1], m[2]), near = plus(m[3], m[4]),
                        other = minus(m[3], m[4]);
    s[0] = m[0];
    s[5] = m[5];
    s[4] = fma(4.F, m[0], minus(even, near));
    s[2] = fma(-5.F, m[0], fma(-.25F, even, near));
    s[3] = fma(-1.25F, m[5], fma(-.5F, other, odd));
    s[1] = minus(fma(-1.F, m[5], fma(.75F, odd, 0U)), s[3]);
  }
  // From the address of a pair of columns: one of its columns in a row, for a chunk of the channels.
  __device__ __forceinline__ static constexpr int tap(int row, int e, int chunk) {
    return S::kLastFirst + row * S::kLastPlane + (e * S::kEights + 2 * chunk) * S::kLastRun;
  }

  __device__ __forceinline__ void rows(std::uint32_t (&done)[kRows][2], Sums& below, int n, int side,
                                       bool inside) const {
    // The rows of the luma have been there since the stage before.
    Frag light[kRows];
#pragma unroll
    for (Frag& v : light) v.r[0] = v.r[1] = 0U;
    if (S::kGroups == 1) skipped.add(light, luma, n, side, 0, inside);
    if (S::kFinished)
      Follower<S, kWide - 1>::finish(b, half, n, side, inside);
    else
      b.wait(b.given(kWide), 2 * n + side + 1);
    const std::uint32_t from[3]{reader(b, kWide, n, side, half, 2), reader(b, kWide, n, side, half, 1),
                                reader(b, kWide, n, side, half, 0)};
    const Count through = b.count(b.done(kWide) + half);
    const int chunk = S::kGroups == 1 ? half : 0;
    Frag sum[kSums];
#pragma unroll
    for (Frag& v : sum) v.r[0] = v.r[1] = 0U;
    // As for Turn: what is loaded for some products waits for those that come kAhead taps before them. An RTX
    // 20 loads it as early as it has registers: the wide layer waits for the place of what is read.
    constexpr int kEarly = S::kRoomy ? 0 : 4, kAhead = S::kRoomy ? 3 : 5;
    std::uint32_t two[S::kTaps][kRows][4], after[S::kTaps];
    const auto load = [&](int c, std::uint32_t held) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) ptx::ldmatrix4(two[c][r], from[c / 2] + held + tap(r, c & 1, chunk));
      if (c == S::kTaps - 1 && inside) through.done();
    };
#pragma unroll
    for (int c = 0; c < kEarly; ++c) load(c, 0U);
#pragma unroll
    for (int c = 0; c < S::kTaps; ++c) {
      const int next = c + kEarly;
      if (next < S::kTaps) load(next, next < kAhead ? 0U : after[next - kAhead]);
#pragma unroll
      for (int i = 0; i < kSums; ++i) {
        std::uint32_t v[4];
        evaluate(i, two[c], v);
        sum[i].mma(v, w[i][c][0], w[i][c][1]);
      }
      after[c] = sum[kSums - 1].r[0] & b.p.zero;
    }
    if (!inside) {
      take_borders(sum, below, from, chunk, n, side);
      through.done();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      std::uint32_t m[kSums], v[kSums];
#pragma unroll
      for (int i = 0; i < kSums; ++i) m[i] = sum[i].r[h];
      interpolate(m, v);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        done[r][h] = plus(v[r], below[r][h]);
        if (S::kGroups == 1) done[r][h] = plus(done[r][h], light[r].r[h]);
        below[r][h] = plus(v[r + 2], below[r + 2][h]);
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) below[r + 2][h] = v[r + 4];
    }
  }

  // What the borders have too much. A first or last column goes into the product, the others into the rows
  // that they give to: those of the pixel itself.
  __device__ __forceinline__ void take_borders(Frag (&sum)[kSums], Sums& below,
                                               const std::uint32_t (&from)[3], int chunk, int n,
                                               int side) const {
    const Stage s = b.stage(n);
    const int y = s.y + 2, x = s.x - S::kReach + S::kUnit * side + (S::kGroups == 2 ? 32 * half : 0);
    const auto& weights = skipped.borders;
    Frag extra[kRows];
#pragma unroll
    for (Frag& v : extra) v.r[0] = v.r[1] = 0U;
#pragma unroll 1
    for (unsigned met = borders_at(b.p, y, kRows, x); met != 0;) {
      const int which = next(met);
      const Border at(which);
      const int row = (at.row == 1 ? 0 : b.p.height - 1) - y,
                column = (at.column == 1 ? 0 : b.p.width - 1) - x;
      // Only the pair of the border keeps its inputs.
      const auto only = [&](std::uint32_t (&v)[4]) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
          if (at.column != 0 && column >> 1 != luma.pair + 8 * h) v[h] = v[2 + h] = 0U;
      };
      if (at.row == 0) {
        std::uint32_t taken[2 * kSums];
#pragma unroll
        for (int i = 0; i < 2 * kSums; i += 4) {
          const uint4 v = weights.four(which, (S::kBorderSums + i) / 4);
          taken[i] = v.x;
          taken[i + 1] = v.y;
          taken[i + 2] = v.z;
          taken[i + 3] = v.w;
        }
        std::uint32_t two[kRows][4];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          ptx::ldmatrix4(two[r], from[1] + tap(r, column & 1, chunk));
          only(two[r]);
        }
#pragma unroll
        for (int j = 0; j < kSums; ++j) {
          std::uint32_t v[4];
          evaluate(j, two, v);
          sum[j].mma(v, taken[2 * j], taken[2 * j + 1]);
        }
        continue;
      }
      const int taps = at.column == 0 ? S::kTaps : 1;
#pragma unroll 1
      for (int c = 0; c < taps; ++c) {
        const int t = at.column == 0 ? c : 2 + (column & 1);
        std::uint32_t v[4];
        ptx::ldmatrix4(v, (t < 2 ? from[0] : t < 4 ? from[1] : from[2]) + tap(row, t & 1, chunk));
        only(v);
        const uint4 taken = weights.four(which, S::kBorderSums / 4 + c / 2);
#pragma unroll
        for (int r = 0; r < kRows; ++r)
          if (r == row) extra[r].mma(v, c % 2 == 0 ? taken.x : taken.z, c % 2 == 0 ? taken.y : taken.w);
      }
    }
#pragma unroll
    for (int i = 0; i < 2 * kRows; ++i)
      below[2 + i / 2][i % 2] = plus(below[2 + i / 2][i % 2], extra[i / 2].r[i % 2]);
  }
};

}  // namespace kirari::gpu::cuda::artcnn
