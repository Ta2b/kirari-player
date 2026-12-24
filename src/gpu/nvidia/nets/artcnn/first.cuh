// The first layer of ArtCNN (nets/artcnn/stream.cuh): the first activation, from the luma.
#pragma once

#include <cstdint>

#include "gpu/nvidia/nets/artcnn/block.cuh"
#include "gpu/nvidia/nets/artcnn/luma.cuh"
#include "gpu/nvidia/nets/artcnn/points.cuh"
#include "gpu/nvidia/nets/artcnn/rows.cuh"
#include "gpu/nvidia/nets/artcnn/seam.cuh"

namespace kirari::gpu::cuda::artcnn {

template <class S>
struct FirstWorker {
  // With a single buffer for two units, the points that the wide layer reads last leave after the others.
  static constexpr bool kApart = S::buffers(0) == 1;
  const Block<S>& b;
  const int half;
  const Luma<S> luma;
  const BorderWeights<S> borders;
  std::uint32_t w[2][4][2];
  Held held;
  Row rest[2];    // these points
  int late = -1;  // the unit that lacks them
  Seam<S, 0> seam;

  __device__ __forceinline__ FirstWorker(const Block<S>& block, int which)
      : b(block), half(which), luma(block), borders(block, which), seam(block, which) {
    load_words(&w[0][0][0], S::kFirst, b.p.weights + static_cast<long>(S::kEndsAt + half * S::kEndFours) * 32,
               b.lane);
  }
  // inside: no border near.
  __device__ __forceinline__ void unit(int n, int side, bool inside, const Words& stages) {
    const int v = 2 * n + side;
    if (side == 1) seam.ask(stages.now, stages.after);
    end();
    b.wait(b.kLit, n + 1);
    Row to[kRows];
    rows(to, n, side, inside);
    b.wait(kApart ? b.come(0) : b.done(0), b.gone(0, v));
    Giver<S>(b, 0, n, side, half).rows(to, held, side, kApart ? rest : nullptr);
    seam.pass(stages.now, side, to);
    b.count(b.given(0) + half).done();
    late = v;
  }
  __device__ __forceinline__ void skip(int, const Words& stages) {
    end();
    held.forget();
    seam.ask(stages.now, stages.after);
    b.skip(b.given(0) + half);
    if (kApart) b.skip(b.kSecond + half);
  }

 private:
  // What the unit before still has to give.
  __device__ __forceinline__ void end() {
    if (!kApart || late < 0) return;
    b.wait(b.done(0), b.gone(0, late));
    const Giver<S> to(b, 0, late >> 1, late & 1, half);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      to.point(3 * (i >> 2), i & 1, i >> 1 & 1, rest[i >> 2].e[i >> 1 & 1].h[i & 1]);
    b.count(b.kSecond + half).done();
    late = -1;
  }

  __device__ __forceinline__ void rows(Row (&to)[kRows], int n, int side, bool inside) const {
    const int across = S::kUnit * side + (S::kGroups == 2 ? 32 * half : 0), left = 2 + across;
    const std::uint32_t from = luma.rings.light(n, -2, left);
    Frag sum[kRows][4];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
      for (int o = 0; o < 4; ++o) sum[r][o].r[0] = sum[r][o].r[1] = 0U;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        std::uint32_t a[4];
        luma.template window<false>(a, c, from + r * S::kLight);
#pragma unroll
        for (int o = 0; o < 4; ++o) sum[r][o].mma(a, w[c][o][0], w[c][o][1]);
      }
    }
    const Stage s = b.stage(n);
    const int y = s.y + S::kReach, x = s.x + across;
    if (!inside)
#pragma unroll
      for (int r = 0; r < kRows; ++r)
#pragma unroll 1
        for (unsigned met = borders_at(b.p, y + r, 1, x); met != 0;) {
          const int i = next(met);
          const uint4 taken = borders.four(i, 0);
          std::uint32_t a[2];
          luma.border(a, Border(i), n, r - 2, left, x);
          sum[r][0].mma(a, taken.x);
          sum[r][1].mma(a, taken.y);
          sum[r][2].mma(a, taken.z);
          sum[r][3].mma(a, taken.w);
        }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        to[r].e[i >> 1].h[i & 1] = four(sum[r][2 * (i >> 1)], sum[r][2 * (i >> 1) + 1], i & 1);
      rectify(to[r].e[0]);
      rectify(to[r].e[1]);
      if (!inside) bound(to[r], b.p, y + r, x, luma.pair);
    }
  }
};

// With 32 channels, the same warps make the second activation too, from what the first wide layer left at the
// stage before.
template <class S>
struct FirstAndFollower {
  FirstWorker<S> first;
  Follower<S, 0> next;

  __device__ __forceinline__ FirstAndFollower(const Block<S>& b, int half) : first(b, half), next(b, half) {}
  __device__ __forceinline__ void unit(int n, int side, bool inside, const Words& stages) {
    next.unit(n - 1, side, stages.before, stages.now);
    first.unit(n, side, inside, stages);
  }
  __device__ __forceinline__ void skip(int n, const Words& stages) {
    first.skip(n, stages);
    next.unit(n - 1, 0, stages.before, stages.now);
    next.unit(n - 1, 1, stages.before, stages.now);
  }
};

}  // namespace kirari::gpu::cuda::artcnn
