// The wide layers of ArtCNN with 16 channels (nets/artcnn/stream.cuh): a warp has half of the pairs of
// columns of a unit, all the outputs, and every weight in its registers.
#pragma once

#include <cstdint>

#include "gpu/nvidia/nets/artcnn/block.cuh"
#include "gpu/nvidia/nets/artcnn/rows.cuh"

namespace kirari::gpu::cuda::artcnn {

// F(2, 3) both ways, with half of its additions left to the products: a sum of products goes on from what
// the additions before it gave. The points 1 and −1 of the rows first: for them, half of the points 0 and
// infinity of the columns, whose sum and difference go into the sums of the points 1 and −1. Then the sum
// and the difference of both rows of points, which go into those of the points 0 and infinity.
template <class S>
struct Wide {
  std::uint32_t w[kPoints][kPoints][2][2];  // by point of the rows, of the columns, then by tile
  uint2 bias;

  __device__ __forceinline__ Wide(const uint4* weights, int lane) {
    constexpr int kWords = kPoints * kPoints * 4;
    load_words(&w[0][0][0][0], kWords, weights, lane);
    bias = __ldg(reinterpret_cast<const uint2*>(weights + kWords / 4 * 32 + lane));
  }

  // The products of the point y of the rows by the points 0 and infinity of the columns, or by 1 and −1.
  // before(i): what the warp does before the product i, that of the sums s[i % 2][i / 2].
  template <bool kEnds, class Before>
  __device__ __forceinline__ void products(Frag (&s)[2][2], int y, const std::uint32_t (&e)[4][4], Turn& turn,
                                           const Before& before) const {
    std::uint32_t d[2][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      d[0][k] = kEnds ? minus(e[0][k], e[2][k]) : plus(e[1][k], e[2][k]);
      d[1][k] = kEnds ? minus(e[3][k], e[1][k]) : minus(e[2][k], e[1][k]);
    }
    turn.done(d[1][3]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int x = i & 1, o = i >> 1, point = kEnds ? 3 * x : 1 + x;
      before(i);
      s[x][o].mma(d[x], w[y][point][o][0], w[y][point][o][1]);
    }
  }
  static constexpr int kSlots = 8;  // the products of a point of the rows
  // from: the pair of columns before that of the lane, and its own. before(i): before the product i.
  template <bool kEndsFirst, class Before>
  __device__ __forceinline__ void row(Frag (&s)[2][2], int y, const std::uint32_t (&from)[2], Turn& turn,
                                      const Before& before) const {
    std::uint32_t e[4][4];
    const auto load = [&](int x) {
      ptx::ldmatrix4(e[x], turn.after(from[x >> 1]) + y * S::kPlane + (x & 1) * S::kEights * S::kRun);
    };
#pragma unroll
    for (int x = 0; x < 4; ++x)
      if (kEndsFirst || x == 1 || x == 2) load(x);
    products<kEndsFirst>(s, y, e, turn, before);
    if (!kEndsFirst) {
      load(0);
      load(3);
    }
    products<!kEndsFirst>(s, y, e, turn, [&](int i) {
      if (i % 2 == 0) cross(s[0][i >> 1], s[1][i >> 1]);
      before(4 + i);
    });
  }
  using Sums = Frag[kRows][2][2];
  // The first row, and what the second one has from the same points.
  template <class Before>
  __device__ __forceinline__ void first(Sums& v, const std::uint32_t (&from)[2], Turn& turn,
                                        const Before& before) const {
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
      for (int x = 0; x < 2; ++x)
#pragma unroll
        for (int i = 0; i < 4; ++i) v[r][x][i >> 1].r[i & 1] = r == 0 ? (i < 2 ? bias.x : bias.y) : 0U;
    row<true>(v[0], 1, from, turn, before);
    row<true>(v[1], 2, from, turn, [&](int i) { before(kSlots + i); });
    row<false>(v[0], 0, from, turn, [&](int i) {
      if (i < 4) cross(v[0][i & 1][i >> 1], v[1][i & 1][i >> 1]);
      before(2 * kSlots + i);
    });
  }
  template <class Before>
  __device__ __forceinline__ void second(Sums& v, const std::uint32_t (&from)[2], Turn& turn,
                                         const Before& before) const {
    row<false>(v[1], 3, from, turn, before);
  }
  __device__ __forceinline__ static Row row_of(const Sums& v, int r) {
    Row to;
#pragma unroll
    for (int i = 0; i < 4; ++i) to.e[i >> 1].h[i & 1] = four(v[r][i >> 1][0], v[r][i >> 1][1], i & 1);
    return to;
  }
};

// Those of kSteps steps, spread over kSlots products, that come before the product `slot`.
template <int kSteps, int kSlots, class Step>
__device__ __forceinline__ void spread(int slot, const Step& step) {
#pragma unroll
  for (int i = 0; i < kSteps; ++i)
    if (i * kSlots / kSteps == slot) step(i);
}

// kLast: the last of the three, whose rows go as they are. An RTX 20 has a single code for all.
//
// What a unit gives leaves during later products, for the pipe of these to be always busy: its first row
// during those of the second one, and this one during the first products of the next unit, which ends the
// unit.
template <class S, bool kLast>
struct WideWorker {
  // Whether the next unit ends this one. On an RTX 20, two units take the same place in turn: it is given
  // back in two parts, the points that the first products have read, then the others.
  static constexpr bool kLate = !kShort;
  const Block<S>& b;
  const int layer, half;
  const Wide<S> w;
  Held held;
  Row below;          // the second row of the unit before
  bool seen = false;  // the inputs of the next unit

  __device__ __forceinline__ WideWorker(const Block<S>& block, int number, int which)
      : b(block),
        layer(kShort || kLast ? number
              : number == 0   ? 0
                              : 1),  // for the compiler to know that it is no other one
        half(which),
        w(b.p.weights + static_cast<long>(2 * layer + half) * S::kWideFours * 32, b.lane) {
    clear(below);
    // The first unit ends one that nobody gave.
    if (kLate) {
      b.owe(b.done(layer) + half);
      b.owe(b.given(layer + 1) + half);
    }
  }

  // Zeros outside the image.
  __device__ __forceinline__ void limit(Row& v, int n, int side, int r) const {
    const Stage s = b.stage(n);  // again: no register for it during the products
    bound(v, b.p, s.y + S::kReach - 1 - layer + r, s.x - 1 - layer + S::kUnit * side + 32 * half,
          again(b.lane) >> 2);
  }

  __device__ __forceinline__ bool plain() const { return kShort ? layer + 1 == kWide : kLast; }
  __device__ __forceinline__ Giver<S> giver(int n, int side) const {
    return Giver<S>(b, plain() ? kWide : layer + 1, n, side, half);
  }
  __device__ __forceinline__ bool room(int v) const {
    return b.reached(kLate || plain() ? b.done(layer + 1) : b.come(layer + 1), b.gone(layer + 1, v));
  }
  // The first row of a unit, by steps. above: the two rows before it.
  static constexpr int kFirstSteps = 8;
  __device__ __forceinline__ void give_first(int i, const Giver<S>& to, Row& row, Two (&above)[2], int side) {
    const int e = i / 4, h = i % 4 - 1;
    if (h < 0) {
      rectify(row.e[e]);
      if (plain()) return;
#pragma unroll
      for (int r = 0; r < kRows; ++r) above[r] = held.get(side, r, e);
    } else if (h < 2) {
      const Four v = row.e[e].h[h];
      if (plain()) {
        to.plain(0, h, e, row.e[e]);
      } else {
        to.point(0, h, e, above[0].h[h] - v);
        to.point(1, h, e, above[1].h[h] + v);
        to.point(2, h, e, v - above[1].h[h]);
      }
    } else if (!plain()) {
      held.put(side, 0, e, row.e[e]);
    }
  }
  // The second one, then the end of the unit. near: the row above its first one.
  static constexpr int kSecondSteps = 5, kEnd = 4;  // these before the first products
  __device__ __forceinline__ void give_second(int i, const Giver<S>& to, Two& near, int side) {
    const int e = i / 2;
    if (e == 2) {
      Count::settle();
      if (kLate) b.count(b.done(layer) + half).add();
      b.count(b.given(layer + 1) + half).add();
    } else if (i % 2 == 0) {
      rectify(below.e[e]);
      if (!plain()) near = held.get(side, 1, e);
    } else {
#pragma unroll
      for (int h = 0; h < 2; ++h)
        if (plain())
          to.plain(1, h, e, below.e[e]);
        else
          to.point(3, h, e, below.e[e].h[h] - near.h[h]);
      if (!plain()) held.put(side, 1, e, below.e[e]);
    }
  }

  // inside: no border near.
  __device__ __forceinline__ void unit(int n, int side, bool inside, const Words&) {
    using Net = Wide<S>;
    const int v = 2 * n + side;
    b.watch(b.given(layer), v + 1, seen);
    const std::uint32_t from[2]{reader(b, layer, n, side, half, 1), reader(b, layer, n, side, half, 0)};
    Turn turn{b.p.zero};
    typename Net::Sums sums;
    Two near, above[2];
    bool free = false;
    {
      const Giver<S> old = giver(side == 0 ? n - 1 : n, 1 - side);
      w.first(sums, from, turn, [&](int slot) {
        if (kLate && slot < kEnd)
          spread<kSecondSteps, kEnd>(slot, [&](int i) { give_second(i, old, near, 1 - side); });
        if (slot != 3 * Net::kSlots - 4) return;
        if (!kLate) b.count(b.come(layer) + half).done();
        free = room(v);
      });
    }
    Row row = Net::row_of(sums, 0);
    if (!inside) limit(row, n, side, 0);
    while (!free) free = room(v);
    const Giver<S> to = giver(n, side);
    w.second(sums, from, turn, [&](int slot) {
      spread<kFirstSteps, Net::kSlots>(slot, [&](int i) { give_first(i, to, row, above, side); });
      if (kLate && slot == Net::kSlots - 2) seen = b.reached(b.given(layer), v + 2);
      if (!kLate && slot == Net::kSlots / 2) b.count(b.done(layer) + half).done();
    });
    below = Net::row_of(sums, 1);
    if (!inside) limit(below, n, side, 1);
    if (!kLate) b.watch(b.done(layer + 1), b.gone(layer + 1, v));
#pragma unroll
    for (int i = 0; i < (kLate ? 0 : kSecondSteps); ++i) give_second(i, to, near, side);
    held.turn();
  }
  __device__ __forceinline__ void skip(int n, const Words&) {
    if (kLate) {
      const Giver<S> to = giver(0, 1);
      Two near;
#pragma unroll
      for (int i = 0; i < kSecondSteps; ++i) give_second(i, to, near, 1);
    }
    held.forget();
    clear(below);
    seen = false;
    b.skip(b.done(layer) + half, kLate ? 1 : 2);
    if (!kLate) b.skip(b.come(layer) + half);
    b.skip(b.given(layer + 1) + half, kLate ? 1 : 2);
    // The next unit ends the right one, with zeros in its place.
    while (kLate && !room(2 * n + 1)) {
    }
  }
};

}  // namespace kirari::gpu::cuda::artcnn
