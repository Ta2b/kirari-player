// The wide layers of ArtCNN with 32 channels (nets/artcnn/stream.cuh): two warps for the products, and two
// others for the activation that follows.
#pragma once

#include <cstdint>

#include "gpu/nvidia/nets/artcnn/block.cuh"
#include "gpu/nvidia/nets/artcnn/rows.cuh"
#include "gpu/nvidia/nets/artcnn/seam.cuh"

namespace kirari::gpu::cuda::artcnn {

// a + b, made again at each turn of a loop: the compiler would make it once and keep it in a register. other:
// the same number by the opposite ones, for it not to keep that of the unit before either.
__device__ __forceinline__ std::uint32_t sum_again(std::uint32_t a, std::uint32_t b, bool other) {
  std::uint32_t v;
  if (other)
    asm volatile("{ .reg .b32 n; neg.f16x2 n, %1; sub.f16x2 n, n, %2; neg.f16x2 %0, n; }"
                 : "=r"(v)
                 : "r"(a), "r"(b));
  else
    asm volatile("add.f16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b));
  return v;
}

// The warps of a layer have all of its outputs, each of them at two of the four points of the rows: they
// transform their inputs once, where halves of the outputs would both do it. What a warp has at its first
// point goes to a row; its second point adds to it, for the other row.
//
// They do nothing but the products and the additions before them, in a stretch of code without a branch: the
// sums go where the next activation will be, during later products, and other warps finish the work there
// (Follower). The point −1 of the columns comes from the three others, to which it adds up: there is no room
// for all the weights.
template <class S>
struct PointsWorker {
  static constexpr int kTiles = S::kChannels / 8, kKept = kPoints - 1;
  static constexpr int kGroup = 2 * kTiles;  // products of the same inputs
  // Whether the second points of a unit come after its start, or leave late: with a single buffer.
  static constexpr bool kApart = !S::kRoomy;
  using Sums = Frag[2][kTiles];  // by point of the columns, then by column
  const Block<S>& b;
  const int layer, half;
  std::uint32_t w[2][kKept][S::kChunks][kTiles][2];  // 0, 1 and infinity
  uint4 bias;

  __device__ __forceinline__ PointsWorker(const Block<S>& block, int number, int which)
      : b(block), layer(number), half(which) {
    const uint4* const from = b.p.weights + static_cast<long>(2 * layer + half) * S::kWideFours * 32;
    constexpr int kWords = kKept * S::kChunks * kTiles * 2, kSkipped = S::kChunks * kTiles * 2;
#pragma unroll
    for (int i = 0; i < 2; ++i)
      load_words(&w[i][0][0][0][0], kWords, from + i * (kWords + kSkipped) / 4 * 32, b.lane);
    bias = __ldg(from + (S::kWideFours - 1) * 32 + b.lane);
  }

  // Where the lane has a pair of columns of an activation, at the first point of the warp. back: how many
  // pairs before its own.
  __device__ __forceinline__ std::uint32_t mine(int activation, int n, int side, int lane, int back) const {
    return b.near_place(activation, n, side, (lane & 15) - back) +
           static_cast<unsigned>((lane >> 4) * S::kRun + half * 2 * S::kPlane);
  }

  // Whether a unit can start: its inputs are there, and nobody reads the first points of the one whose place
  // its sums take any more.
  __device__ __forceinline__ bool there(int v) const {
    return b.reached(b.given(layer), v + 1) && (kApart || untouched(v));
  }
  __device__ __forceinline__ bool untouched(int v) const {
    return b.reached(b.come(layer + 1), b.gone(layer + 1, v));
  }
  // What a unit still lacks in its middle when there are not two buffers for all.
  __device__ __forceinline__ bool half_there(int v) const {
    return b.reached(layer == 0 ? b.kSecond : b.given(layer), v + 1) & untouched(v);
  }
  // Whether nobody reads the place of its second sums any more either.
  __device__ __forceinline__ bool free(int v) const {
    return b.reached(b.done(layer + 1), b.gone(layer + 1, v));
  }
  // Two of the tiles of a point of the columns. to: where the lane has its pair in the next activation.
  __device__ __forceinline__ static void leave(std::uint32_t to, const Sums& v, int x, int two) {
    const Frag &one = v[x][2 * two], &other = v[x][2 * two + 1];
    ptx::sts128(to + (x * S::kEights + 2 * two) * S::kRun,
                make_uint4(one.r[0], one.r[1], other.r[0], other.r[1]));
  }

  // A unit under way: where its inputs are, and its sums.
  struct Unit {
    int n, side;
    std::uint32_t from[2];  // the pair of columns before that of the lane, and its own
    Turn turn;
    Sums s;
    // A column of the inputs at a point of the warp, for a chunk of the channels.
    __device__ __forceinline__ void load(std::uint32_t (&to)[4], int point, int c, int x) const {
      ptx::ldmatrix4(to,
                     turn.after(from[x >> 1]) + point * S::kPlane + ((x & 1) * S::kEights + 2 * c) * S::kRun);
    }
  };
  // The products of inputs at a point of the warp by the points 0 and infinity of the columns, or by 1 and
  // −1. before(i): what the warp does before the product i.
  template <bool kEnds, class Before>
  __device__ __forceinline__ void products(Unit& u, int point, int c, const std::uint32_t (&e)[4][4],
                                           const Before& before) const {
    std::uint32_t d[2][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      d[0][k] = kEnds ? minus(e[0][k], e[2][k]) : plus(e[1][k], e[2][k]);
      d[1][k] = kEnds ? minus(e[3][k], e[1][k]) : minus(e[2][k], e[1][k]);
    }
    u.turn.done(d[1][3]);
#pragma unroll
    for (int i = 0; i < kGroup; ++i) {
      const int x = i & 1, o = i >> 1;
      before(i);
      std::uint32_t v[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const auto of = [&](int column) { return w[point][column][c][o][k]; };
        if (kEnds || x == 0) {
          v[k] = of(kEnds ? 2 * x : 1);
        } else {
          // The ends weigh half at the first point (pack_points).
          const std::uint32_t ends = sum_again(of(0), of(2), kUnits == 2 && u.side == 1);
          v[k] = point == 0
                     ? as_word(__hfma2(__float2half2_rn(2.F), as_half2(ends), __hneg2(as_half2(of(1)))))
                     : minus(ends, of(1));
        }
      }
      u.s[x][o].mma(d[x], v[0], v[1]);
    }
  }

  // The first point of the warp: half of the points 0 and infinity of the columns, whose sum and difference
  // go into the sums of the points 1 and −1. Returns whether what the unit lacks for the second one is there.
  __device__ __forceinline__ bool first(Unit& u) const {
    std::uint32_t e[S::kChunks][4][4];
#pragma unroll
    for (int c = 0; c < S::kChunks; ++c) {
#pragma unroll
      for (int x = 0; x < 4; ++x) u.load(e[c][x], 0, c, x);
      products<true>(u, 0, c, e[c], [&](int i) {
        if (c != 1 || i != 1) return;
        Count::settle();
        b.count(b.come(layer) + half).add();
      });
    }
    bool ready = !kApart;
#pragma unroll
    for (int c = 0; c < S::kChunks; ++c)
      products<false>(u, 0, c, e[c], [&](int i) {
        if (kApart && c == S::kChunks - 1 && i == kGroup - 4) ready = half_there(2 * u.n + u.side);
        if (c != 0 || i % 2 != 0) return;
        cross(u.s[0][i >> 1], u.s[1][i >> 1]);
        const std::uint32_t more = i == 0 ? bias.x : i == 2 ? bias.y : i == 4 ? bias.z : bias.w;
#pragma unroll
        for (std::uint32_t& to : u.s[0][i >> 1].r) to = plus(to, more);
      });
    return ready;
  }
  // The second one, during which the sums of the first leave. The sums and the differences of its points 1
  // and −1 are the columns, and get the other points 0 and infinity. Returns whether the place of its own
  // sums is free.
  __device__ __forceinline__ bool second(Unit& u) const {
    const std::uint32_t to = mine(layer + 1, u.n, u.side, again(b.lane), 0);
    std::uint32_t e[S::kChunks][4][4];
#pragma unroll
    for (int c = 0; c < S::kChunks; ++c) {
      u.load(e[c][1], 1, c, 1);
      u.load(e[c][2], 1, c, 2);
      products<false>(u, 1, c, e[c], [&](int i) {
        if (c == 0 && (i & 2) == 0) leave(to, u.s, i & 1, i >> 2);
      });
    }
    bool gone = false;
#pragma unroll
    for (int c = 0; c < S::kChunks; ++c) {
      u.load(e[c][0], 1, c, 0);
      u.load(e[c][3], 1, c, 3);
      products<true>(u, 1, c, e[c], [&](int i) {
        if (c == 0 && i % 2 == 0) cross(u.s[0][i >> 1], u.s[1][i >> 1]);
        if (c == S::kChunks - 1 && i == kGroup - 4) gone = free(2 * u.n + u.side);
      });
    }
    return gone;
  }
  // Returns whether the next unit can start at once.
  __device__ __forceinline__ bool unit(int n, int side) const {
    const int lane = again(b.lane), v = 2 * n + side;
    Unit u{n, side, {mine(layer, n, side, lane, 1), mine(layer, n, side, lane, 0)}, Turn{b.p.zero}, {}};
    bool ready = first(u);
    while (!ready) ready = half_there(v);
    bool gone = second(u);
    // The sums of the second point leave at once, not during the next unit: this one may itself wait for what
    // others make of them.
    while (!gone) gone = free(v);
    const std::uint32_t to = mine(layer + 1, n, side, again(b.lane), 0) + S::kPlane;
#pragma unroll
    for (int i = 0; i < 4; ++i) leave(to, u.s, i & 1, i >> 1);
    Count::settle();
    b.count(b.done(layer) + half).add();
    return there(v + 1) & (side == 0 || Block<S>::runs(b.word(n + 1)));
  }
  __device__ __forceinline__ void run() const {
    bool ready = false;
#pragma unroll 1
    for (int n = 0;; ++n) {
      if (!ready) {
        const Stage s = b.stage(n);
        if (s.over) break;
        if (s.dry) {
          b.skip(b.come(layer) + half);
          b.skip(b.done(layer) + half);
          continue;
        }
      }
#pragma unroll(kUnits)
      for (int side = 0; side < 2; ++side) {
        while (!ready) ready = there(2 * n + side);
        ready = unit(n, side);
      }
    }
  }
};

// Two warps, each for half of the channels, make an activation from the sums that the wide layer before it
// left.
template <class S, int kLayer>
struct Follower {
  static constexpr bool kPlain = kLayer + 1 == kWide;
  const Block<S>& b;
  const int half, stages;
  Held held;
  Seam<S, kLayer + 1> seam;

  __device__ __forceinline__ Follower(const Block<S>& block, int which)
      : b(block), half(which), stages(block.stages()), seam(block, which) {}
  // The last activation, by the warps whose products read it (Shape::kFinished).
  __device__ __forceinline__ static void finish(const Block<S>& b, int half, int n, int side, bool inside) {
    b.wait(b.done(kLayer), 2 * n + side + 1);
    Row rows[kRows];
    add(b, half, rows, n, side);
    if (!inside) {
      const Stage s = b.stage(n);
#pragma unroll
      for (int r = 0; r < kRows; ++r)
        bound(rows[r], b.p, s.y + S::kReach - 1 - kLayer + r, s.x - 1 - kLayer + S::kUnit * side,
              b.lane >> 2);
    }
    const Giver<S> to(b, kLayer + 1, n, side, half);
#pragma unroll
    for (int i = 0; i < 4 * kRows; ++i) {
      if (i % 2 == 0) rectify(rows[i >> 1 & 1].e[i >> 2]);
      to.plain(i >> 1 & 1, i & 1, i >> 2, rows[i >> 1 & 1].e[i >> 2]);
    }
    Count::settle();
    b.count(b.come(kWide) + half).add();
    __syncwarp();
  }
  // Nothing before the first stage, nor after the last one. word: of the stage; after: of the next one.
  __device__ __forceinline__ void unit(int n, int side, std::uint32_t word, std::uint32_t after) {
    if (!within(n, stages)) return;
    if (side == 1) seam.ask(word, after);
    b.wait(b.done(kLayer), 2 * n + side + 1);
    const Stage s(word);
    if (s.dry) {
      held.forget();
      __syncwarp();  // as in Block::skip
    } else {
      Row rows[kRows];
      add(b, half, rows, n, side);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (!s.inside(side))
          bound(rows[r], b.p, s.y + S::kReach - 1 - kLayer + r, s.x - 1 - kLayer + S::kUnit * side,
                b.lane >> 2);
        rectify(rows[r].e[0]);
        rectify(rows[r].e[1]);
      }
      const Giver<S> to(b, kLayer + 1, n, side, half);
      if (kPlain)
#pragma unroll
        for (int i = 0; i < 4 * kRows; ++i) to.plain(i >> 1 & 1, i & 1, i >> 2, rows[i >> 1 & 1].e[i >> 2]);
      else
        to.rows(rows, held, side);
      seam.pass(word, side, rows);
    }
    Count::settle();
    b.count(b.given(kLayer + 1) + half).add();
    if (kPlain) b.count(b.come(kWide) + half).add();
  }

 private:
  // The end of the products: each warp of the layer left the sums of its first point, still by point of the
  // columns, and those that both its points add up to.
  __device__ __forceinline__ static void add(const Block<S>& b, int half, Row (&rows)[kRows], int n,
                                             int side) {
    const std::uint32_t at = b.place(kLayer + 1, n, side, b.lane & 15) +
                             static_cast<unsigned>(((b.lane >> 4) + 2 * half) * S::kRun);
    uint4 v[kPoints][2];
#pragma unroll
    for (int i = 0; i < 2 * kPoints; ++i)
      v[i >> 1][i & 1] = ptx::lds128(at + (i >> 1) * S::kPlane + (i & 1) * S::kEights * S::kRun);
    __syncwarp();  // the lanes will write where others read
    const auto word = [](const uint4& u, int i) { return i == 0 ? u.x : i == 1 ? u.y : i == 2 ? u.z : u.w; };
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      std::uint32_t to[kRows][2][2];
#pragma unroll
      for (int o = 0; o < 2; ++o) {
        const int i = 2 * o + h;
        const std::uint32_t p = word(v[2][0], i), q = word(v[2][1], i), r = word(v[0][0], i),
                            t = word(v[0][1], i);
        to[0][0][o] = minus(word(v[1][0], i), plus(p, q));
        to[0][1][o] = minus(word(v[1][1], i), minus(p, q));
        to[1][0][o] = plus(word(v[3][0], i), plus(r, t));
        to[1][1][o] = plus(word(v[3][1], i), minus(r, t));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        rows[i >> 1].e[i & 1].h[h] = {as_half2(to[i >> 1][i & 1][0]), as_half2(to[i >> 1][i & 1][1])};
    }
  }
};

}  // namespace kirari::gpu::cuda::artcnn
