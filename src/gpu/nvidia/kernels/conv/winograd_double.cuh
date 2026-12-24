// A transposed 4×4 of stride 2 by the resident Winograd (kernels/conv/winograd.cuh). Of its sixteen taps, an
// output only takes the four of its phase, the parity of its row and of its column: a phase is a 2×2 on the
// input, one or none down and to the right. A block does one phase, 64 of the inputs to 64 of the outputs;
// the four phases and the pieces of outputs go side by side in the same launch (blockIdx.y), the pieces of
// inputs one launch after the other, each adding to what the one before has left in the output.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/winograd_layer.cuh"

namespace kirari::gpu::cuda::winograd {

inline constexpr int kPhases = 4;
// The tap of the 4×4 that the tap (y, x) of a phase is, and the shift of its cells.
constexpr int phase_tap(int phase, int y, int x) {
  return (3 - (phase >> 1) - 2 * y) * 4 + 3 - (phase & 1) - 2 * x;
}

// More: out itself, after other inputs, the first of which bring the bias. The rows y0, y1 and top are those
// of the input, whose rows and columns each make two of the output.
template <bool In, bool More, bool Out>
struct Double : Worker<64, Double<In, More, Out>, LayerParams, 2> {
  using Base = Worker<64, Double<In, More, Out>, LayerParams, 2>;
  using S = Shape<64, 2>;
  using Base::kCellH;
  using Base::kCellW;
  using Base::p;
  using Base::raw;
  using Base::self;
  using Base::tid;
  static constexpr bool kFree = true, kCloses = false;
  static constexpr int kSums = 1;

  __device__ __forceinline__ Double(const LayerParams& params, unsigned char* shared, int thread)
      : Base(params, shared, thread) {}

  // blockIdx.y, from which the compiler may not take anything out of the loop over the tiles: the weights
  // leave no register for it.
  __device__ __forceinline__ static unsigned piece() {
    unsigned id;
    asm volatile("mov.u32 %0, %1;" : "=r"(id) : "r"(blockIdx.y));
    return id;
  }
  __device__ __forceinline__ static int2 shift() {
    const unsigned id = piece();
    return make_int2(static_cast<int>(id & 1), static_cast<int>(id >> 1 & 1));
  }
  // blockIdx.y: four phases for each piece of 64 outputs; the weights of a phase follow those of the one
  // before.
  __device__ __forceinline__ const uint4* taps() const {
    return p.w + blockIdx.y * static_cast<unsigned>(S::kTapWords / 4 * S::kOut * 32);
  }
  __device__ __forceinline__ float ask_constants() const {
    return !More && tid < 64 ? __ldg(p.bias + blockIdx.y / kPhases * 64 + tid) : 0.F;
  }
  __device__ __forceinline__ void put_constants(float read) const {
    if (!More && tid < 64) *reinterpret_cast<__half*>(raw + S::kBias + 2 * tid) = __float2half_rn(read);
  }
  __device__ __forceinline__ const char* source(int x, int y, int piece) const {
    return p.in + static_cast<unsigned long>(p.in_ring.at(y)) * static_cast<unsigned>(p.in_at.row) +
           static_cast<unsigned>(x * p.in_at.pixel + piece * p.in_at.piece);
  }
  __device__ __forceinline__ Four entered(Four v) const {
    if constexpr (In) return resident::rectified(v, p.in_slope);
    return v;
  }

  // --- Outputs: a column of pixels of the cell after the other ---
  using Column = uint2[kCellH];
  // The rows of the tile to write, a bit each.
  __device__ __forceinline__ unsigned written(int2 at) const {
    const int first = max(p.y0 - at.y, 0), last = min(p.y1 - at.y, static_cast<int>(kCellH));
    return (1U << last) - (1U << first);
  }
  // The column c, at the row 0 of the ring; ok: inside the image.
  __device__ __forceinline__ char* column(int2 at, int c, bool& ok) const {
    const Self me = self();
    const unsigned id = piece(), u = me.lane & 15;
    const int x = at.x + 2 * kCellW * me.warp + kCellW * (me.lane >> 4) + c;
    ok = x < p.fw;
    return p.out + ((2 * x + (id & 1)) * p.out_at.pixel + (id / kPhases * 8 + (u >> 1)) * p.out_at.piece +
                    (u & 1) * 8);
  }
  // Its row k; first: that of the row 0, in the ring.
  __device__ __forceinline__ char* row(char* column, unsigned first, int k) const {
    const unsigned y = first + 2 * k;
    return column + static_cast<unsigned long>(min(y, y - static_cast<unsigned>(p.out_ring.rows))) *
                        static_cast<unsigned>(p.out_at.row);
  }
  // What is there already is asked for well before it is used. From zero: a register that only a load under a
  // condition writes would be kept during the whole loop.
  __device__ __forceinline__ void ask(Column& there, int2 at, int c, unsigned first, unsigned rows) const {
    if constexpr (More) {
      bool ok;
      char* const from = column(at, c, ok);
#pragma unroll
      for (int k = 0; k < kCellH; ++k) {
        there[k] = make_uint2(0U, 0U);
        if (ok && (rows >> k & 1U))
          asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                       : "=r"(there[k].x), "=r"(there[k].y)
                       : "l"(row(from, first, k)));
      }
    }
  }
  // Its five rows from its six points.
  __device__ __forceinline__ void close(Four (&o)[kCellH], const Four (&r)[kPy]) const {
    const Four s1 = r[1] + r[2], d1 = r[1] - r[2], s2 = r[3] + r[4], d2 = r[3] - r[4];
    if constexpr (More) {
      const auto two = [](float a, Four u, float b, Four v) {
        const __half2 k = __float2half2_rn(a);
        return fma(b, v, {u.a * k, u.b * k});
      };
      o[0] = r[0] + s1 + s2;
      o[1] = two(kA, d1, kB, d2);
      o[2] = two(kA2, s1, kB2, s2);
      o[3] = two(kA * kA2, d1, kB * kB2, d2);
      o[4] = fma(kB2 * kB2, s2, fma(kA2 * kA2, s1, r[5]));
    } else {
      const Four bias = lds64(this->base + S::kBias + static_cast<std::uint32_t>((self().lane & 15) << 3));
      o[0] = r[0] + bias + s1 + s2;
      o[1] = fma(kB, d2, fma(kA, d1, bias));
      o[2] = fma(kB2, s2, fma(kA2, s1, bias));
      o[3] = fma(kB * kB2, d2, fma(kA * kA2, d1, bias));
      o[4] = fma(kB2 * kB2, s2, fma(kA2 * kA2, s1, r[5] + bias));
    }
  }
  __device__ __forceinline__ void give(const Four (&r)[kPy], const Column& there, int2 at, int c,
                                       unsigned first, unsigned rows) const {
    Four o[kCellH];
    close(o, r);
    bool ok;
    char* const to = column(at, c, ok);
#pragma unroll
    for (int k = 0; k < kCellH; ++k) {
      if constexpr (More) o[k] = o[k] + Four{as_half2(there[k].x), as_half2(there[k].y)};
      if constexpr (Out) o[k] = resident::rectified(o[k], p.out_slope);
      if (ok && (rows >> k & 1U))
        *reinterpret_cast<uint2*>(row(to, first, k)) = make_uint2(as_word(o[k].a), as_word(o[k].b));
    }
  }
  // The columns of points 1 and 2 are in all three columns of pixels, 0 and 3 in one each.
  __device__ __forceinline__ void leave(std::uint32_t m, int2 at) const {
    m = Base::sums(m, self());
    const unsigned rows = written(at), first = p.out_ring.at(2 * at.y + shift().y);
    const auto points = [&](Four(&r)[kPy], int j) {
#pragma unroll
      for (int k = 0; k < kPy; ++k) r[k] = lds64(m + static_cast<std::uint32_t>((k * kPx + j) * S::kPlane));
    };
    Column there[2];
    ask(there[1], at, 1, first, rows);
    ask(there[0], at, 0, first, rows);
    Four sum[kPy], r[kPy];
    points(sum, 1);
    points(r, 2);
#pragma unroll
    for (int k = 0; k < kPy; ++k) {
      const Four one = sum[k];
      sum[k] = one + r[k];
      r[k] = one - r[k];
    }
    give(r, there[1], at, 1, first, rows);
    ask(there[1], at, 2, first, rows);
    points(r, 0);
#pragma unroll
    for (int k = 0; k < kPy; ++k) r[k] = r[k] + sum[k];
    give(r, there[0], at, 0, first, rows);
    points(r, 3);
#pragma unroll
    for (int k = 0; k < kPy; ++k) sum[k] = sum[k] - r[k];
    give(sum, there[1], at, 2, first, rows);
  }
};

template <bool In, bool More, bool Out>
__global__ void __launch_bounds__(kThreads, 1) transposed(const LayerParams p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor the shared memory
  extern __shared__ __align__(128) unsigned char raw[];
  Double<In, More, Out> block(p, raw, static_cast<int>(threadIdx.x));
  run<1113, 3334>(block);
#endif
}

inline LayerKernel transposed_kernel(bool in, bool more, bool out) {
  static constexpr LayerKernel kernels[2][2][2]{
      {{transposed<false, false, false>, transposed<false, false, true>},
       {transposed<false, true, false>, transposed<false, true, true>}},
      {{transposed<true, false, false>, transposed<true, false, true>},
       {transposed<true, true, false>, transposed<true, true, true>}}};
  return kernels[in][more][out];
}

}  // namespace kirari::gpu::cuda::winograd
