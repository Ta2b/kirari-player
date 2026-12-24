// Sections: Parameters; Between the warps; Eight channels.
//
// What the two kernels of the residual layers share (docs/engines.md, "Residual layers"): Winograd
// (kernels/conv/residual.cuh), and the products as they are (kernels/conv/residual_direct.cuh). Both keep the
// weights of a slice of the outputs in the registers of a block, and split its warps between multipliers,
// which only feed the tensor cores, and movers, which bring the image in and take the sums away.
//
// The tensors have a frame of zeros one pixel wide around their cells: nothing has to be tested when they are
// read. No layer writes there: the frame is made once.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/discard.cuh"

namespace kirari::gpu::cuda::residual {

using resident::as_half2;
using resident::as_word;
using resident::fma;
using resident::Four;
using resident::sts64;

// --- Parameters ---

// What a launch throws away is a parameter of the kernels beside these: in here, it would take registers that
// an RTX 20 does not have.
struct Params {
  const char* in = nullptr;  // the pixel (0, 0): NHWC halves
  char* out = nullptr;
  // residual_direct.cuh: what the pixels of in and out lost when they were rounded. Null: in lost nothing.
  const char* in_lost = nullptr;
  char* out_lost = nullptr;
  int row = 0;                  // bytes from a row to the next, of all of them
  const uint4* w = nullptr;     // pack
  const float* bias = nullptr;  // one per channel; residual_direct.cuh: then the scales of the residual
  int height = 0, width = 0;    // pixels
  // The units of an image, in strips from the left, each from top to bottom; units: those of the launch.
  int rows = 0, strips = 0, units = 0;
  int each = 0, more = 0;  // units of a block; the first `more` have another one
  // inverse() of rows and of what else a kernel divides by.
  unsigned by_rows = 0, by_other = 0;
  int rest = 0, stack = 1;  // residual.cuh: the last strip
  // residual.cuh: the units of an image, the rows from an image to the next, inverse() of the first.
  int of_image = 0, image_rows = 0;
  unsigned by_image = 0;
  float slope = 1.F;  // at most 1
  unsigned zero = 0;  // always: the compiler does not know it, which keeps two instructions in order
};

// n / d = (2 · n · inverse) >> 32 for the numbers of units and of rows of an image: a division would take
// hundreds of cycles at each launch.
constexpr unsigned inverse(int d) {
  return static_cast<unsigned>(((1ULL << 31U) + static_cast<unsigned>(d) - 1) / static_cast<unsigned>(d));
}
__device__ __forceinline__ int over(int n, unsigned by) {
  return static_cast<int>(__umulhi(2U * static_cast<unsigned>(n), by));
}

// --- Between the warps ---

// How many threads are done with a buffer, all its uses together. Nobody comes to a use before everybody is
// done with the one before it: a count cannot reach the next use's without the late ones.
//
// The warps wait for each other through these counts only, one of each kind per buffer: a bar.sync would hold
// the tensor cores until the last warp comes.
class Count {
 public:
  __device__ __forceinline__ explicit Count(std::uint32_t at) : at_(at) {}
  __device__ __forceinline__ void done() const {
    asm volatile("{ .reg .u32 r; atom.release.cta.shared.add.u32 r, [%0], 1; }" ::"r"(at_) : "memory");
  }
  // The same after a fence.acq_rel.cta of the caller's, which then serves several counts.
  __device__ __forceinline__ void add() const {
    asm volatile("{ .reg .u32 r; atom.relaxed.cta.shared.add.u32 r, [%0], 1; }" ::"r"(at_) : "memory");
  }
  __device__ __forceinline__ int look() const {
    int seen;
    asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(seen) : "r"(at_) : "memory");
    return seen;
  }
  // seen: what an earlier look() saw.
  __device__ __forceinline__ void wait(int all, int seen) const {
    while (seen < all) seen = look();
  }
  __device__ __forceinline__ void wait(int all) const { wait(all, look()); }
  // The same with a pause between two looks, which leaves the scheduler and the shared memory to the warps
  // that have something to do. It helps some kernels and slows others: to be measured.
  __device__ __forceinline__ void doze(int all, int seen) const {
    while (seen < all) {
      __nanosleep(20);
      seen = look();
    }
  }
  __device__ __forceinline__ void doze(int all) const { doze(all, look()); }

 private:
  std::uint32_t at_;
};

// --- Eight channels ---

struct Eight {
  Four a, b;
};
__device__ __forceinline__ Eight operator+(const Eight& x, const Eight& y) {
  return {x.a + y.a, x.b + y.b};
}
__device__ __forceinline__ Eight operator-(const Eight& x, const Eight& y) {
  return {x.a - y.a, x.b - y.b};
}
__device__ __forceinline__ Eight fma(float k, const Eight& x, const Eight& y) {
  return {fma(k, x.a, y.a), fma(k, x.b, y.b)};
}
// A PReLU whose slope is at most 1.
__device__ __forceinline__ Eight rectified(const Eight& v, float slope) {
  const __half2 k = __float2half2_rn(slope);
  return {rectified(v.a, k), rectified(v.b, k)};
}
__device__ __forceinline__ Eight eight(uint4 v) {
  return {{as_half2(v.x), as_half2(v.y)}, {as_half2(v.z), as_half2(v.w)}};
}
__device__ __forceinline__ uint4 words(const Eight& v) {
  return make_uint4(as_word(v.a.a), as_word(v.a.b), as_word(v.b.a), as_word(v.b.b));
}
__device__ __forceinline__ Eight load(const char* from) {
  return eight(__ldg(reinterpret_cast<const uint4*>(from)));
}

// The same in f32: the sums that make a pixel are rounded once. These instructions share the issue of the
// tensor cores, unlike those on pairs of halves: each takes half a cycle from them.
struct Wide {
  float of[8];
};
__device__ __forceinline__ Wide operator+(const Wide& x, const Wide& y) {
  Wide to;
#pragma unroll
  for (int i = 0; i < 8; ++i) to.of[i] = x.of[i] + y.of[i];
  return to;
}
__device__ __forceinline__ Wide operator-(const Wide& x, const Wide& y) {
  Wide to;
#pragma unroll
  for (int i = 0; i < 8; ++i) to.of[i] = x.of[i] - y.of[i];
  return to;
}
__device__ __forceinline__ Wide fma(float k, const Wide& x, const Wide& y) {
  Wide to;
#pragma unroll
  for (int i = 0; i < 8; ++i) to.of[i] = fmaf(k, x.of[i], y.of[i]);
  return to;
}
__device__ __forceinline__ Wide fma(const Wide& k, const Wide& x, const Wide& y) {
  Wide to;
#pragma unroll
  for (int i = 0; i < 8; ++i) to.of[i] = fmaf(k.of[i], x.of[i], y.of[i]);
  return to;
}
__device__ __forceinline__ Wide rectified(const Wide& v, float slope) {
  Wide to;
#pragma unroll
  for (int i = 0; i < 8; ++i) to.of[i] = fmaxf(v.of[i], slope * v.of[i]);
  return to;
}

// From one to the other.
template <class V>
__device__ __forceinline__ V as(const Eight& v);
template <class V>
__device__ __forceinline__ V as(const Wide& v);
template <>
__device__ __forceinline__ Eight as<Eight>(const Eight& v) {
  return v;
}
template <>
__device__ __forceinline__ Wide as<Wide>(const Eight& v) {
  return {{__low2float(v.a.a), __high2float(v.a.a), __low2float(v.a.b), __high2float(v.a.b),
           __low2float(v.b.a), __high2float(v.b.a), __low2float(v.b.b), __high2float(v.b.b)}};
}
template <>
__device__ __forceinline__ Eight as<Eight>(const Wide& v) {
  const auto two = [&](int i) { return __floats2half2_rn(v.of[i], v.of[i + 1]); };
  return {{two(0), two(2)}, {two(4), two(6)}};
}
template <>
__device__ __forceinline__ Wide as<Wide>(const Wide& v) {
  return v;
}

// The biases of eight outputs in a row.
__device__ __forceinline__ Wide biases(const float* from) {
  const auto* const at = reinterpret_cast<const float4*>(from);
  const float4 a = __ldg(at), b = __ldg(at + 1);
  return {{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}};
}

}  // namespace kirari::gpu::cuda::residual
