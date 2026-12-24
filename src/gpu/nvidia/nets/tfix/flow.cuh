// The flow of the last block at a point (nets/tfix/window.h, BlockFlow), for the two kernels of the end of a
// window, each going down a strip of the image: nets/tfix/confidence_input.cuh and nets/tfix/blend.cu.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/tfix/window.h"

namespace kirari::gpu::cuda::tfix {

// A flow and its mask.
struct Three {
  float x, y, z;
};
__device__ __forceinline__ Three operator*(float k, const Three& a) {
  return {k * a.x, k * a.y, k * a.z};
}
__device__ __forceinline__ Three fma(float k, const Three& a, const Three& b) {
  return {fmaf(k, a.x, b.x), fmaf(k, a.y, b.y), fmaf(k, a.z, b.z)};
}
__device__ __forceinline__ Three mix(float t, const Three& a, const Three& b) {
  return {fmaf(t, b.x - a.x, a.x), fmaf(t, b.y - a.y, a.y), fmaf(t, b.z - a.z, a.z)};
}

// Where a point stands in the table along an axis: the linear Resize of the graph, half-pixel, its borders
// repeated.
struct Between {
  int before;
  float t;
};
__device__ __forceinline__ Between between(int point, int points, float scale, int in_table) {
  const float s = min(max(fmaf(min(max(point, 0), points - 1) + .5F, scale, -.5F), 0.F),
                      static_cast<float>(in_table - 1)),
              before = floorf(s);
  return {static_cast<int>(before), s - before};
}

// A column of a support: where its points begin in the buffers of the flow, in bytes. 32 bits hold all of a
// window, and leave registers to the kernels.
class Column {
 public:
  Column() = default;
  __device__ __forceinline__ Column(const BlockFlow& f, int support, int x)
      : given_(static_cast<unsigned>(support * f.next_given()) +
               static_cast<unsigned>(min(max(x, 0), f.width - 1) * BlockFlow::kGiven)) {
    const Between at = between(x, f.width, f.across, f.table_width);
    const auto before = static_cast<unsigned>(support * f.next_table());
    left_ = before + static_cast<unsigned>(at.before * f.point);
    right_ = before + static_cast<unsigned>(min(at.before + 1, f.table_width - 1) * f.point);
    t_ = at.t;
  }

  // The same column of the support `by` further on.
  __device__ __forceinline__ Column beside(const BlockFlow& f, int by) const {
    Column c = *this;
    c.given_ += static_cast<unsigned>(by * f.next_given());
    c.left_ += static_cast<unsigned>(by * f.next_table());
    c.right_ += static_cast<unsigned>(by * f.next_table());
    return c;
  }

  // What the two points of the table around it on a row hold, on their way: the flow, and the mask if Word is
  // a pair of words.
  template <class Word>
  struct Asked {
    Word left, right;
  };
  template <class Word>
  __device__ __forceinline__ Asked<Word> ask(const BlockFlow& f, int row) const {
    const char* const from = f.table + down(f, row);
    return {__ldg(reinterpret_cast<const Word*>(from + left_)),
            __ldg(reinterpret_cast<const Word*>(from + right_))};
  }
  __device__ __forceinline__ float2 value(const Asked<std::uint32_t>& of) const {
    const float2 a = ptx::unpack_half2(of.left), b = ptx::unpack_half2(of.right);
    return {fmaf(t_, b.x - a.x, a.x), fmaf(t_, b.y - a.y, a.y)};
  }
  __device__ __forceinline__ Three value(const Asked<uint2>& of) const {
    const float2 flow = value(Asked<std::uint32_t>{of.left.x, of.right.x});
    const float a = __low2float(resident::as_half2(of.left.y)),
                b = __low2float(resident::as_half2(of.right.y));
    return {flow.x, flow.y, fmaf(t_, b - a, a)};
  }
  __device__ __forceinline__ std::uint32_t ask_given(const BlockFlow& f, int y) const {
    const auto rows = static_cast<unsigned>(min(max(y, 0), f.height - 1) * f.width * BlockFlow::kGiven);
    return __ldg(reinterpret_cast<const std::uint32_t*>(f.given + (given_ + rows)));
  }

 private:
  __device__ __forceinline__ static unsigned down(const BlockFlow& f, int row) {
    return static_cast<unsigned>(min(row, f.table_height - 1) * f.table_width * f.point);
  }

  unsigned given_, left_, right_;
  float t_;
};

}  // namespace kirari::gpu::cuda::tfix
