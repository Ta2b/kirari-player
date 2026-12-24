// The operand A of the tensor cores read from the memory as it is, for the kernels that go down strips of
// sixteen points: sixteen points of a row by sixteen channels, halves by pixel. A lane of the mma has two of
// the points, eight columns apart, and four of the channels, two in each of two words: here four that follow
// each other, so that each load brings eight bytes. The weights are packed in the same order. C++20.
#pragma once

#include <cstdint>
#include <vector>
#include <vector_types.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"

namespace kirari::gpu::cuda::operand {

inline constexpr int kAcross = 16;  // points: the rows of an mma

// from: the first point of the lane, lane / 4, at its channels, 4 · (lane % 4). Point: bytes.
template <int Point>
__device__ __forceinline__ void load(const char* from, std::uint32_t (&a)[4]) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(from + 8 * h * Point));
    a[h] = v.x;
    a[2 + h] = v.y;
  }
}

// For the two points of a lane, x and x + 8, what to keep of the point before it, then of the one after: all
// of it, or nothing outside the image.
struct Sides {
  std::uint32_t before[2], after[2];
};
__device__ __forceinline__ Sides sides(int x, int width) {
  Sides s;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    s.before[h] = resident::within(x + 8 * h - 1, width) ? ~0U : 0U;
    s.after[h] = resident::within(x + 8 * h + 1, width) ? ~0U : 0U;
  }
  return s;
}

// The four channels of a lane from `first` on, two to a word. of(channel): the bits of a half.
template <class Of>
void put_four(std::vector<uint2>& to, int first, const Of& of) {
  to.push_back({of(first) | of(first + 1) << 16U, of(first + 2) | of(first + 3) << 16U});
}

}  // namespace kirari::gpu::cuda::operand
