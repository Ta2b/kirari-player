// SPDX-License-Identifier: MPL-2.0
// Permutations bit à bit des programmes RIFE B2 attestés, sans calcul en demi-précision.
#include <cstdint>
#include <cuda_runtime.h>

struct Tensor {
  unsigned n, c, h, w, order, padded_channels;
};

struct CopyArguments {
  Tensor source, destination;
  unsigned iteration[4], offset[4];
  int start[4], step[4];
  unsigned permutation;
};

struct DepthArguments {
  Tensor source, destination;
  unsigned block;
};

static_assert(sizeof(CopyArguments) == 29 * sizeof(unsigned));
static_assert(sizeof(DepthArguments) == 13 * sizeof(unsigned));

__device__ unsigned tensor_index(Tensor t, unsigned n, unsigned c, unsigned y, unsigned x) {
  if (t.order == 0) return ((n * t.c + c) * t.h + y) * t.w + x;
  return ((n * t.h + y) * t.w + x) * t.padded_channels + c;
}

__device__ void tensor_coords(Tensor t, unsigned i, unsigned (&o)[4]) {
  if (t.order == 0) {
    o[3] = i % t.w;
    i /= t.w;
    o[2] = i % t.h;
    i /= t.h;
    o[1] = i % t.c;
    o[0] = i / t.c;
  } else {
    o[1] = i % t.c;
    i /= t.c;
    o[3] = i % t.w;
    i /= t.w;
    o[2] = i % t.h;
    o[0] = i / t.h;
  }
}

template <typename Word>
__global__ void rife_copy(const Word* source, Word* destination, CopyArguments p) {
  const unsigned i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  const Tensor box{p.iteration[0], p.iteration[1], p.iteration[2], p.iteration[3], p.destination.order, 0};
  if (i >= box.n * box.c * box.h * box.w) return;
  unsigned to[4], from[4];
  tensor_coords(box, i, to);
  for (unsigned axis = 0; axis < 4; ++axis) {
    const unsigned source_axis = (p.permutation >> (2 * axis)) & 3;
    from[source_axis] = static_cast<unsigned>(p.start[axis] + static_cast<int>(to[axis]) * p.step[axis]);
    to[axis] += p.offset[axis];
  }
  destination[tensor_index(p.destination, to[0], to[1], to[2], to[3])] =
      source[tensor_index(p.source, from[0], from[1], from[2], from[3])];
}

template <typename Word>
__global__ void rife_depth(const Word* source, Word* destination, DepthArguments p) {
  const unsigned i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  const Tensor out = p.destination;
  if (i >= out.n * out.c * out.h * out.w) return;
  unsigned pos[4];
  tensor_coords(out, i, pos);
  const unsigned y = pos[2], x = pos[3], b = p.block;
  const unsigned channel = ((y % b) * b + x % b) * out.c + pos[1];
  destination[tensor_index(out, pos[0], pos[1], y, x)] =
      source[tensor_index(p.source, pos[0], channel, y / b, x / b)];
}

template <typename Word>
void launch_rife_copy(const Word* source, Word* destination, CopyArguments p, unsigned gx, unsigned gy,
                      cudaStream_t stream) {
  const dim3 grid(gx, gy, 1);
  rife_copy<<<grid, 256, 0, stream>>>(source, destination, p);
}

template <typename Word>
void launch_rife_depth(const Word* source, Word* destination, DepthArguments p, unsigned gx, unsigned gy,
                       cudaStream_t stream) {
  const dim3 grid(gx, gy, 1);
  rife_depth<<<grid, 256, 0, stream>>>(source, destination, p);
}

template void launch_rife_copy(const std::uint16_t*, std::uint16_t*, CopyArguments, unsigned, unsigned,
                               cudaStream_t);
template void launch_rife_copy(const std::uint32_t*, std::uint32_t*, CopyArguments, unsigned, unsigned,
                               cudaStream_t);
template void launch_rife_depth(const std::uint16_t*, std::uint16_t*, DepthArguments, unsigned, unsigned,
                                cudaStream_t);
template void launch_rife_depth(const std::uint32_t*, std::uint32_t*, DepthArguments, unsigned, unsigned,
                                cudaStream_t);
