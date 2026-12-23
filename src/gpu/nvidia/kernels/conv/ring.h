// Where the resident convolutions read and write a tensor (kernels/conv/net.h): its rows, whole or kept as a
// ring, and how it lies in memory. Read by the host and by the kernels, which find a row by Ring::at
// (kernels/conv/resident.cuh). C++20: read by nvcc too.
#pragma once

#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda::resident {

// The rows of a tensor in memory: row y at y − origin, modulo rows. origin: less than two turns above every
// row the launch reads or writes.
struct Ring {
  int rows = 0, origin = 0;
  __device__ unsigned at(int y) const;
};

// How a tensor lies in memory, in bytes: from a row to the next, from a pixel to the next, and from eight
// channels of a pixel to the next eight. By pixels (NHWC), the last is 16; by groups of eight channels
// ([group][row][column][8]), it is a whole plane and the pixels are 16 bytes apart.
struct Stride {
  int row = 0, pixel = 0, piece = 16;
};

struct Place {
  char* data = nullptr;
  Ring ring;
  Stride at;
};

}  // namespace kirari::gpu::cuda::resident
