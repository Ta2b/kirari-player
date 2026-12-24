// The two ends of GMFSS's IFNet (nets/gmfss/net.h): the pair as the assembly of its blocks reads it
// (nets/rife/frames.h), and the image of its motion. C++20: read by nvcc too.
#pragma once

#include <cuda_runtime_api.h>

#include "gpu/nvidia/nets/rife/frames.h"
#include "gpu/nvidia/nets/rife/tables.h"

namespace kirari::gpu::cuda {

inline constexpr int kIfnetBlocks = 4;  // the block k works at 1 / (8 >> k) of the images

struct IfnetPair {
  // NOLINTBEGIN(modernize-avoid-c-arrays): read in a kernel
  const void* images[2] = {};  // three planes of halves each
  // NOLINTEND(modernize-avoid-c-arrays)
  int height = 0, width = 0;  // multiples of 8
};

// The colours of the texels of both images, in halves: ten bits lose 1 dB where the motion is ambiguous.
cudaError_t keep_pair(const IfnetPair& pair, const rife::Encoded& a, const rife::Encoded& b,
                      cudaStream_t stream);

// What the blocks have given: the flow of each and its mask, which add up.
struct IfnetMotion {
  // NOLINTBEGIN(modernize-avoid-c-arrays): read in a kernel
  rife::FlowTable flow[kIfnetBlocks];
  const void* mask[kIfnetBlocks] = {};
  // NOLINTEND(modernize-avoid-c-arrays)
};
// out: three planes of halves.
cudaError_t warp_pair(const IfnetPair& pair, const IfnetMotion& motion, void* out, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
