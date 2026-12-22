#pragma once

#include "gpu/nvidia/kernels/conv/sums.h"

namespace kirari::gpu::cuda {

// Exact shape kept for a layer: a compiled preset of the measurement card (nets/rife/engine.cpp), or the
// shape the trial bench chose.
struct RifeNativeTuned {
  int piece = 0;
  int layer = 0;
  ConvSums sums = ConvSums::kF16;
  int kc = 16;
  int ct = 16;
  int rows = 2;
  int ksplit = 1;
  bool compact_encoder = false;
  bool resident_residual = false;
};

}  // namespace kirari::gpu::cuda
