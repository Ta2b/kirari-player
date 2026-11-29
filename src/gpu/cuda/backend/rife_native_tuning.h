#pragma once

#include "gpu/cuda/backend/native_sums.h"

namespace kirari::gpu::cuda {

// Forme exacte retenue pour une couche : contrat commun au réseau et au verdict sur disque.
struct RifeNativeTuned {
  int piece = 0;
  int layer = 0;
  RifeNativeSums sums = RifeNativeSums::kF16;
  int kc = 16;
  int ct = 16;
  int rows = 2;
  int ksplit = 1;
  bool ahead = false;
  int bands = 0;
  bool compact_encoder = false;
  bool resident_residual = false;
};

}  // namespace kirari::gpu::cuda
