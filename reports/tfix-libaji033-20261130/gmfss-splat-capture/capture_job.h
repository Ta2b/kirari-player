#pragma once

#include "gpu/cuda/backend/gmfss_kernels.h"

namespace kirari::gpu::cuda::splat_probe {

struct Roi {
  int x, y, width, height;
};

// Un travail isolé de splat indexé avec des pointeurs CUDA déjà prêts ; restitue uniquement le rectangle.
void capture_job(SoftSplatParams job, Roi roi, const char* filename);

}  // namespace kirari::gpu::cuda::splat_probe
