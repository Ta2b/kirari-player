// La première convolution d'un bloc de TemporalFix natif (niveaux 1 et 2), colle comprise
// (tfix_glue_conv.cu). Lu par nvcc seulement (C++20).
#pragma once

#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/sums.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"

namespace kirari::gpu::cuda {

// Une convolution 3 × 3 de pas 2, 32 canaux d'entrée en une tranche, sans K découpé ni résiduel : celle
// de conv_native::conv_kernel (lot, sortie NHWC), mais sa tuile d'entrée est X_level calculé par
// tfix::glue_point au lieu d'être lu ; p.in n'est pas lu. Le flot (canaux 24 et 25 de X_level), que lisent
// la colle du niveau suivant et la tête, est écrit dans X_level, ou à part au niveau 2 (tfix::level2_flow).
using TfixGlueConvLaunch = void (*)(dim3 grid, int smem, cudaStream_t stream,
                                    const conv_native::BatchParams& p, const TfixShape& shape, int level);
// Le noyau de ces sommes et de cette tuile de sorties (16, 32, ou 64 en f16) ; nul sinon.
TfixGlueConvLaunch pick_tfix_glue_conv(ConvSums sums, int ct);

}  // namespace kirari::gpu::cuda
