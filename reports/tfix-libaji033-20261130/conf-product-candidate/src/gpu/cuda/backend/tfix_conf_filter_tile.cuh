// Prototype indépendant Kirari : filtre de confiance 6 x 6 séparable, sans code externe repris.
// Les six plans d'entrée contiennent exactement les FP16 déjà arrondis par le warp/Resize produit.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace kirari::tfix_research {

inline constexpr int kSize = 16;
inline constexpr int kSide = 2 * kSize + 4;
inline constexpr int kChannels = 6;
inline constexpr int kThreads = kSize * kSize;

struct FilterTile {
  // Planarité partagée : pour un tap horizontal, x_out successifs lisent deux half consécutifs.
  __half full[kChannels][kSide][kSide];
  float horizontal[kChannels][kSide][kSize];
};
static_assert(sizeof(FilterTile) == 29376);

__device__ __forceinline__ float filter_weight(int i) {
  constexpr float weights[6] = {1.0F / 32, 5.0F / 32, 10.0F / 32,
                                10.0F / 32, 5.0F / 32, 1.0F / 32};
  return weights[i];
}

// Toutes les lanes du bloc participent ; un seul écrivain par cellule intermédiaire.
// Le caller doit avoir entièrement rempli full et franchi __syncthreads() avant cet appel.
__device__ __forceinline__ void filter_horizontal(FilterTile& tile, int tid, int count) {
  for (int pos = tid; pos < kSide * kSize; pos += count) {
    const int row = pos / kSize;
    const int x = pos % kSize;
#pragma unroll
    for (int ch = 0; ch < kChannels; ++ch) {
      float sum = 0.0F;
#pragma unroll
      for (int tap = 0; tap < 6; ++tap) {
        sum = __fmaf_rn(filter_weight(tap), __half2float(tile.full[ch][row][2 * x + tap]), sum);
      }
      tile.horizontal[ch][row][x] = sum;
    }
  }
}

// Après la seconde barrière, un seul fil par point de sortie, accumulation FP32 non arrondie en FP16.
__device__ __forceinline__ void filter_vertical(const FilterTile& tile, int local_x, int local_y,
                                                float (&down)[kChannels]) {
#pragma unroll
  for (int ch = 0; ch < kChannels; ++ch) {
    float sum = 0.0F;
#pragma unroll
    for (int tap = 0; tap < 6; ++tap) {
      sum = __fmaf_rn(filter_weight(tap), tile.horizontal[ch][2 * local_y + tap][local_x], sum);
    }
    down[ch] = sum;
  }
}

}  // namespace kirari::tfix_research
