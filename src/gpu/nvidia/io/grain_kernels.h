// Le noyau du grain AV1 (grain.h, grain_kernels.cu) : ses paramètres, passés par valeur au lancement (13 Ko,
// CUDA 12.1 et plus) : chaque lancement emporte ceux de son image, sans tampon partagé d'une image à l'autre.
// En-tête sans la bibliothèque standard récente : lu par nvcc (C++20).
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/io/ring_surface.h"

namespace kirari::gpu::cuda::grain {

inline constexpr int kBlock = 32;      // bloc de luminance de la source
inline constexpr int kLut = 64;        // gabarit de luminance gardé, 64 × 64
inline constexpr int kChromaLut = 32;  // gabarit de chroma 4:2:0, 32 × 32

struct Params {
  std::int16_t grain_y[kLut][kLut];
  std::int16_t grain_uv[2][kChromaLut][kChromaLut];
  std::uint8_t scaling[3][256];  // Y, Cb, Cr, à l'amplitude voulue (percent déjà appliqué)
  int scaling_shift = 8;
  int bits = 8;  // profondeur de la source, bornée à [8, 12]
  int grain_min = -128;
  int grain_max = 127;
  std::uint32_t seed = 0;
  int source_w = 0;
  int source_h = 0;
  bool has_y = false;
  bool has_cb = false;
  bool has_cr = false;
  bool chroma_from_luma = false;
  bool overlap = false;
  float uv_mult[2]{};       // uv_mult / 64
  float uv_mult_luma[2]{};  // uv_mult_luma / 64
  int uv_offset[2]{};       // à la profondeur de la source
};

// Ajoute le grain à l'emplacement (width × height, l'image écrite), sur stream.
cudaError_t launch_grain(const Params& params, RingSurface surface, int width, int height,
                         cudaStream_t stream);

}  // namespace kirari::gpu::cuda::grain
