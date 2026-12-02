// L'écart du Winograd des convolutions natives (kernels/conv/wino.cuh) à la convolution exacte, sur des
// données tirées au hasard : pour son test (tests/unit/backend_tensorrt/wino_test.cpp). En-tête sans CUDA.
#pragma once

#include <optional>
#include <string>

namespace kirari::gpu::cuda::rife_native {

// L'erreur quadratique normalisée de chaque chemin face à la référence en double (Σ écart² / Σ réf²), et
// l'écart absolu le plus grand du Winograd ; pic : la plus grande sortie de la référence.
struct WinoGap {
  double direct_nmse = 0.0;  // conv_kernel, sommes f16
  double wino_nmse = 0.0;
  double wino_worst = 0.0;
  double peak = 0.0;
};

// Une 3 × 3 de 64 canaux sur h × w pixels, Rows lignes par warp (1 ou 2), PReLU de l'entrée in_slope (1 :
// aucun), activation LeakyRelu à la sortie. Rien et error rempli sur une erreur CUDA.
std::optional<WinoGap> wino_gap(int h, int w, int rows, float in_slope, unsigned seed, std::string& error);

}  // namespace kirari::gpu::cuda::rife_native
