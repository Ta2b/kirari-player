// TemporalFix natif (--tfix-native, docs/temporalfix.md) : les cinq morceaux de convolutions de TemporalFix
// fusionné (onnx/tfix_split.h : l'encodeur, les blocs 0 à 2, la tête de confiance) par les noyaux de
// nets/rife/native.cuh, à la place des cinq moteurs TensorRT. La colle, les warps et le mélange restent
// ceux de tfix_fused_kernels.h, qui écrivent et lisent alors X, Y et la tête par pixel (TfixShape::native).
//
// - L'encodeur lit les trois plans d'une image du réseau, et écrit ses quatre plans de traits à la même
//   taille (sa dernière convolution, à demi-résolution, agrandie ×2 en bilinéaire demi-pixel : le Resize du
//   graphe) ;
// - un bloc ou la tête lit les six appuis en un lot (blockIdx.z), au pas kernels::tfix_in_ld, et écrit au pas
//   kernels::tfix_out_ld.
// En-tête sans std::expected : il est lu par nvcc en C++20.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

#include "gpu/nvidia/nets/rife/net.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"

namespace kirari::gpu::cuda {

// Les essais de TemporalFix natif (gpu/backend.h), éteints par défaut ; aucun ne change la sortie.
struct TfixNativeTrials {
  bool tile48 = false;      // kTrialTfixTile48 : la tuile de 48 sorties pour les couches à 48 canaux
  bool conf_fused = false;  // kTrialTfixConfFused : flot du bloc 2 à part, entrée de la tête au pas 24
};

class TfixNativeNet {
 public:
  virtual ~TfixNativeNet() = default;
  // pieces : l'encodeur, les blocs 0 à 2 et la tête (couches de onnx::rife_native_layers, sans
  // transposée) ; height × width : le réseau (pair, kernels::tfix_size_valid). sums : f16, mixtes ou f32.
  // Rien et error rempli si une couche sort de ce que les noyaux font, ou si les poids ne s'envoient pas.
  static std::unique_ptr<TfixNativeNet> create(const std::vector<RifeNativePiece>& pieces, int height,
                                               int width, ConvSums sums, std::string& error,
                                               TfixNativeTrials trials = {});
  // La zone de travail (activations entre les couches, sommes partielles) : octets, de l'encodeur seul, et de
  // tous les morceaux (le plus grand).
  virtual std::int64_t encoder_workspace_bytes() const = 0;
  virtual std::int64_t workspace_bytes() const = 0;
  // L'encodeur sur une image (3 plans height × width) vers traits (4 plans height × width).
  virtual cudaError_t encode(cudaStream_t stream, const void* image, void* traits, void* workspace) const = 0;
  // Le morceau k de la fenêtre (0 à 2 : les blocs ; 3 : la tête), sur les six appuis : x vers y.
  virtual cudaError_t window(cudaStream_t stream, int k, const void* x, void* y, void* workspace) const = 0;
  // Le bloc k (1 ou 2) colle comprise (tfix_glue_conv.h), si sa première couche en a la forme : X_k n'est
  // plus écrit par la colle, sauf son flot.
  virtual bool glues(int k) const = 0;
  virtual cudaError_t window_glued(cudaStream_t stream, int k, const TfixShape& shape, void* y,
                                   void* workspace) const = 0;
  virtual ConvSums sums() const = 0;
  // Le pas de l'entrée de la tête que la tête lit : 32 (kernels::tfix_in_ld), ou 24 sous --tfix-conf-fused
  // quand la tête est fondue (le canal du temps et les zéros refaits par elle).
  virtual int head_in_ld() const = 0;
  // Les couches à la tuile de 48 sorties (--tfix-tile48), pour le journal.
  virtual int tile48_layers() const = 0;
};

}  // namespace kirari::gpu::cuda
