// ArtCNN natif (docs/moteurs.md) : les sept convolutions d'ArtCNN par le moteur commun des convolutions
// natives (kernels/conv), puis la fin de son enveloppe RGB (DepthToSpace, couleur agrandie, bornes) en un
// noyau. Activations en FP16 par pixel, sommes en f32. Entrée 1×3×H×W et sortie 1×3×2H×2W en FP16 NCHW, comme
// l'ONNX. En-tête sans std::expected : il est lu par nvcc en C++20 ; nets/artcnn/engine.cpp convertit.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda {

// Les couches telles que les noyaux les prennent (nets/artcnn/engine.cpp les tire de prepare::ArtcnnNative) :
// la première lit les trois plans R'G'B', la luma repliée dans ses poids (3 → C) ; les quatre suivantes ont
// leur Relu (slope) ; la sixième reçoit la sortie de la première ; la dernière rend les quatre phases.
struct ArtcnnLayers {
  static constexpr int kCount = 7;
  std::array<RifeNativeConv, kCount> conv;
  std::array<float, 3> luma{};
  float low = 0.F, high = 1.F;
};

class ArtcnnNet {
 public:
  virtual ~ArtcnnNet() = default;
  // Envoie les poids pour une image height × width. Rien et error rempli si une couche sort de ce que les
  // noyaux font (canaux non multiples de 16) ou si un envoi échoue.
  static std::unique_ptr<ArtcnnNet> create(const ArtcnnLayers& layers, int height, int width,
                                           std::string& error);
  // Octets de la zone de travail (activations entre les couches), à fournir alignés sur 256 octets.
  virtual std::int64_t workspace_bytes() const = 0;
  // input : 3 × H × W FP16 ; output : 3 × 2H × 2W FP16 (adresses d'appareil), sur stream.
  virtual cudaError_t launch(cudaStream_t stream, const void* input, void* output, void* workspace) const = 0;
};

}  // namespace kirari::gpu::cuda
