// Sections : Réseau grossier ; Encodeur par lot ; Queue.
//
#pragma once

#include <memory>
#include <span>

#include "gpu/nvidia/nets/rife/net.h"

// --- Réseau grossier ---

namespace kirari::gpu::cuda {

// Les blocs B0 et B1 de DistilDRBA à 1920 × 1088 / 4. Les ports X/Y
// restent planaires comme la colle qui précède et suit les blocs.
class DrbaCoarseNative {
 public:
  virtual ~DrbaCoarseNative() = default;

  static std::unique_ptr<DrbaCoarseNative> create(int block, std::span<const RifeNativeConv> recipe,
                                                  cudaStream_t stream, cudaError_t& error);
  virtual cudaError_t enqueue(cudaStream_t stream, const void* input, void* output,
                              bool same_images) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Encodeur par lot ---

// Encodeur DistilDRBA en lots de trois, pour le plan 1920×1088 à réduction 4.

namespace kirari::gpu::cuda {

class DrbaBatchEncoder {
 public:
  virtual ~DrbaBatchEncoder() = default;

  // Construit le plan fixe et importe les poids ONNX. Aucun moteur de référence.
  static std::unique_ptr<DrbaBatchEncoder> create(std::span<const RifeNativeConv> model, cudaError_t& error);
  static std::size_t scratch_bytes();

  // Entrées RGB planaires 480×272. Sorties encodées planaires aux échelles 1, 1/2 et 1/4,
  // trois images de 16 canaux chacune. Les pointeurs désignent le premier plan encodé,
  // après les neuf plans RGB des trois images.
  virtual cudaError_t enqueue(cudaStream_t stream, const void* input, void* full, void* half, void* quarter,
                              void* scratch) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Queue ---

// Dernier bloc du DistilDRBA v2 lite, du X2 HWC8 au flot et au masque HWC8.

namespace kirari::gpu::cuda {

struct DrbaGlueParams;

class DrbaTailNative {
 public:
  virtual ~DrbaTailNative() = default;

  static std::unique_ptr<DrbaTailNative> create(std::span<const RifeNativeConv> layers, cudaStream_t stream,
                                                cudaError_t& error);

  static constexpr int kOutputPitch = 24;

  // reuse désigne les mêmes images, comme D6. La colle fusionnée à froid emploie la tuile compacte.
  // Si planar est fourni, les 56 premiers canaux de X2 sont lus dans ces plans.
  virtual cudaError_t enqueue(cudaStream_t stream, const void* input, void* output, bool reuse,
                              const DrbaGlueParams* glue = nullptr, bool compact_tile = false,
                              const void* planar = nullptr) const = 0;
};

}  // namespace kirari::gpu::cuda
