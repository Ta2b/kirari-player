// Le SPAN entier en FP16, par des convolutions directes écrites à part des noyaux du réseau
// (nets/span/net.h) : une sortie par fil, sommes en f32 dans l'ordre du filtre, chaque tenseur arrondi en
// FP16 comme le réseau le range. La référence de la parité du SPAN FP16 natif (node_parity.h) et du mode
// --reference de kirari_span_fp8_run. Lente : un outil de contrôle, pas un chemin du lecteur. Sans
// std::expected ni <format> : nvcc ne les lit pas.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/nets/span/net.h"

namespace kirari::gpu::cuda {

class SpanFp8Reference {
 public:
  // Envoie les poids (FP16) et réserve la zone de travail pour des images height × width, déjà jugées par
  // span_fp8::size_refusal. Nul si l'envoi échoue.
  static std::unique_ptr<SpanFp8Reference> create(const SpanFp8Weights& weights, int height, int width,
                                                  SpanFp8Status& status, std::string& error);
  ~SpanFp8Reference();
  SpanFp8Reference(const SpanFp8Reference&) = delete;
  SpanFp8Reference& operator=(const SpanFp8Reference&) = delete;

  // Passe une image : input 3×H×W FP16 NCHW, output 3×2H×2W FP16 (adresses d'appareil). Synchrone sur
  // stream. Faux si un lancement échoue, avec le motif dans error.
  bool run(cudaStream_t stream, const void* input, void* output, std::string& error);

 private:
  struct Impl;
  explicit SpanFp8Reference(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace kirari::gpu::cuda
