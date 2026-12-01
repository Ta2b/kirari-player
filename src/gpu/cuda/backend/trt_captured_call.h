// Une occurrence TensorRT captive d'un seul graphe, distincte du contexte direct et des autres
// occurrences du même moteur. Aucun nouveau contrat public du backend.
#pragma once

#include <cuda_runtime_api.h>
#include <memory>
#include <span>
#include <string>

#include "gpu/cuda/backend/trt_capture_calls.h"

namespace nvinfer1 {
class ICudaEngine;
}  // namespace nvinfer1

namespace kirari::gpu::cuda {

class SharedActivations;

class TrtCapturedCall {
 public:
  TrtCapturedCall(const TrtCapturedCall&) = delete;
  TrtCapturedCall& operator=(const TrtCapturedCall&) = delete;
  TrtCapturedCall(TrtCapturedCall&&) noexcept;
  TrtCapturedCall& operator=(TrtCapturedCall&&) = delete;
  ~TrtCapturedCall();

  // Le moteur a déjà validé le contrat E/S et amorcé le secours direct. La zone est réservée
  // et la génération prise par l'appelant hors capture. Le moteur (ICudaEngine) doit vivre plus
  // longtemps que l'appel, y compris pendant le retrait ; un jeton est acquis avant le contexte.
  static std::expected<TrtCapturedCall, CaptureDenial> prepare(
      TrtCaptureResidency& residency, nvinfer1::ICudaEngine& engine, int device, cudaStream_t stream,
      const std::shared_ptr<SharedActivations>& arena, const CaptureSignature& signature,
      std::span<const std::string> input_names, std::span<const std::string> output_names);

  // Même marge que A, avant et après préparation, après warm et instanciation du graphe.
  static std::expected<void, Refusal> headroom();

  const CaptureSignature& signature() const;
  std::expected<void, Refusal> warm();         // exécution utile, hors capture
  void prove_idle() noexcept;                  // uniquement après preuve de fin GPU par le propriétaire
  std::expected<void, Refusal> arm_capture();  // auxiliaires, hors BeginCapture
  std::expected<void, Refusal> capture();      // enqueueV3, sans aucun setter ni allocation

 private:
  struct State;
  explicit TrtCapturedCall(std::unique_ptr<State> state) noexcept;
  std::unique_ptr<State> state_;
};

}  // namespace kirari::gpu::cuda
