// L'encodeur hybride de RIFE Lite au chargement (RifeFusedEngine::try_hybrid_encoder, docs/moteurs.md) : sur
// l'image A et l'image B de la paire de test, ses codes contre ceux de TensorRT, au bit ; puis la capture de
// son graphe. Sans chrono (ADR 0017 §10.4).
#pragma once

#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "gpu/nvidia/nets/rife/engine.h"

namespace kirari::gpu::cuda {

class RifeNativeTrial {
 public:
  // engine : la chaîne passée une fois par TensorRT sur input (la paire de test), dans la zone shared.
  RifeNativeTrial(RifeFusedEngine& engine, cudaStream_t stream, std::shared_ptr<SharedActivations> shared,
                  const Tensor& input);

  // Deux images comparées au bit, puis un graphe capturé, sans chrono.
  std::expected<std::string, Refusal> hybrid_encoder();

  int pieces() const { return engine_.plan_.blocks + 1; }
  static std::string piece_name(int piece);

 private:
  struct ExecDelete {
    void operator()(cudaGraphExec_t exec) const { static_cast<void>(cudaGraphExecDestroy(exec)); }
  };
  using Exec = std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, ExecDelete>;
  struct Io {
    const void* in = nullptr;
    void* out = nullptr;
  };

  Io io(int piece) const;
  // La sortie du morceau par net (nul : TensorRT), ses canaux utiles copiés vers l'hôte.
  std::expected<std::vector<float>, Refusal> output(int piece, const RifeNativeNet* net);
  // Un graphe de kReps passes du morceau par net ; nul si la capture est refusée sans perte du contexte (une
  // note de journal nomme alors who, le réseau et sa variante).
  std::expected<Exec, Refusal> capture(int piece, const RifeNativeNet* net, std::string_view who);

  RifeFusedEngine& engine_;
  cudaStream_t stream_;
  std::shared_ptr<SharedActivations> shared_;
  Tensor input_;
  std::vector<std::string> notes_;
};

}  // namespace kirari::gpu::cuda
