// GMFlow complet à la frontière du moteur « flot » de la paire native de GMFSS.
#pragma once

#include <array>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <span>

#include "core/types.h"
#include "prepare/gmfss_pair_split.h"

namespace kirari::gpu::cuda {

struct GmflowPairOutput {
  std::array<void*, 2> half;                         // deux images [3][h][w] FP16
  std::array<void*, prepare::kGmfssPairFlows> flow;  // niveau 1/2/3, puis sens inverse, deux plans FP16
  void* metric = nullptr;                            // 14 plans FP16 à la taille de la fusion
};

class GmflowPairFlowNet {
 public:
  virtual ~GmflowPairFlowNet() = default;
  // flow_height × flow_width : la taille où GMFlow estime le mouvement, multiples de 32 au plus la fusion ;
  // 0 : la fusion.
  static std::expected<std::unique_ptr<GmflowPairFlowNet>, Refusal> create(std::span<const std::byte> pair,
                                                                           int height, int width,
                                                                           bool fast = false,
                                                                           int flow_height = 0,
                                                                           int flow_width = 0);
  // L'état hôte d'un appel : les caractéristiques de A reprises de l'appel précédent, et la moitié de leur
  // tampon où elles sont. Ce que record enfile n'en dépend que par lui : un graphe capturé le met dans sa
  // clé.
  struct State {
    bool reuse_left = false;
    bool swapped = false;
  };
  // follows : A est exactement la même source que B du dernier appel.
  virtual State state(cudaStream_t stream, bool follows) const = 0;
  // Les deux images pleines [2][3][2h][2w] FP16, dans l'état s, sans toucher à l'état.
  virtual cudaError_t record(cudaStream_t stream, const void* frames, const GmflowPairOutput& out,
                             State s) const = 0;
  // L'état après un appel dans l'état s, enfilé ou rejoué par un graphe : ok, le travail a été enfilé.
  virtual void commit(cudaStream_t stream, State s, bool ok) const = 0;
  // Un appel entier. Une instance par voie.
  cudaError_t run(cudaStream_t stream, const void* frames, const GmflowPairOutput& out,
                  bool follows = false) const {
    const State s = state(stream, follows);
    const cudaError_t e = record(stream, frames, out, s);
    commit(stream, s, e == cudaSuccess);
    return e;
  }
};

}  // namespace kirari::gpu::cuda
