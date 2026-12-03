// Sections : Attention ; Backbone ; Agrandissement convexe ; MLP ; Propagation ; Transformer.
//
// Les couches d'attention du transformeur de GMFlow natif (docs/moteurs.md, PR 2) : une couche du plan
// de prepare/gmflow_attention.h exécutée par les noyaux de nets/gmflow/attention.cuh (la GEMM QKV, puis
// l'attention fondue avec la fusion, la LayerNorm et le résiduel). Pas encore branché : le MLP (PR 3) et le
// reste de GMFlow restent dans la paire TensorRT. Sans std::expected, car nvcc lit cet en-tête en C++20.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "prepare/gmflow_attention.h"
#include "prepare/gmflow_backbone.h"
#include "prepare/gmflow_mlp_plan.h"
#include "prepare/gmflow_propagation_plan.h"
#include "prepare/gmflow_upsampler.h"

// --- Attention ---

namespace kirari::gpu::cuda {

class GmflowAttentionNet {
 public:
  virtual ~GmflowAttentionNet() = default;
  // Une échelle du transformeur : scale 0 (le huitième) ou 1 (le quart), batch images de height × width
  // jetons (le lot de GMFlow : 2 au huitième, 4 au quart), coupées en fenêtres de splits[scale] par côté.
  // Sommes des GEMM (QKV, fusion) et de l'attention en f32. Rien et error rempli si la grille ne se coupe pas
  // en fenêtres égales, si le lot est impair ou si la mémoire manque.
  static std::unique_ptr<GmflowAttentionNet> create(const prepare::GmflowAttention& attention, int scale,
                                                    int batch, int height, int width, std::string& error,
                                                    bool fast = false);
  // Le tampon de q, k, v : [batch][height · width][384] FP16.
  virtual std::int64_t workspace_bytes() const = 0;
  // La couche layer (0 à 11) : query et keys [batch][height · width][128] FP16, out de même (distinct des
  // deux), alignés sur 16 octets (sinon cudaErrorInvalidValue). Self : keys = query, out = query + LN. Cross
  // : keys est l'entrée du bloc (k et v lus dans l'autre moitié du lot), out = LN, le message du MLP.
  // Capturable dans un graphe CUDA.
  virtual cudaError_t run_layer(cudaStream_t stream, int layer, const void* query, const void* keys,
                                void* out) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Backbone ---

// Le squelette CNN de GMFlow natif (docs/moteurs.md) : le plan de prepare/gmflow_backbone.h exécuté à la
// lettre par les noyaux de nets/gmflow/backbone.cuh, sur les deux images de GMFlow en lot. Le trident
// réutilise la convolution au quart lorsque les deux branches partagent exactement les mêmes poids.
// Sans std::expected, car nvcc lit cet en-tête en C++20.

namespace kirari::gpu::cuda {

// Les deux sorties, 128 caractéristiques NHWC FP16 par pixel : le trident de pas 1 au quart
// (2 × height/4 × width/4 × 128) et de pas 2 au huitième (2 × height/8 × width/8 × 128), sans la position.
struct GmflowFeatures {
  void* quarter = nullptr;
  void* eighth = nullptr;
  bool quarter_swapped = false;      // au quart seulement, ordre physique B, A si vrai
  bool eighth_from_quarter = false;  // le consommateur lira directement les centres pairs du quart
};

class GmflowBackboneNet {
 public:
  virtual ~GmflowBackboneNet() = default;
  // height × width : la taille des images de GMFlow (la moitié de la paire au flot entier, son quart au
  // demi-flot), multiples de 32. Sommes des convolutions et des statistiques en f32. Les tenseurs sont placés
  // une fois dans une zone allouée ici (deux qui vivent ensemble ne se recouvrent pas). Rien et error rempli
  // si le plan sort de ce que les noyaux font, ou si la mémoire manque.
  static std::unique_ptr<GmflowBackboneNet> create(const prepare::GmflowBackbone& backbone, int height,
                                                   int width, std::string& error);
  virtual std::int64_t workspace_bytes() const = 0;
  // images : les deux images, trois plans FP16 de height × width chacune dans [0, 1], l'image 0 puis l'image
  // 1 (la normalisation se fait à la lecture). Les statistiques sont reconstruites dans un ordre fixe à
  // chaque convolution normalisée. Les opérations sont capturables dans un graphe CUDA.
  // Avec reuse_left, l'ancien côté droit doit être intact dans out.quarter, à l'adresse indiquée
  // par quarter_swapped. Le noyau échange alors les rôles des deux emplacements sans copier.
  // La sortie indique dans eighth_from_quarter si le trident au huitième se lit depuis quarter.
  // Sinon le huitième est calculé en ordre logique A, B dans sa propre zone.
  virtual cudaError_t run(cudaStream_t stream, const void* images, GmflowFeatures& out,
                          bool reuse_left = false) const = 0;
  // Vrai si le huitième se tire du quart : seul ce cas reprend le côté gauche (reuse_left).
  virtual bool decimates() const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Agrandissement convexe ---

// Masque appris (3 × 3, Relu, 1 × 1) et agrandissement convexe ×4 de GMFlow natif.

namespace kirari::gpu::cuda {

class GmflowConvexNet {
 public:
  virtual ~GmflowConvexNet() = default;
  static std::unique_ptr<GmflowConvexNet> create(const prepare::GmflowUpsampler& weights, int height,
                                                 int width, std::string& error);
  virtual std::int64_t workspace_bytes() const = 0;
  // Au quart : features [2][H*W][128] FP16, flow [2][H*W][2] FP32 (xy). Résultat [2][2][4H][4W] FP32
  // planaire. Les quatre tampons sont distincts, workspace et features alignés à 16 octets.
  // Capture de graphe CUDA possible.
  virtual cudaError_t run(cudaStream_t stream, const void* features, const float* flow, void* workspace,
                          float* output) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- MLP ---

// Le MLP fondu des couches de cross-attention du transformeur de GMFlow natif (docs/moteurs.md, « MLP
// natif (PR 3) ») : les couches de prepare/gmflow_mlp_plan.h exécutées par le noyau de
// nets/gmflow/mlp.cuh. Pas encore branché : le transformeur reste dans la paire TensorRT ;
// tools/gmfss/gmflow_mlp/gmflow_mlp_banc.cpp le chronomètre. Sans std::expected, car nvcc lit cet en-tête en
// C++20.

namespace kirari::gpu::cuda {

// Le bloc du noyau : 64 jetons (4 warps, deux blocs par SM, 45 Ko de mémoire partagée, toute carte) ou 128 (8
// warps, un bloc par SM, 78 Ko : pas sur Turing). Le quart rapide du demi-flot sur Ada peut utiliser
// 96 jetons. Ses dernières sommes FP32 et ses tailles partielles utilisent le bloc de 64 jetons.
enum class GmflowMlpBlock : int { k64 = 4, k96Fast = 6, k128 = 8 };

class GmflowMlpNet {
 public:
  virtual ~GmflowMlpNet() = default;
  // max_tokens : le plus de jetons d'un lancement (lot × hauteur × largeur de l'échelle). Sommes en f32. Rien
  // et error rempli si le MLP sort de ce que le noyau fait, si la carte n'a pas la mémoire partagée du bloc,
  // ou si la mémoire manque.
  static std::unique_ptr<GmflowMlpNet> create(const prepare::GmflowMlp& mlp, long max_tokens,
                                              GmflowMlpBlock block, std::string& error, bool fast = false);
  virtual std::int64_t workspace_bytes() const = 0;
  // La couche layer sur tokens jetons, x, message et out en [tokens][128] FP16 alignés sur 16 octets (sinon
  // cudaErrorInvalidValue) :
  // out = x + LayerNorm(W2 · GELU(W1 · [x, message])). out peut être x. Capturable dans un graphe CUDA.
  virtual cudaError_t run(cudaStream_t stream, int layer, const void* x, const void* message, void* out,
                          long tokens) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Propagation ---

// Les projections de la propagation de GMFlow, exécutées par la GEMM du transformeur.

namespace kirari::gpu::cuda {

class GmflowPropagationNet {
 public:
  virtual ~GmflowPropagationNet() = default;
  static std::unique_ptr<GmflowPropagationNet> create(const prepare::GmflowPropagation& weights,
                                                      std::string& error);

  // [2][pixels][128] FP16, régions distinctes et alignées sur 16 octets. Sommes et biais en FP32.
  // En global les clés lisent les requêtes projetées. En local elles lisent les mêmes caractéristiques.
  virtual cudaError_t project(cudaStream_t stream, const void* features, long pixels, bool global,
                              void* query, void* keys) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Transformer ---

// Les six blocs du transformeur de GMFlow à une échelle (docs/moteurs.md).

namespace kirari::gpu::cuda {

class GmflowTransformerNet {
 public:
  // 0 : huitième (lot 2), 1 : quart (lot 4). Les deux plans proviennent de la
  // même paire ONNX.
  static std::unique_ptr<GmflowTransformerNet> create(const prepare::GmflowAttention& attention,
                                                      const prepare::GmflowMlp& mlp, int scale, int height,
                                                      int width, GmflowMlpBlock block, std::string& error,
                                                      bool fast = false);

  // Deux tenseurs de jetons FP16, en plus des allocations propres à l'attention
  // et au MLP.
  std::size_t scratch_bytes() const { return 2 * token_bytes_; }

  // in et out : [lot][hauteur][largeur][128] FP16. L'entrée contient déjà les
  // positions et, au quart, les caractéristiques déformées. in, out et scratch
  // sont distincts, alignés sur 16 octets. Une instance par voie. Les
  // lancements sont capturables dans un graphe CUDA.
  cudaError_t run(cudaStream_t stream, const void* in, void* out, void* scratch) const;

 private:
  GmflowTransformerNet(std::unique_ptr<GmflowAttentionNet> attention, std::unique_ptr<GmflowMlpNet> mlp,
                       long tokens, std::size_t token_bytes);

  std::unique_ptr<GmflowAttentionNet> attention_;
  std::unique_ptr<GmflowMlpNet> mlp_;
  long tokens_;
  std::size_t token_bytes_;
};

}  // namespace kirari::gpu::cuda
