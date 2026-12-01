// Un moteur TensorRT désérialisé et son contexte d'exécution, vus comme gpu::Engine.
//
// L'enveloppe ne connaît que ce que SPAN, RIFE et DistilDRBA demandent : 1 à kMaxInputs entrées et 1 à
// kMaxOutputs sorties FP16 de formes fixes (DistilDRBA fusionné : plusieurs).
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/cuda/backend/shared_activations.h"
#include "gpu/graph_book.h"

namespace nvinfer1 {
class IRuntime;
class ICudaEngine;
class IExecutionContext;
}  // namespace nvinfer1

namespace kirari::gpu::cuda {

class TrtEngine final : public Engine {
 public:
  static constexpr std::size_t kMaxInputs = 16;
  static constexpr std::size_t kMaxOutputs = 16;
  // Lit et désérialise le moteur. Refus : fichier illisible (IoFailed), moteur refusé par
  // ce TensorRT (VendorCallFailed), entrée ou sortie qui n'est pas un tenseur FP16 de rang 4, rangé en plans
  // ou en HWC8.
  // shared : les activations dans cette zone commune (kUSER_MANAGED), sinon dans celle du
  // contexte.
  static std::expected<std::unique_ptr<TrtEngine>, Refusal> load(
      nvinfer1::IRuntime& runtime, const std::filesystem::path& path,
      std::shared_ptr<SharedActivations> shared = nullptr);
  // Pour un certificat : l'empreinte est celle du tampon réellement désérialisé.
  // Une empreinte attendue non vide est vérifiée AVANT de confier les octets au runtime.
  static std::expected<std::pair<std::unique_ptr<TrtEngine>, std::string>, Refusal> load_attested(
      nvinfer1::IRuntime& runtime, const std::filesystem::path& path, std::string_view expected_sha,
      std::shared_ptr<SharedActivations> shared = nullptr);
  ~TrtEngine() override;
  TrtEngine(const TrtEngine&) = delete;
  TrtEngine& operator=(const TrtEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }

  // Forme de l'entrée ou de la sortie i, telle que le moteur la fixe.
  Shape input_shape(std::size_t i) const { return input_shapes_[i]; }
  Shape output_shape(std::size_t i) const { return output_shapes_[i]; }
  // Rangement de l'entrée ou de la sortie i : 0 en plans (NCHW), sinon les canaux par pixel du format HWC8
  // (C arrondi au multiple de 8), pour un moteur construit avec --inputIOFormats=hwc8 (RIFE fusionné).
  int input_pitch(std::size_t i) const { return input_pitches_[i]; }
  int output_pitch(std::size_t i) const { return output_pitches_[i]; }
  // Un profil OPT résolu ne suffit pas à prouver que les entrées sont statiques.
  bool static_inputs() const;

  // Pose les adresses et lance le moteur sur stream. Les formes doivent être celles du moteur.
  // Les mêmes adresses une troisième fois : le lancement passe par un graphe CUDA capturé à la
  // deuxième (la première prépare le contexte), qui rejoue les noyaux sans les relancer un à un.
  // arena : la zone de la voie de stream ; un moteur chargé avec une zone commune y passe (elle
  // grandit à sa taille au besoin, ses graphes sont refaits). L'appelant ordonne les voies.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

  // Comme enqueue, mais sans graphe CUDA propre : adresses posées, puis enqueueV3 sur stream. Pour un
  // appelant qui capture lui-même une chaîne de moteurs et de noyaux dans un seul graphe (RifeFusedEngine) :
  // le premier lancement d'une série d'adresses se fait hors capture, comme pour enqueue.
  std::expected<void, Refusal> enqueue_plain(cudaStream_t stream,
                                             const std::shared_ptr<SharedActivations>& arena,
                                             std::span<const Tensor> inputs, std::span<const Tensor> outputs);

  // La mémoire d'activation que ce moteur demande à sa zone.
  std::int64_t activation_bytes() const;

  // Empreinte des tactiques et formats extraite du moteur réel, jamais d'un rapport à côté du cache.
  std::expected<std::string, Refusal> inspector_sha256() const;

  // Le mot du moteur pour le journal du backend (graphes CUDA coupés après kCaptureAttempts
  // captures refusées), une fois ; vide sinon.
  std::string take_notice() { return book_.take_notice(); }
  // Les compteurs des graphes (chantier 0.4).
  const GraphCounters& graph_counters() const { return book_.counters(); }
  // Au chargement seulement, après la fin prouvée du flux d'essai : ses adresses sont temporaires.
  void forget_trial_graphs() { drop_graphs(); }

 private:
  TrtEngine() = default;
  static std::expected<std::unique_ptr<TrtEngine>, Refusal> load_impl(
      nvinfer1::IRuntime& runtime, const std::filesystem::path& path,
      std::shared_ptr<SharedActivations> shared, std::string* actual_sha, std::string_view expected_sha);

  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_;
  std::vector<Shape> input_shapes_;
  std::vector<Shape> output_shapes_;
  std::vector<int> input_pitches_;
  std::vector<int> output_pitches_;
  // Graphes capturés, par jeu d'adresses (les tampons de l'étage tournent sur quelques-uns).
  // Une capture refusée est réessayée au lancement suivant : un appel CUDA d'un autre fil au
  // mauvais moment peut l'invalider (les noyaux NVENC sur le flux par défaut le faisaient avant
  // aux_streams_) ; graphs_off_ après kCaptureAttempts refus, et les lancements restent directs.
  // 8 jeux d'adresses gardés. La PR 322 notait qu'à 16 le chargement du backend échouait et que le PSNR du
  // RIFE fusionné baissait ; aucune cause n'en est connue (C01-07) : les sous-moteurs du RIFE fusionné
  // passent par enqueue_plain, sans ces graphes, et la clé couvre adresses, zone et files auxiliaires. La
  // limite n'est donc pas une garantie d'exactitude ; à remesurer (docs/tests-pc.md) avant d'y toucher.
  static constexpr std::size_t kMaxGraphs = 8;
  static constexpr int kCaptureAttempts = 3;
  GraphBook<std::vector<std::uintptr_t>> book_{kMaxGraphs, kCaptureAttempts};
  std::vector<cudaGraphExec_t> execs_;  // les graphes, rangés par l'indice du registre
  // Files auxiliaires du moteur, non bloquantes, créées ici et données au contexte : celles que
  // TensorRT crée seul sont bloquantes, et un lancement sur le flux par défaut d'un autre fil (les
  // noyaux de l'encodeur NVENC) dépend alors d'elles ; pendant une capture, ce lancement l'invalide
  // (CUDA 906 chez lui, 901 ici).
  std::vector<cudaStream_t> aux_streams_;
  int aux_priority_ = 0;  // priorité des files auxiliaires : celle de la voie qui lance (étape 11.6)
  // Les files auxiliaires refaites à la priorité de `stream` si elle a changé ; les graphes capturés sur les
  // anciennes sont oubliés.
  std::expected<void, Refusal> match_aux_priority(cudaStream_t stream);
  std::shared_ptr<SharedActivations> shared_;
  std::uint64_t shared_generation_ = 0;  // zone posée sur le contexte ; 0 : aucune
  void drop_graphs();
  // La zone commune posée, les adresses des tenseurs et les files auxiliaires donnés au contexte.
  std::expected<void, Refusal> place(const std::shared_ptr<SharedActivations>& arena,
                                     std::span<const Tensor> inputs, std::span<const Tensor> outputs);
  std::expected<void, Refusal> launch(cudaStream_t stream,
                                      const GraphBook<std::vector<std::uintptr_t>>::Pick& pick);
};

}  // namespace kirari::gpu::cuda
