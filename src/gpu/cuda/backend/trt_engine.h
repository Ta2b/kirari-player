// Un moteur TensorRT désérialisé, avec ses contextes d'exécution, vu comme gpu::Engine.
//
// L'enveloppe ne connaît que ce que SPAN, RIFE et DistilDRBA demandent : 1 à kMaxInputs entrées et 1 à
// kMaxOutputs sorties FP16 de formes fixes (DistilDRBA fusionné : plusieurs).
#pragma once

#include <array>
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
#include "gpu/cuda/backend/trt_captured_call.h"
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

  // Valide les adresses/formes et lance sur stream. Un contexte immuable par clé de capture, un autre
  // pour les lancements directs, chauffé par le premier calcul utile. La première rencontre d'une clé
  // de graphe chauffe ensuite le contexte qui sera capturé ; au besoin,
  // les passages suivants restent directs en attendant sa fin. L'appareil de load est courant ;
  // l'appelant ordonne les voies/arènes et garde les flux en vie jusqu'à la destruction du moteur,
  // ou jusqu'à finish_trial pour les flux temporaires des essais locaux.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

  // Chemin réellement direct de l'encodeur TemporalFix : mêmes garanties de durée de vie que
  // enqueue_direct. Toute capture composée doit passer par dispatch_call.
  std::expected<void, Refusal> enqueue_plain(cudaStream_t stream,
                                             const std::shared_ptr<SharedActivations>& arena,
                                             std::span<const Tensor> inputs, std::span<const Tensor> outputs);

  // Lot B : crée un appel résident distinct du contexte direct, dans une zone déjà réservée. Le
  // même moteur partage ses huit jetons entre graphes ordinaires, chaînes et retraits.
  std::expected<TrtCapturedCall, CaptureDenial> prepare_call(cudaStream_t stream,
                                                             const std::shared_ptr<SharedActivations>& arena,
                                                             std::span<const Tensor> inputs,
                                                             std::span<const Tensor> outputs);
  std::expected<void, Refusal> dispatch_call(CapturedCalls<TrtCapturedCall>::Dispatch& dispatch,
                                             cudaStream_t stream,
                                             const std::shared_ptr<SharedActivations>& arena,
                                             std::span<const Tensor> inputs, std::span<const Tensor> outputs);
  std::size_t captured_resident() const { return residency_.resident(); }

  // La mémoire d'activation que ce moteur demande à sa zone.
  std::int64_t activation_bytes() const;

  // Le mot du moteur pour le journal du backend (graphes CUDA coupés après kCaptureAttempts
  // captures refusées), une fois ; vide sinon.
  std::string take_notice() { return book_.take_notice(); }
  // Les compteurs des graphes (chantier 0.4).
  const GraphCounters& graph_counters() const { return book_.counters(); }

  // Frontière d'un essai au chargement : attendre, oublier les captures et l'identité du flux direct
  // temporaire AVANT sa destruction. Même en cas de refus, aucune capsule ne garde son handle. Un refus
  // rend ce moteur inapte au repli (le détenteur doit refuser le chargement).
  struct TrialFinish {
    cudaError_t error = cudaSuccess;           // premier refus
    cudaError_t recovery_error = cudaSuccess;  // dernier refus du drainage/repli, s'il y en a un
    bool lost = false;
    bool unproven = false;  // aucune synchronisation n'a prouvé la fin d'au moins une utilisation
    bool clean() const { return error == cudaSuccess && !lost && !unproven; }
  };
  [[nodiscard]] TrialFinish finish_trial(cudaStream_t stream) noexcept;
  static Refusal trial_refusal(TrialFinish status, std::string_view operation);
  bool trial_clean() const { return trial_failure_.clean(); }

 private:
  TrtEngine();

  int device_ = -1;  // device courant au chargement, à rétablir sur le thread qui détruit le moteur
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  // Contexte direct, jamais capturé ; chaque occurrence composée ou ordinaire possède le sien.
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_;
  std::vector<Shape> input_shapes_;
  std::vector<Shape> output_shapes_;
  std::vector<int> input_pitches_;
  std::vector<int> output_pitches_;
  // La clé couvre le flux et l'arène : un contexte capturé ne change plus d'adresses ni de zone/aux.
  struct GraphKey {
    std::array<std::uintptr_t, kMaxInputs + kMaxOutputs> addresses{};
    cudaStream_t stream = nullptr;
    const SharedActivations* arena = nullptr;
    const void* memory = nullptr;
    std::uint64_t generation = 0;
    friend bool operator==(const GraphKey&, const GraphKey&) = default;
  };
  struct Capsule;
  static constexpr std::size_t kMaxGraphs = TrtCaptureResidency::kCapacity;
  static constexpr int kCaptureAttempts = 3;
  GraphBook<GraphKey> book_{kMaxGraphs, kCaptureAttempts};
  TrtCaptureResidency residency_;
  // Un emplacement en retrait occupe encore sa place : même après clear(), pas de 9e contexte capturé.
  std::array<std::unique_ptr<Capsule>, kMaxGraphs> capsules_{};
  // Files auxiliaires du moteur, non bloquantes, créées ici et données au contexte : celles que
  // TensorRT crée seul sont bloquantes, et un lancement sur le flux par défaut d'un autre fil (les
  // noyaux de l'encodeur NVENC) dépend alors d'elles ; pendant une capture, ce lancement l'invalide
  // (CUDA 906 chez lui, 901 ici).
  std::vector<cudaStream_t> aux_streams_;
  int aux_priority_ = 0;  // priorité des files auxiliaires : celle de la voie qui lance (étape 11.6)
  // Les files auxiliaires directes refaites à la priorité de `stream` si elle a changé.
  std::expected<void, Refusal> match_aux_priority(cudaStream_t stream);
  std::shared_ptr<SharedActivations> shared_;
  std::uint64_t shared_generation_ = 0;  // zone posée sur le contexte ; 0 : aucune
  // Dernier lancement direct ordinaire : seule une transition de flux ou de zone attend sa fin côté hôte.
  cudaEvent_t direct_done_ = nullptr;
  cudaStream_t direct_stream_ = nullptr;
  bool direct_pending_ = false;
  bool direct_marked_ = false;
  bool direct_warmed_ = false;  // le premier calcul utile amorce toujours le repli, avant toute capsule
  TrialFinish trial_failure_{};
  std::expected<void, Refusal> wait_direct();
  std::expected<void, Refusal> enqueue_direct(cudaStream_t stream,
                                              const std::shared_ptr<SharedActivations>& arena,
                                              std::span<const Tensor> inputs,
                                              std::span<const Tensor> outputs);
  std::expected<void, Refusal> validate(std::span<const Tensor> inputs,
                                        std::span<const Tensor> outputs) const;
  std::expected<void, Refusal> bind_context(nvinfer1::IExecutionContext& context,
                                            std::span<const Tensor> inputs,
                                            std::span<const Tensor> outputs) const;
  // La zone commune posée, les adresses des tenseurs et les files auxiliaires donnés au contexte.
  std::expected<void, Refusal> place(const std::shared_ptr<SharedActivations>& arena,
                                     std::span<const Tensor> inputs, std::span<const Tensor> outputs);
  std::expected<void, Refusal> retire(std::size_t index);
  std::expected<void, Refusal> discard_stale();
  std::expected<std::unique_ptr<Capsule>, Refusal> prepare_capsule(
      const GraphKey& key, const std::shared_ptr<SharedActivations>& arena, std::span<const Tensor> inputs,
      std::span<const Tensor> outputs);
  std::expected<void, Refusal> launch(const GraphBook<GraphKey>::Pick& pick, const GraphKey& key,
                                      const std::shared_ptr<SharedActivations>& arena,
                                      std::span<const Tensor> inputs, std::span<const Tensor> outputs);
};

}  // namespace kirari::gpu::cuda
