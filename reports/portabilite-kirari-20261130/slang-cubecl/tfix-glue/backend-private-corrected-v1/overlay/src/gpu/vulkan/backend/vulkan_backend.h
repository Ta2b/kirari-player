// Backend Vulkan (gpu/backend.h, ABI 3) : l'appareil de rendu adopté tel quel (mêmes VkDevice et
// VkImage que libplacebo, aucune interop) ou, sans appareil fourni, un appareil créé (outils,
// banc, tests) ; les noyaux de la chaîne (kernel_ops.h) ; les réseaux de gpu_ir construits en
// artefacts dans le dossier de cache, chargés, puis rejoués sur la file du backend.
//
// Bibliothèque statique : kirari_backend_vulkan (entry.cpp) l'enveloppe dans les points d'entrée
// extern "C" ; les tests l'utilisent directement.
#pragma once

#include <atomic>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/span_fp8/package.h"
#include "gpu/span_fp8/package_model.h"
#include "gpu/vulkan/backend/device_profile.h"
#include "gpu/vulkan/backend/kernel_ops.h"
#include "gpu/vulkan/backend/net_artifact.h"
#include "gpu/vulkan/backend/net_autotune.h"
#include "gpu/vulkan/backend/net_engine.h"
#include "gpu/vulkan/backend/net_runtime.h"
#include "gpu/vulkan/backend/queue.h"
#include "gpu/vulkan/backend/tfix_vk_owned_views.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"

namespace kirari::gpu::vk {

struct HostViews;  // vulkan_backend_detail.h
struct Span8Run;   // vulkan_span_derive.cpp

// Réglages hors contrat, pour les tests et le banc.
struct BackendOptions {
  bool autotune = true;       // false : le premier candidat de chaque nœud, sans mesure
  bool tfix_private = false;  // expérimentation non qualifiée, S1 stock demi-1080p
  // Profil des dispatchs des réseaux (net_profile.h) : aussi par BackendInit::profile_dispatches. Un tableau
  // par shader au journal quand le réseau se décharge.
  bool profile_dispatches = false;
  // La porte stricte (kStrictPrecision) : aussi par BackendInit::trials. Entre dans la clé des artefacts.
  bool strict_precision = false;
  net::TunerOptions tuner;
  // Runtime hôte facultatif (net_runtime.h), utilisé par les tests du contrat d'interopérabilité.
  net::RuntimeFactory runtime;
  // Couche de validation Vulkan sur l'appareil que le backend crée lui-même (sans appareil de
  // rendu) : ses messages vont au journal et à validation_sink (tests : chaque erreur en échec).
  bool validation = false;
  std::function<void(bool error, std::string_view message)> validation_sink;
  bool alias_lanes = false;           // tests : CreateOptions::alias_lanes
  bool rife_fused_for_tests = false;  // voie expérimentale non qualifiée, inaccessible au lecteur
  // Tests de derive_span_fp8 sous lavapipe : la dérivation sans matrices FP8 (le noyau direct calcule le même
  // arrondi E4M3 en float), et le côté des tuiles de sa calibration (0 : celui du lecteur, 512).
  bool span_fp8_emulated = false;
  int span_fp8_tile = 0;
};

// Un réseau chargé : son moteur et les noms de ses entrées et sorties.
class VulkanEngine final : public Engine {
 public:
  explicit VulkanEngine(std::unique_ptr<net::NetEngine> net)
      : net_(std::move(net)), views_(net_->graph().inputs.size() + net_->graph().outputs.size()) {}
  std::span<const std::string> input_names() const override { return net_->input_names(); }
  std::span<const std::string> output_names() const override { return net_->output_names(); }
  net::NetEngine& net() { return *net_; }
  // Les vues des entrées puis des sorties d'un enqueue, à la taille du graphe (plusieurs pour
  // DistilDRBA fusionné) : allouées une fois au chargement, pas à chaque image.
  std::span<BufferView> io_views() { return views_; }

 private:
  std::unique_ptr<net::NetEngine> net_;
  std::vector<BufferView> views_;
};

class VulkanBackend final : public Backend {
 public:
  // Refus : DeviceMismatch (appareil de rendu qui n'est pas Vulkan), ceux de l'adoption ou de la
  // création de l'appareil (LibraryUnavailable, DeviceUnavailable, FeatureUnavailable…).
  static std::expected<std::unique_ptr<VulkanBackend>, Refusal> create(const BackendInit& init,
                                                                       BackendOptions options = {});

  VulkanBackend(const VulkanBackend&) = delete;
  VulkanBackend& operator=(const VulkanBackend&) = delete;
  VulkanBackend(VulkanBackend&&) = delete;
  VulkanBackend& operator=(VulkanBackend&&) = delete;
  ~VulkanBackend() override;

  BackendCaps capabilities() const override;
  DeviceMatch match(const DeviceUuid& render_device) const override;
  std::expected<Artifact, Refusal> build(const ModelSpec& model, const ShapeSet& shapes,
                                         Progress& progress) override;
  std::expected<std::unique_ptr<Engine>, Refusal> load(const Artifact& artifact) override;
  // Le backend lit les images décodées par KernelOps::ingest et écrit le ring par write_ring :
  // aucune image ne devient tenseur sans copie. Refus FormatUnsupported, toujours.
  std::expected<std::unique_ptr<TensorBuffer>, Refusal> alloc_tensor(TensorType type,
                                                                     const Shape& shape) override;
  KernelOps* kernels() override { return kernels_.get(); }
  std::expected<void, Refusal> enqueue(Engine& engine, std::span<const Tensor> inputs,
                                       std::span<Tensor> outputs) override;
  std::expected<Fence, Refusal> signal() override;
  std::expected<void, Refusal> wait(const Fence& fence) override;
  // Le paquet « .span8 » calibré, jugé et chronométré sur une carte à matrices FP8 (vulkan_span_derive.cpp).
  // Refus FormatUnsupported : pas de matrices FP8, paquet FP16 ou taille refusée ; ShapeInvalid : images
  // absentes ou de tailles différentes ; GpuMemoryExhausted, Cancelled ; ceux des constructions.
  std::expected<SpanFp8Derivation, Refusal> derive_span_fp8(const SpanFp8Request& request,
                                                            Progress& progress) override;
  // Voies sur plusieurs files quand l'appareil en a (queue.h, V7).
  void use_lane(Lane lane) override {
    if (queue_) queue_->use_lane(lane);
  }

  VkContext& context() { return *context_; }
  MemoryAllocator& memory() { return *memory_; }
  const DeviceProfile& profile() const { return profile_; }
  bool supports_tfix_private() const;  // capacité privée + opt-in, pas une capacité produit
  bool owns_tfix_view(const Tensor& t, std::uint64_t bytes) const {
    return tfix_views_ && tfix_views_->contains(t.handle, t.offset, bytes, t.type);
  }
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access) : posée par create, avant tout appel.
  BackendQueue& queue() { return *queue_; }
  // Chemin de l'artefact de ce modèle à cette forme, construit ou non.
  std::filesystem::path artifact_path(const ModelSpec& model, const ShapeSet& shapes) const;

 private:
  friend struct Span8Run;
  explicit VulkanBackend(const BackendInit& init, BackendOptions options);
  std::expected<void, Refusal> open(const BackendInit& init);
  void log(BackendLogLevel level, std::string_view message) const;
  // RIFE fusionné (vulkan_rife_fused.cpp) : un manifeste « .rifefused » construit chacun de ses morceaux
  // en artefact ; la clé de l'artefact les nomme tous.
  // V9 : le réseau construit avec l'autotuner rejoué contre ses noyaux de référence (net_gate.h) ; les
  // choix repliés si sa sortie s'en éloigne trop. Porte non jouée ou repli refusé : les noyaux de référence
  // partout (P2.45) ; refus s'ils ne s'abaissent pas non plus, rien d'invérifié n'est écrit.
  // tuner : ses relevés chiffrent le gain d'une précision réduite gardée ; rien (rechargement), gain non
  // mesuré. progress : l'arrêt est lu entre deux rejeux et la fin de la barre (95 à 100 %) avance avec eux
  // (C45-02) ; rien (rechargement), pas d'arrêt ni de progression. Un arrêt et un réseau injugeable (valeur
  // non finie du calcul de référence, C45-04) sont rendus tels quels, sans repli.
  std::expected<void, Refusal> gate(const ModelSpec& model, net::ArtifactData& data,
                                    const net::Autotuner* tuner = nullptr,
                                    const Progress* progress = nullptr);
  std::expected<Artifact, Refusal> build_rife_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_rife_fused(const Artifact& artifact);
  // DistilDRBA fusionné (vulkan_drba_fused.cpp) : un manifeste « .drbafused » construit ses quatre morceaux ;
  // load les relie par les noyaux de colle (drba_fused_engine.h).
  std::expected<Artifact, Refusal> build_drba_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_drba_fused(const Artifact& artifact);
  std::expected<Artifact, Refusal> build_tfix_private(const ModelSpec& model, const ShapeSet& shapes,
                                                      Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_tfix_private(const Artifact& artifact);
  // Les octets privés sont déjà authentifiés : ils ne doivent jamais être relus via leur chemin.
  std::expected<Artifact, Refusal> build_net_model(
      const ModelSpec& model, const ShapeSet& shapes, Progress& progress,
      std::optional<std::span<const std::byte>> exact = std::nullopt);
  std::expected<std::unique_ptr<Engine>, Refusal> load_net_data(net::ArtifactData data,
                                                                const std::filesystem::path& path,
                                                                bool exact = false);
  // Le chemin d'un runtime (vulkan_backend_runtime.cpp).
  std::expected<Artifact, Refusal> build_runtime(const ModelSpec& model, const ShapeSet& shapes,
                                                 Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_runtime(const Artifact& artifact);
  std::expected<std::unique_ptr<TensorBuffer>, Refusal> alloc_runtime_tensor(TensorType type,
                                                                             const Shape& shape);
  std::expected<void, Refusal> enqueue_runtime(Engine& engine, std::span<const Tensor> inputs,
                                               std::span<Tensor> outputs);
  // Fin d'une étape faite par le runtime sur son propre fil (RuntimeNet::run_deferred) : son
  // échec éventuel est gardé pour le prochain enqueue, et l'étape est signalée quoi qu'il
  // arrive, sans quoi la file attendrait sans fin.
  // La dérivation du SPAN FP8 (vulkan_span_derive.cpp) : le graphe d'un paquet construit en moteur à cette
  // taille, avec l'autotuner et la porte de la lecture (tuned) ou les noyaux par défaut (la référence) ; la
  // file vidée et attendue sur l'hôte ; une copie entre tampons, après cette attente.
  std::expected<std::unique_ptr<Engine>, Refusal> span8_engine(const span_fp8::Package& package,
                                                               const span_fp8::ModelOptions& options,
                                                               int width, int height, bool tuned,
                                                               Progress& progress);
  std::expected<void, Refusal> finish_on_host();
  std::expected<void, Refusal> copy_on_host(VkBuffer from, VkDeviceSize from_offset, VkBuffer to,
                                            VkDeviceSize to_offset, VkDeviceSize size);
  void finish_host_step(BackendQueue& queue, std::uint64_t signal, std::expected<void, Refusal> ran);

  // L'artefact que build() vient de lire, vérifier et trouver valable : load() le reprend au lieu de le
  // relire, de le désérialiser et de le revérifier (C45-07). Consommé par load(), jamais gardé au-delà.
  struct Checked {
    std::filesystem::path path;
    net::ArtifactData data;
  };
  std::mutex checked_mutex_;
  std::optional<Checked> checked_;

  BackendLog log_;
  std::filesystem::path cache_dir_;
  std::filesystem::path pipeline_cache_file_;  // vide : sans dossier de cache
  BackendOptions options_;
  std::shared_ptr<TfixVkOwnedViews> tfix_views_;  // nul hors essai privé
  std::unique_ptr<VkContext> context_;
  std::unique_ptr<MemoryAllocator> memory_;
  std::unique_ptr<PipelineCache> pipelines_;
  DeviceProfile profile_;
  std::optional<BackendQueue> queue_;
  std::unique_ptr<VulkanKernelOps> kernels_;
  std::shared_ptr<net::Runtime> runtime_;
  std::shared_ptr<HostViews> host_views_;  // projections des tenseurs d'un runtime
  // Alignement des mémoires hôte du runtime que Vulkan importe (GPU intégré) ; 0 : sans import.
  std::uint64_t host_alignment_ = 0;
  bool host_import_checked_ = false;  // le GPU a relu un premier import (host_imported_tensor)
  // Le premier échec d'une étape différée, écrit par le fil du runtime, rendu au prochain enqueue.
  std::mutex runtime_mutex_;
  std::optional<Refusal> runtime_failure_;  // figé après kMaxStepFailures échecs de suite
  int step_failures_ = 0;                   // échecs de suite des étapes différées
};

// Le contexte d'un appareil de rendu Vulkan partagé : sa file compute, son verrou de file.
// Refus DeviceMismatch : appareil sans description Vulkan.
std::expected<AdoptedDevice, Refusal> adopted_device(const GpuDevice& render);

}  // namespace kirari::gpu::vk
