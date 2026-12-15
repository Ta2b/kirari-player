// Backend Vulkan (gpu/backend.h, ABI 3) : l'appareil de rendu adopté tel quel (mêmes VkDevice et
// VkImage que libplacebo, aucune interop) ou, sans appareil fourni, un appareil créé (outils,
// banc, tests) ; les noyaux de la chaîne (io/kernel_ops.h) ; les réseaux de lower construits en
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
#include "gpu/vulkan/backend/device/profile.h"
#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/net/artifact.h"
#include "gpu/vulkan/backend/net/engine.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/backend/tune/autotune.h"
#include "gpu/vulkan/backend/tune/gate.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"

namespace kirari::gpu::vk {

namespace net {
struct BuildRequest;
}  // namespace net

// Réglages hors contrat, pour les tests et le banc.
struct BackendOptions {
  bool autotune = true;  // false : le premier candidat de chaque nœud, sans mesure
  // Profil des dispatchs des réseaux (tune/profile.h) : aussi par BackendInit::profile_dispatches. Un tableau
  // par shader au journal quand le réseau se décharge.
  bool profile_dispatches = false;
  // La porte stricte (kStrictPrecision) : aussi par BackendInit::trials. Entre dans la clé des artefacts.
  bool strict_precision = false;
  net::TunerOptions tuner;
  // Couche de validation Vulkan sur l'appareil que le backend crée lui-même (sans appareil de
  // rendu) : ses messages vont au journal et à validation_sink (tests : chaque erreur en échec).
  bool validation = false;
  std::function<void(bool error, std::string_view message)> validation_sink;
  bool alias_lanes = false;                   // tests : CreateOptions::alias_lanes
  std::optional<CreateOptions::Queue> queue;  // bancs : CreateOptions::queue
  // Bancs : les ResConv du bloc 2 de DistilDRBA hors de la porte stricte, comme la queue du natif CUDA, qui
  // somme en float16 (nets/drba/tail.cuh) ; le reste du réseau garde la porte stricte.
  bool drba_tail_sums16 = false;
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
  // Voies sur plusieurs files quand l'appareil en a (sched/queue.h, V7).
  void use_lane(Lane lane) override {
    if (queue_) queue_->use_lane(lane);
  }

  VkContext& context() { return *context_; }
  MemoryAllocator& memory() { return *memory_; }
  const DeviceProfile& profile() const { return profile_; }
  // NOLINTNEXTLINE(bugprone-unchecked-optional-access) : posée par create, avant tout appel.
  BackendQueue& queue() { return *queue_; }

 private:
  explicit VulkanBackend(const BackendInit& init, BackendOptions options);
  std::expected<void, Refusal> open(const BackendInit& init);
  void log(BackendLogLevel level, std::string_view message) const;
  // RIFE fusionné (nets/rife/backend.cpp) : un manifeste « .rifefused » construit chacun de ses morceaux
  // en artefact ; la clé de l'artefact les nomme tous.
  // V9 : le réseau construit avec l'autotuner rejoué contre ses noyaux de référence (tune/gate.h) ; les
  // choix repliés si sa sortie s'en éloigne trop. Porte non jouée ou repli refusé : les noyaux de référence
  // partout (P2.45) ; refus s'ils ne s'abaissent pas non plus, rien d'invérifié n'est écrit.
  // tuner : ses relevés chiffrent le gain d'une précision réduite gardée ; rien (rechargement), gain non
  // mesuré. progress : l'arrêt est lu entre deux rejeux et la fin de la barre (95 à 100 %) avance avec eux
  // (C45-02) ; rien (rechargement), pas d'arrêt ni de progression. Un arrêt et un réseau injugeable (valeur
  // non finie du calcul de référence, C45-04) sont rendus tels quels, sans repli.
  // strict : la porte de la construction (BuildRequest::strict) ; rien, celle des options. Rend ce que les
  // choix sont devenus (gardés, sommes en float, noyaux de référence).
  std::expected<void, Refusal> to_reference_kernels(net::ArtifactData& data) const;
  std::expected<net::GateVerdict, Refusal> gate(const ModelSpec& model, net::ArtifactData& data,
                                                const net::Autotuner* tuner = nullptr,
                                                const Progress* progress = nullptr,
                                                std::optional<bool> strict = std::nullopt);
  // Des choix de table que la porte refuse ensemble (verdict) : le réseau reconstruit aux choix déduits, sans
  // table, sous la même porte ; data prend ceux-là s'ils s'en tirent mieux. Refus : un arrêt, un appareil
  // perdu ; tout autre échec laisse les choix de la table.
  std::expected<void, Refusal> without_table(const ModelSpec& model, const net::BuildRequest& request,
                                             net::ArtifactData& data, net::GateVerdict verdict,
                                             Progress& progress);
  // build() d'un réseau seul, sur une requête déjà faite : les morceaux du RIFE fusionné y passent avec leur
  // propre précision (nets/rife/backend.cpp).
  std::expected<net::BuildRequest, Refusal> request_for(const ModelSpec& model, const ShapeSet& shapes) const;
  std::expected<Artifact, Refusal> build_request(const ModelSpec& model, const net::BuildRequest& request,
                                                 Progress& progress);
  std::expected<Artifact, Refusal> build_rife_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_rife_fused(const Artifact& artifact);
  // DistilDRBA fusionné (nets/drba/backend.cpp) : un manifeste « .drbafused » construit ses quatre morceaux ;
  // load les relie par les noyaux de colle (nets/drba/fused_engine.h).
  std::expected<Artifact, Refusal> build_drba_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_drba_fused(const Artifact& artifact);
  // TemporalFix fusionné (nets/tfix/backend.cpp) : un manifeste « .tfixfused » construit ses morceaux
  // (l'encodeur, ou les trois blocs et la tête) ; load les relie par les noyaux de colle
  // (nets/tfix/fused_engine.h).
  std::expected<Artifact, Refusal> build_tfix_fused(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_tfix_fused(const Artifact& artifact);

  BackendLog log_;
  std::filesystem::path cache_dir_;
  std::filesystem::path pipeline_cache_file_;  // vide : sans dossier de cache
  // Écrit le cache de pipelines s'il a grandi depuis sa lecture ou sa dernière écriture (après une
  // construction, un chargement, et à la fermeture).
  void save_pipelines();
  std::mutex pipelines_saved_mutex_;
  std::size_t pipelines_saved_ = 0;  // taille du fichier lu ou écrit
  BackendOptions options_;
  void take_trials(std::uint32_t trials);         // --vk-no-matrix, --vk-autotune (open)
  void take_f16_dot2(std::optional<bool> bench);  // défaut, ou KIRARI_AB_VK_F16_DOT2 (take_trials)
  void settle_tables();                           // tables pré-réglées et mode de l'autotuner (open)
  bool reference_ = false;  // kReferenceKernels : noyaux de référence partout, cache à part
  bool int8_dot4_ = false;  // --vk-int8-dot4 : graphes INT8 par produits dot4 (kTrialVkInt8Dot4)
  bool remeasure_ = false;  // --vk-autotune : les artefacts en cache se reconstruisent, mesurés
  std::unique_ptr<VkContext> context_;
  std::unique_ptr<MemoryAllocator> memory_;
  std::unique_ptr<PipelineCache> pipelines_;
  DeviceProfile profile_;
  std::optional<BackendQueue> queue_;
  std::unique_ptr<VulkanKernelOps> kernels_;
};

// Le contexte d'un appareil de rendu Vulkan partagé : sa file compute, son verrou de file.
// Refus DeviceMismatch : appareil sans description Vulkan.
std::expected<AdoptedDevice, Refusal> adopted_device(const GpuDevice& render);

}  // namespace kirari::gpu::vk
