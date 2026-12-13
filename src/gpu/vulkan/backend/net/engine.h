// Réseau chargé sur l'appareil : pipelines créés, poids envoyés une fois, arène des activations
// allouée selon le plan mémoire de lower ; un tenseur rangé dans un autre (net/alias.h) est lié
// par une vue dans sa racine. Un enregistrement par jeu de tenseurs d'entrée et
// de sortie, fait au premier passage puis rejoué tel quel : rien n'est alloué ni recalculé par
// image. Au-delà de kMaxRecordings jeux, le plus ancien sort du cache et se libère à la fin de sa
// dernière exécution, sans attente hôte (RetiredRecordings).
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/tune/profile.h"
#include "gpu/vulkan/backend/tune/query.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "lower/ir.h"
#include "lower/memory_plan.h"

namespace kirari::gpu::vk::net {

// Réglages de débogage du moteur.
struct NetEngineOptions {
  // Profil des dispatchs (tune/profile.h) : une estampille avant et après chacun, un tableau par
  // shader au journal à la destruction. Faux : aucun coût.
  bool profile_dispatches = false;
  // Reçoit le tableau du profil, et le constat d'un appareil sans horodatage. Vide : rien n'est écrit.
  std::function<void(std::string_view)> log;
};

class NetEngine {
 public:
  // SPAN en régime : deux entrées RGB × deux sorties en alternance, plus la sortie finale et
  // l'image du milieu : jusqu'à 7 jeux ; le double pour la lecture anticipée et l'export.
  static constexpr std::size_t kMaxRecordings = 16;
  // Exécutions gardées pour le rapport du profil ; au-delà, les suivantes ne sont plus lues.
  static constexpr std::size_t kMaxProfileRuns = 1024;

  // Refus : FeatureUnavailable (shader absent), ceux du plan mémoire, de l'allocateur et du
  // cache de pipelines.
  static std::expected<std::unique_ptr<NetEngine>, Refusal> create(VkContext& context,
                                                                   MemoryAllocator& memory,
                                                                   PipelineCache& pipelines,
                                                                   lower::Graph graph, Program program,
                                                                   NetEngineOptions options = {});

  NetEngine(const NetEngine&) = delete;
  NetEngine& operator=(const NetEngine&) = delete;
  NetEngine(NetEngine&&) = delete;
  NetEngine& operator=(NetEngine&&) = delete;
  ~NetEngine();

  const lower::Graph& graph() const { return graph_; }
  // Le programme sans ses blobs, envoyés à l'appareil au chargement.
  const Program& program() const { return program_; }
  std::span<const std::string> input_names() const { return input_names_; }
  std::span<const std::string> output_names() const { return output_names_; }
  // Octets d'un tenseur d'entrée ou de sortie dans sa disposition (Nchw, son type).
  std::uint64_t input_bytes(std::size_t k) const;
  std::uint64_t output_bytes(std::size_t k) const;
  std::uint64_t arena_bytes() const { return plan_.arena_bytes; }

  // L'enregistrement de ces tenseurs, dans l'ordre de input_names() et output_names(), créé à
  // la première demande. Refus InputMismatch : nombre de vues ou vue trop petite.
  std::expected<Recording*, Refusal> recording(std::span<const BufferView> inputs,
                                               std::span<const BufferView> outputs);
  std::size_t recordings() const { return recordings_.size(); }  // jeux de tenseurs enregistrés

  // Le réseau une fois sur ces tenseurs, par tranches de dispatchs soumises et attendues l'une après
  // l'autre, sans enregistrement gardé : pour un passage unique (la porte de bout en bout) qui, d'un seul
  // envoi, dépasserait le délai qu'un pilote laisse à une soumission. amdgpu le ramène à 2 s pour toutes les
  // files (« reduce queue timeout to 2 seconds ») puis réinitialise la carte : VK_ERROR_DEVICE_LOST. Mesuré
  // sur RX 6500 (RADV, Linux 7.2) : SPAN b8f64 en 1080p, 1,26 s par image aux noyaux de référence, perdait la
  // carte dans la porte. Une tranche commence à un dispatch et double tant que la précédente a duré moins
  // du quart de kStepBudget. Refus : ceux de recording(), de la soumission et de l'attente.
  static constexpr std::chrono::milliseconds kStepBudget{200};
  std::expected<void, Refusal> run_stepwise(std::span<const BufferView> inputs,
                                            std::span<const BufferView> outputs);

  // Profil des dispatchs actif (demandé, et l'appareil horodate).
  bool profiling() const { return profiling_; }
  // Lit les estampilles de la dernière exécution de cet enregistrement, après l'avoir attendue sur
  // l'hôte, et l'ajoute aux exécutions du rapport. Sans effet hors profil, ou si l'enregistrement
  // n'a pas été soumis depuis la dernière lecture. Refus : ceux de l'attente et de la lecture.
  std::expected<void, Refusal> collect_profile(const Recording& recording);
  // Oublie les exécutions lues (la chauffe, avant la mesure).
  void clear_profile() { profile_runs_.clear(); }
  // Les médianes des exécutions lues jusqu'ici.
  ProfileReport profile_report() const { return summarize_profile(program_.dispatches, profile_runs_); }
  std::vector<NodeTime> node_profile() const {
    return summarize_nodes(graph_, program_.dispatches, profile_runs_);
  }

 private:
  struct Cached {
    std::vector<BufferView> views;
    std::unique_ptr<Recording> recording;
    std::uint64_t used = 0;
    QueryPool* stamps = nullptr;  // profil : 2 estampilles par dispatch ; nul sans profil
    std::uint64_t collected = 0;  // exécutions de recording déjà lues
  };

  NetEngine(VkContext& context, MemoryAllocator& memory, lower::Graph graph, Program program,
            NetEngineOptions options)
      : context_(context),
        memory_(memory),
        graph_(std::move(graph)),
        program_(std::move(program)),
        options_(std::move(options)),
        destroyed_mark_(context.destroyed().mark()) {}
  std::expected<void, Refusal> prepare(PipelineCache& pipelines);
  // Refus InputMismatch : nombre de vues ou vue trop petite.
  std::expected<void, Refusal> check_views(std::span<const BufferView> inputs,
                                           std::span<const BufferView> outputs) const;
  std::expected<BufferView, Refusal> resolve(const Binding& binding, std::span<const BufferView> inputs,
                                             std::span<const BufferView> outputs) const;
  // La place d'un tenseur qui n'est rangé dans aucun autre.
  std::expected<BufferView, Refusal> root_view(lower::TensorId id, std::span<const BufferView> inputs,
                                               std::span<const BufferView> outputs) const;
  std::expected<std::unique_ptr<Recording>, Refusal> record(std::span<const BufferView> inputs,
                                                            std::span<const BufferView> outputs,
                                                            QueryPool*& stamps);
  // Lit les enregistrements du profil qui ont fini une exécution pas encore lue, sans attendre.
  void collect_idle_profiles();
  std::expected<void, Refusal> read_stamps(Cached& cached);
  // Retire les jeux dont un tampon a été détruit depuis la dernière recherche : sa poignée peut
  // déjà désigner un autre tampon (destroyed_log.h).
  void forget_destroyed();

  VkContext& context_;
  MemoryAllocator& memory_;
  lower::Graph graph_;
  Program program_;
  lower::MemoryPlan plan_;
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
  std::vector<const Pipeline*> pipelines_;                // un par dispatch
  std::vector<std::optional<lower::Allocation>> places_;  // par tenseur : sa place dans l'arène
  std::vector<VkDeviceSize> blob_offsets_;
  std::vector<VkDeviceSize> blob_sizes_;
  std::optional<Buffer> arena_;
  std::optional<Buffer> blobs_;
  std::optional<Buffer> scratch_;  // Program::scratch_bytes
  std::optional<Buffer> dummy_;
  NetEngineOptions options_;
  bool profiling_ = false;
  TimestampSupport timestamps_;
  // Les pools d'estampilles, déclarés avant les enregistrements qui les écrivent : détruits après
  // eux, donc après la fin de leur dernière exécution.
  std::vector<std::unique_ptr<QueryPool>> stamp_pools_;
  std::vector<ProfileRun> profile_runs_;
  std::vector<Cached> recordings_;
  bool evicted_logged_ = false;  // l'éviction d'un jeu s'est dite au journal (C45-08)
  RetiredRecordings retired_;    // sortis du cache, libérés à leur arrêt (avant l'arène)
  std::uint64_t uses_ = 0;
  std::uint64_t destroyed_mark_ = 0;  // DestroyedLog::mark à la dernière purge
  std::vector<std::uint64_t> gone_;
};

}  // namespace kirari::gpu::vk::net
