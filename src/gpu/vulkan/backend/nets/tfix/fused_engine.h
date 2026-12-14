// TemporalFix fusionné sur le backend Vulkan (kernels/spec/tfix_fused.h, docs/temporalfix.md) : les deux
// moteurs du cache de l'encodeur, avec l'interface de ceux du backend CUDA
// (gpu/nvidia/nets/tfix/tfix_fused_engine.h), que l'étage ne distingue pas.
//
// - L'encodeur : une image de travail (1 × 3) → son tampon gardé (1 × P plans) : en demi-taille l'image
// moyennée
//   2 × 2, puis les traits (le morceau de l'encodeur, un moteur Vulkan), puis les trois niveaux de pyramide.
// - La fenêtre : sept images de travail (« input_0 » à « input_6 ») et leurs sept tampons gardés («
// features_0 »
//   à « features_6 ») → l'image du milieu stabilisée. Les six appuis passent en un lot de six par les trois
//   blocs et la tête (quatre moteurs Vulkan), reliés par les noyaux tfix_fused_*.comp ; les tampons
//   intermédiaires vivent dans le tampon du moteur (kernels::tfix_layout, en plans, les entrées que les Conv
//   lisent en Nhwc16 rangées par pixel).
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::vk {

// La clé d'un Artifact de ce moteur : « tfix-fused-vk:<encoder|window>:<w>x<h>:<half|full>:<a0>|<a1>… », la
// taille du réseau et les artefacts des morceaux (chemins complets, dans l'ordre du manifeste).
struct TfixFusedKey {
  bool window = false;
  int height = 0;  // le réseau
  int width = 0;
  bool half = false;
  std::vector<std::string> artifacts;
};
std::string tfix_fused_artifact_key(const TfixFusedKey& key);
// Rien si la clé est celle d'un autre moteur ou illisible.
std::optional<TfixFusedKey> tfix_fused_artifact_key_parse(std::string_view text);

// L'entrée et la sortie d'un morceau (lot de 1 pour l'encodeur, de 6 appuis pour la fenêtre), en plans : le
// contrat de la construction et du chargement.
struct TfixPieceDims {
  std::array<std::int64_t, 4> input{};
  std::array<std::int64_t, 4> output{};
};
TfixPieceDims tfix_piece_dims(bool window, int piece, int height, int width);

class TfixFusedEngine final : public Engine {
 public:
  // Les morceaux chargés (l'encodeur seul, ou les trois blocs et la tête) : vérifie leurs formes et alloue le
  // tampon du moteur. Refus : InputMismatch (morceau de forme inattendue), ceux de l'allocation.
  static std::expected<std::unique_ptr<TfixFusedEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const TfixFusedKey& key,
      std::vector<std::unique_ptr<VulkanEngine>> pieces);
  ~TfixFusedEngine() override;
  TfixFusedEngine(const TfixFusedEngine&) = delete;
  TfixFusedEngine& operator=(const TfixFusedEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  bool window() const { return window_; }

  // L'encodeur : l'image de travail → le tampon gardé. La fenêtre : les sept images puis les sept tampons
  // gardés → l'image du milieu. Les enregistrements des noyaux sont faits au premier passage de ces tenseurs,
  // puis rejoués. Refus : InputMismatch (tenseur de type ou de forme inattendus), ceux des enregistrements et
  // de la file.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs);

 private:
  TfixFusedEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines)
      : context_(context), memory_(memory), pipelines_(pipelines), steps_(context.destroyed(), kMaxSteps) {}
  // Les noyaux de la fenêtre pour ces quatorze entrées et cette sortie : X0, colle des niveaux 1 et 2, entrée
  // de la tête, mélange (et en demi-taille le report sur l'image entière).
  struct Steps {
    std::array<BufferView, 15> io{};  // l'encodeur : l'image et le tampon gardé, le reste nul
    std::vector<std::unique_ptr<Recording>> steps;
    void retire(RetiredRecordings& retired) {
      for (auto& step : steps) retired.retire(std::move(step));
    }
  };
  std::expected<Steps*, Refusal> steps_for(std::span<const BufferView> io);
  std::expected<void, Refusal> enqueue_encoder(BackendQueue& queue, const BufferView& rgb,
                                               const BufferView& packed);
  std::expected<void, Refusal> enqueue_window(BackendQueue& queue, std::span<const BufferView> io);
  BufferView zone(std::size_t offset, std::int64_t elements) const;

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  std::vector<std::unique_ptr<VulkanEngine>> pieces_;
  bool window_ = false;
  int height_ = 0;  // le réseau
  int width_ = 0;
  bool half_ = false;
  kernels::TfixLayout layout_;
  // Les entrées des morceaux lues en Nhwc16 (la construction les a prises, net/build.h) : bit i pour le
  // morceau i (kernels::tfix_layout, X_b puis la tête).
  unsigned hwc_ = 0;
  std::optional<Buffer> zone_;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_;
  // L'encodeur : les enregistrements par paire (image, tampon gardé) ; la fenêtre : par jeu d'entrées.
  static constexpr std::size_t kMaxSteps = 16;
  RecordingSets<Steps> steps_;
  RetiredRecordings retired_;
};

}  // namespace kirari::gpu::vk
