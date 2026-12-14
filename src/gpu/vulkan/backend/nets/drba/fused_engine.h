// DistilDRBA fusionné sur le backend Vulkan (kernels/spec/drba_fused.h, D7 de l'audit) : les quatre petits
// réseaux du découpage (l'encodeur en lot de trois images, et les blocs 0 à 2, chacun un NetEngine) reliés
// par les noyaux de colle GLSL (kernels/glsl/drba_fused_*.comp, portage des noyaux du backend CUDA). La tête
// de chaque bloc est coupée (net/head_split.h) : sa partie fixe, sur les canaux des images et encodages,
// est un NetEngine à part, joué une fois par paire.
// L'interface est celle du moteur DistilDRBA entier : deux entrées « pair01 » et « pair12 » de 1 × 7 × H × W
// et une sortie de 1 × 3 × H × W ; ou, variante mouvement, deux sorties : le flot 1 × 4 et le masque 1 × 1 du
// warp final. Les tampons intermédiaires (X_k, Y_k) vivent dans un tampon du moteur (drba_fused_layout).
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
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::vk {

// La clé d'un Artifact de ce moteur : « drba-fused-vk:<h>x<w>:<t>:<artefact0>|<artefact1>… », les artefacts
// des morceaux (chemins complets) dans l'ordre encodeur, blocs 0 à 2 sans la partie fixe de leur tête, puis
// ces parties fixes.
struct DrbaFusedKey {
  int height = 0;
  int width = 0;
  kernels::DrbaFusedPlan plan;
  std::vector<std::string> artifacts;
  friend bool operator==(const DrbaFusedKey&, const DrbaFusedKey&) = default;
};
std::string drba_fused_artifact_key(const DrbaFusedKey& key);
// Rien si la clé est celle d'un autre moteur ou illisible.
std::optional<DrbaFusedKey> drba_fused_artifact_key_parse(std::string_view text);

class DrbaFusedEngine final : public Engine {
 public:
  // Les morceaux chargés (encodeur, puis un par bloc) : vérifie leurs entrées et sorties contre le
  // découpage et alloue les tampons intermédiaires. Refus : InputMismatch, ceux de l'allocation.
  static std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DrbaFusedKey& key,
      std::vector<std::unique_ptr<VulkanEngine>> pieces);
  ~DrbaFusedEngine() override;
  DrbaFusedEngine(const DrbaFusedEngine&) = delete;
  DrbaFusedEngine& operator=(const DrbaFusedEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  void next_times_only() override { times_only_next_ = true; }
  int height() const { return height_; }
  int width() const { return width_; }

  // Soumet la chaîne sur queue : pre, encodeur, post, bloc 0, colle, bloc 1, colle, bloc 2, fin ; chaque
  // bloc joue la partie fixe de sa tête puis sa suite. Une sortie : l'image ; deux : le flot et le masque.
  // Les enregistrements de la colle sont faits au premier passage de ces tenseurs, puis rejoués. Après
  // next_times_only() sur les mêmes entrées, pre n'écrit que les plans du temps, l'encodeur, post et les
  // parties fixes des têtes sont sautés : les images réduites, leurs encodages et les sommes fixes de l'appel
  // précédent sont toujours dans les tampons intermédiaires, que rien d'autre n'écrit. Refus :
  // InputMismatch, ceux des enregistrements et de la file.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs);

 private:
  DrbaFusedEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines)
      : context_(context), memory_(memory), pipelines_(pipelines), glues_(context.destroyed(), kMaxGlues) {}
  // Les enregistrements de colle pour ces vues : pre, post, colles des blocs 1 et 2, fin.
  struct Glue {
    std::array<BufferView, 4> io{};  // pair01, pair12, sortie (ou flot), masque
    std::vector<std::unique_ptr<Recording>> steps;
    std::unique_ptr<Recording> times;  // pre, plans du temps seuls
    // Colles des blocs 1 et 2 d'un appel D6 (times_only), sans les canaux fixes de X_k en Nhwc16 ; nulle
    // pour un bloc dont la tête lit les plans (la colle de steps sert alors).
    std::vector<std::unique_ptr<Recording>> times_glues;
    void retire(RetiredRecordings& retired) {
      for (auto& step : steps) retired.retire(std::move(step));
      retired.retire(std::move(times));
      for (auto& step : times_glues) retired.retire(std::move(step));
    }
  };
  std::expected<Glue*, Refusal> glue_for(std::span<const BufferView, 4> io, bool motion);
  // Le bloc k : sa colle (k ≥ 1), la partie fixe de sa tête (hors D6), puis sa suite.
  std::expected<void, Refusal> enqueue_block(BackendQueue& queue, const Glue& glue, int k, bool times_only);
  BufferView scratch(std::size_t offset, std::int64_t elements) const;
  // L'entrée de la partie fixe de la tête du bloc k, celle de sa suite (en Nhwc16 ou dans les plans de X_k).
  BufferView fixed_view(int k) const;
  BufferView time_view(int k) const;

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  std::vector<std::unique_ptr<VulkanEngine>> pieces_;
  kernels::DrbaFusedPlan plan_;
  int height_ = 0;
  int width_ = 0;
  kernels::DrbaFusedLayout layout_;
  std::optional<Buffer> scratch_;
  // X_k (k ≥ 1) en Nhwc16, canaux fixes (48 par pixel) et suivants (64), écrits par la colle du bloc k et lus
  // sans copie par les deux parties de sa tête, quand leur construction a pris leur entrée ainsi
  // (net/build.h, nhwc_input).
  std::array<std::optional<Buffer>, kernels::kDrbaFusedBlocks> x_fixed_;
  std::array<std::optional<Buffer>, kernels::kDrbaFusedBlocks> x_time_;
  // La sortie de la partie fixe de la tête du bloc k, gardée d'un instant à l'autre de la paire.
  std::array<std::optional<Buffer>, kernels::kDrbaFusedBlocks> head_;
  std::vector<std::string> inputs_{"pair01", "pair12"};
  std::vector<std::string> outputs_{"out"};
  static constexpr std::size_t kMaxGlues = 16;
  RecordingSets<Glue> glues_;
  RetiredRecordings retired_;
  bool times_only_next_ = false;
  std::optional<std::array<BufferView, 2>> last_inputs_;  // ceux de l'appel précédent, mené jusqu'au bout
};

}  // namespace kirari::gpu::vk
