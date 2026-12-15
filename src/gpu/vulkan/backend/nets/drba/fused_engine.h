// DistilDRBA fusionné sur le backend Vulkan (kernels/spec/drba_fused.h, D7 de l'audit) : les quatre petits
// réseaux du découpage (l'encodeur en lot de trois images, et les blocs 0 à 2, chacun un NetEngine) reliés
// par les noyaux de colle GLSL (kernels/glsl/drba_fused_*.comp, portage des noyaux du backend CUDA). La tête
// de chaque bloc est coupée (net/head_split.h) : sa partie fixe, sur les canaux des images et encodages,
// est un NetEngine à part, joué une fois par paire.
// Sur une carte à matrices coopératives, la première Conv du bloc 2 est faite par la colle sur X_2 calculé à
// la volée (drba_fused_glue_conv_matrix.comp, le chemin chaud du moteur CUDA) : le morceau du bloc 2 part de
// sa sortie, sans partie fixe à part ; les sommes des canaux fixes sont gardées en float d'un instant à
// l'autre. Sa ConvTranspose finale y est faite à part par phases (drba_fused_project_matrix.comp, la
// projection du moteur CUDA) : le morceau s'arrête à son entrée, F, écrite en Nhwc16. L'interface est celle
// du moteur DistilDRBA entier : deux entrées « pair01 » et « pair12 » de 1 × 7 × H × W et une sortie de 1 × 3
// × H × W ; ou, variante mouvement, deux sorties : le flot 1 × 4 et le masque 1 × 1 du warp final. Les
// tampons intermédiaires (X_k, Y_k) vivent dans un tampon du moteur (drba_fused_layout).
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
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::vk {

// La clé d'un Artifact de ce moteur : « drba-fused-vk:<h>x<w>:<t>:<tête>:<artefact0>|<artefact1>… », les
// artefacts des morceaux (chemins complets) dans l'ordre encodeur, blocs 0 à 2 sans la partie fixe de leur
// tête, puis ces parties fixes ; <tête> vaut « colle-conv » quand la colle fait la tête du bloc 2 (pas de
// partie fixe pour lui) et la projection sa queue, « parties » sinon.
struct DrbaFusedKey {
  int height = 0;
  int width = 0;
  kernels::DrbaFusedPlan plan;
  std::vector<std::string> artifacts;
  bool glue_conv = false;
  friend bool operator==(const DrbaFusedKey&, const DrbaFusedKey&) = default;
};
std::string drba_fused_artifact_key(const DrbaFusedKey& key);
// Rien si la clé est celle d'un autre moteur ou illisible.
std::optional<DrbaFusedKey> drba_fused_artifact_key_parse(std::string_view text);

// La colle du bloc k (drba_fused_glue.comp) sur X_k de height × width : hwc, X_k écrit en Nhwc16 dans
// x_fixed et x_time (sinon ses plans 57 à 108 dans x) ; skip_static, sans les canaux fixes (D6).
Done record_drba_fused_glue(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                            int full_height, int full_width, bool hwc, bool skip_static, const BufferView& y,
                            const BufferView& pair01, const BufferView& x, const BufferView& x_fixed,
                            const BufferView& x_time);
// Les poids de la tête du bloc 2 rangés pour drba_fused_glue_conv_matrix.comp : B de chaque prise, [prise
// ky·3 + kx][canal de X_2, 109 complétés à 112 de poids nuls][48 sorties], puis les biais répétés sur 16
// lignes et la pente négative (un vec4). Refus : ShapeInvalid.
std::expected<RifeMatrixWeights, Refusal> drba_glue_conv_matrix(const net::ConvHead& head);
// La tête du bloc 2 faite par la colle (drba_fused_glue_conv_matrix.comp) sur X_2 de height × width,
// sous-groupes de subgroup_size (rife_fused_finish_matrix_subgroup) : cold, les sommes des canaux fixes
// calculées et écrites dans cache (sinon relues) ; head, sa sortie en Nhwc16.
Done record_drba_fused_glue_conv_matrix(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                        int full_height, int full_width, bool cold, const BufferView& y,
                                        const BufferView& pair01, const BufferView& x,
                                        const BufferView& cache, const BufferView& head,
                                        const BufferView& weights, const BufferView& bias,
                                        std::uint32_t subgroup_size);
// La ConvTranspose finale du bloc 2 par matrices (drba_fused_project_matrix.comp) sur F de f_height × f_width
// en Nhwc16 (channels canaux, multiple de 16) : les kDrbaFusedReadChannels premiers plans de y, de 2 f_height
// × 2 f_width ; weights et bias, rife_fused_tail_matrix ; sous-groupes de subgroup_size
// (rife_fused_finish_matrix_subgroup).
Done record_drba_fused_project_matrix(PipelineCache& pipelines, Recorder& recorder, int f_height, int f_width,
                                      int channels, const BufferView& feature, const BufferView& y,
                                      const BufferView& weights, const BufferView& bias,
                                      std::uint32_t subgroup_size);
// Colonnes du cache des sommes fixes : celles de la sortie de la tête, arrondies à 16.
constexpr int drba_glue_conv_cache_width(int out_width) {
  return (out_width + 15) / 16 * 16;
}

class DrbaFusedEngine final : public Engine {
 public:
  // Les morceaux chargés (encodeur, puis un par bloc) : vérifie leurs entrées et sorties contre le
  // découpage et alloue les tampons intermédiaires. key.glue_conv : head et tail, la tête et la queue du bloc
  // 2 (lues dans son ONNX), et subgroup, la taille de sous-groupe de la colle et de la projection par
  // matrices. Refus : InputMismatch, ShapeInvalid (tête, queue), ceux de l'allocation.
  static std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DrbaFusedKey& key,
      std::vector<std::unique_ptr<VulkanEngine>> pieces, const std::optional<net::ConvHead>& head = {},
      const std::optional<net::ConvTail>& tail = {}, std::uint32_t subgroup = 0);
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
  // key.glue_conv : les poids de la tête du bloc 2, le cache des sommes fixes et la sortie de la tête ; ceux
  // de sa queue, et F.
  Done take_glue_conv(const net::ConvHead& head, std::uint32_t subgroup);
  Done take_projection(const net::ConvTail& tail);
  // La queue du bloc 2 (glue_conv_) : Y_2 depuis F.
  Done record_projection(Recorder& recorder, const BufferView& y) const;
  // La fin sur Y_2 (y), précédée de la projection avec glue_conv_ ; io, comme Glue::io.
  Done record_finish(Recorder& recorder, std::span<const BufferView, 4> io, const BufferView& y,
                     bool motion) const;
  // La colle qui fait la tête du bloc 2 (glue_conv_) : cold, les sommes des canaux fixes calculées.
  Done record_glue_conv(Recorder& recorder, bool cold, const BufferView& y, const BufferView& pair01,
                        const BufferView& x) const;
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
  // La tête du bloc 2 faite par la colle (glue_conv_) : poids et biais (ceux-ci à conv_bias_offset_), les
  // sommes des canaux fixes en float, gardées d'un instant à l'autre, et la sortie de la tête (48 canaux en
  // Nhwc16), l'entrée du morceau du bloc 2.
  bool glue_conv_ = false;
  std::uint32_t subgroup_ = 0;
  std::optional<Buffer> conv_params_;
  VkDeviceSize conv_bias_offset_ = 0;
  std::optional<Buffer> conv_cache_;
  std::optional<Buffer> conv_out_;
  // Sa queue faite par la projection : poids et biais (ceux-ci à project_bias_offset_), et F, la sortie du
  // morceau du bloc 2 en Nhwc16, qu'elle lit.
  std::optional<Buffer> project_params_;
  VkDeviceSize project_bias_offset_ = 0;
  std::optional<Buffer> feature_;
  int feature_channels_ = 0;
  std::vector<std::string> inputs_{"pair01", "pair12"};
  std::vector<std::string> outputs_{"out"};
  static constexpr std::size_t kMaxGlues = 16;
  RecordingSets<Glue> glues_;
  RetiredRecordings retired_;
  bool times_only_next_ = false;
  std::optional<std::array<BufferView, 2>> last_inputs_;  // ceux de l'appel précédent, mené jusqu'au bout
};

}  // namespace kirari::gpu::vk
