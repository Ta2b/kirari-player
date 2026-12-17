// RIFE fusionné sur le backend Vulkan (kernels/spec/rife_fused.h) : les six petits réseaux du découpage
// (l'encodeur et les blocs, des convolutions à basse résolution, chacun un NetEngine) reliés par les noyaux
// de colle GLSL (kernels/glsl/rife_fused_*.comp, portage des noyaux du backend CUDA). L'interface
// est celle du RIFE entier : une entrée 1 × 11 × H × W (rife_input) et une sortie 1 × 3 × H × W, ou, pour la
// variante mouvement, le flot 1 × 4 × H × W et le masque 1 × 1 × H × W. Les tampons intermédiaires (encodage,
// X_k et Y_k) vivent dans un tampon du moteur, rangé par rife_fused_layout. Ce qui travaille en pleine
// résolution ne passe plus par les opérateurs du graphe un à un (Resize, Split, Mul, Add, GridSample,
// Concat…) : trois noyaux par paire au lieu d'une vingtaine de dispatchs. L'encodeur prend une image à la
// fois : l'encodage de la paire, gardé dans le tampon du moteur, sert encore à un autre instant de la même
// paire (next_times_only), et celui de B devient celui de A à la paire suivante (next_pair_follows).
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
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk {

// La clé d'un Artifact de ce moteur : «
// rife-fused-vk:<h>x<w>:<image|motion|image-cubic>:<d0,d1…>:<fin|fin-fondue>:<artefact0>|<artefact1>… », les
// artefacts des morceaux (chemins complets) dans l'ordre encodeur, blocs 0 à N-1.
struct RifeFusedKey {
  int height = 0;
  int width = 0;
  bool motion = false;
  kernels::RifeWarp warp = kernels::RifeWarp::Bilinear;  // le warp de l'image (sortie « image-cubic »)
  kernels::RifeFusedPlan plan;
  std::vector<std::string> artifacts;
  bool fused_tail =
      false;  // le dernier morceau s'arrête à F, la fin calcule sa ConvTranspose (sans matrices)
  // Les blocs par matrices (avec la fin par matrices) : les morceaux des blocs 0 à N-2 s'arrêtent aussi à F
  // (Nhwc16), leur ConvTranspose finale faite à part (rife_fused_project_matrix), et la tête de
  // l'avant-dernier bloc, réduit de 2, se calcule dans sa colle (rife_glue_conv_block) ; « fin-matrices »
  // dans la clé.
  bool matrix_blocks = false;
  friend bool operator==(const RifeFusedKey&, const RifeFusedKey&) = default;
};
std::string rife_fused_artifact_key(const RifeFusedKey& key);
// Rien si la clé est celle d'un autre moteur ou illisible.
std::optional<RifeFusedKey> rife_fused_artifact_key_parse(std::string_view text);

// Les sources du warp que lit la colle des blocs 1 à N-1, rangées par pixel (rife_fused_pack.comp) : les 3
// plans de chaque image de l'entrée et ses 4 plans d'encodage (2 × h × w mots de 16 octets).
Done record_rife_fused_pack_sources(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                    const BufferView& input, const BufferView& encode,
                                    const BufferView& sources);
// Les sorties Y_0 à Y_{N-2}, que lisent les colles, écrites par leur morceau rangées par phase
// (net/head_split.h, output_by_phase, groupes de kRifeYPhaseGroup) : pour le pixel (y, x) de Y, au pixel
// (y >> 1, x >> 1) de F, la phase spatiale 2 (y & 1) + (x & 1), puis pour chaque phase p du DepthToSpace
// (CRD, 2) que lit la colle ses 13 canaux 4 c + p, complétés à 16. 64 valeurs FP16 par pixel de Y.
constexpr int kRifeYPhaseGroup = 16;
constexpr std::int64_t kRifeYHalves = std::int64_t{4} * kRifeYPhaseGroup;

// Les trois noyaux de colle, enregistrés tels quels (le moteur ; les tests contre kernels/ref/rife_fused.h).
// Tenseurs FP16 aux formes du découpage : entrée 11 plans, encodage 8 plans, X_k, Y_k (y : Y_0 à Y_{k-1}).
// first : l'image (3 plans), ou le flot (4 plans) avec mask (1 plan) si motion. hwc : X_k rangé en Nhwc16
// (kernels::rife_fused_nhwc16_pitch), sinon en plans.
Done record_rife_fused_entry(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                             int height, int width, const BufferView& input, const BufferView& encode,
                             const BufferView& x0, bool hwc = false);
// La colle lit l'instant dans input, les sources du warp rangées (record_rife_fused_pack_sources) et les Y_0
// à Y_{k-1} rangés par phase (kRifeYHalves).
Done record_rife_fused_glue(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                            int height, int width, int k, const BufferView& input, const BufferView& sources,
                            const BufferView& xk, std::span<const BufferView> y, bool hwc = false);
// warp : celui de l'image (ignoré si motion). flow_only : x_last ne tient que le flot accumulé, quatre
// valeurs par pixel (record_rife_fused_glue_conv).
Done record_rife_fused_finish(PipelineCache& pipelines, Recorder& recorder,
                              const kernels::RifeFusedPlan& plan, int height, int width, bool motion,
                              const BufferView& input, const BufferView& x_last, const BufferView& y_last,
                              const BufferView& first, const BufferView& mask,
                              kernels::RifeWarp warp = kernels::RifeWarp::Bilinear, bool hwc = false,
                              bool flow_only = false);

// Le bloc dont la colle calcule aussi la première Conv (rife_fused_glue_conv.comp), sans écrire X_k : le
// dernier, en pleine résolution (134 Mo de X en 1920 × 1088). Son morceau est construit sans sa tête
// (net/build.h, head_dropped). L'avant-dernier, à moitié (33 Mo), seulement par matrices (matrix_blocks,
// RifeFusedKey) : quatre invocations par point de X, une par point que moyenne son Resize d'entrée. En FMA,
// et par matrices quand un fil enchaînait les quatre points, il y perdait (docs/engines.md).
constexpr bool rife_glue_conv_block(const kernels::RifeFusedPlan& plan, int k, bool matrix_blocks = false) {
  const int last = plan.blocks - 1;
  if (k < 1 || k > last) return false;
  const int d = plan.reduce[static_cast<std::size_t>(k)];
  return (k == last && d == 1) || (matrix_blocks && k == last - 1 && d == 2);
}
// Les canaux de Y du dernier bloc que lit la fin : flot et masque, aux quatre phases du DepthToSpace (canaux
// 4c + p de c = 0 à 4). La fin les calcule elle-même, depuis F (rife_fused_finish_conv.comp) : le morceau du
// dernier bloc est construit sans sa ConvTranspose finale (net/build.h, tail_dropped).
constexpr int kRifeLastYChannels = 4 * (kernels::kFusedFlowChannels + 1);

// Les poids d'une tête, rangés pour rife_fused_glue_conv.comp (28 canaux d'entrée, sorties multiples de 8).
// Refus : ShapeInvalid.
std::expected<std::vector<float>, Refusal> rife_glue_conv_params(const net::ConvHead& head);
// Les poids de la queue (ses kRifeLastYChannels sorties), rangés pour rife_fused_finish_conv.comp : par
// classe de point (y & 3, x & 3) et prise. Refus : ShapeInvalid.
std::expected<std::vector<float>, Refusal> rife_fused_tail_params(const net::ConvTail& tail);
// Des poids rangés pour un noyau par matrices coopératives : B en float16 (bits), et les biais en float,
// répétés sur 16 lignes (le départ des sommes), suivis des constantes du noyau.
struct RifeMatrixWeights {
  std::vector<std::uint16_t> weights;
  std::vector<float> bias;
};
// Un tampon de l'appareil : les poids, puis les biais à bias_offset (aligné). Refus : ceux de l'allocation
// et de l'envoi.
std::expected<Buffer, Refusal> upload_matrix(VkContext& context, MemoryAllocator& memory,
                                             const RifeMatrixWeights& matrix, VkDeviceSize& bias_offset);
// Les poids de la queue rangés pour rife_fused_finish_matrix.comp : B de chaque phase de Y et de chaque
// prise, [phase][prise][canal de F, complété au multiple de 16][32 canaux de Y, les kRifeLastYChannels
// premiers non nuls], et les biais des 32 canaux. Refus : ShapeInvalid.
std::expected<RifeMatrixWeights, Refusal> rife_fused_tail_matrix(const net::ConvTail& tail);
// Les poids de la queue d'un bloc que lit une colle, rangés pour rife_fused_project_matrix.comp : B de chaque
// phase spatiale et de chaque prise, [phase][prise][canal de F, complété au multiple de 16][64 colonnes : p ·
// 16
// + c porte le canal 4c + p de Y, nulle pour c ≥ 13], et les biais des 64 colonnes. Refus : ShapeInvalid.
std::expected<RifeMatrixWeights, Refusal> rife_fused_phase_tail_matrix(const net::ConvTail& tail);
// La ConvTranspose finale d'un bloc par phases et matrices (rife_fused_project_matrix.comp), sous-groupes de
// subgroup_size (rife_fused_finish_matrix_subgroup) : feature, F de f_height × f_width points en Nhwc16
// (channels canaux) ; y, Y rangé par phase (kRifeYHalves) ; weights et bias, rife_fused_phase_tail_matrix.
Done record_rife_fused_project_matrix(PipelineCache& pipelines, Recorder& recorder, int f_height, int f_width,
                                      int channels, const BufferView& feature, const BufferView& y,
                                      const BufferView& weights, const BufferView& bias,
                                      std::uint32_t subgroup_size);
// Les poids d'une tête 3 × 3 rangés pour une colle par matrices : B de chaque prise, [prise ky·3 + kx][canal
// d'entrée, complété à padded_in de poids nuls][sortie], puis les biais répétés sur 16 lignes et la pente
// négative (un vec4). La forme se contrôle chez l'appelant (rife_glue_conv_matrix, drba_glue_conv_matrix).
RifeMatrixWeights glue_conv_matrix(const net::ConvHead& head, std::size_t padded_in);
// Ceux d'une tête de RIFE pour rife_fused_glue_conv_matrix.comp : les 28 canaux de X complétés à 32.
// Refus : ShapeInvalid.
std::expected<RifeMatrixWeights, Refusal> rife_glue_conv_matrix(const net::ConvHead& head);
// La taille de sous-groupe exigée de rife_fused_finish_matrix.comp sur target : 32 si l'appareil permet de
// l'exiger ; 0, la fin par matrices n'y va pas (ses sommes tiennent quatre sous-groupes par groupe).
std::uint32_t rife_fused_finish_matrix_subgroup(const net::Target& target);
// La même fin fondue par matrices coopératives (rife_fused_finish_matrix.comp), sous-groupes de subgroup_size
// (rife_fused_finish_matrix_subgroup) : weights et bias, rife_fused_tail_matrix. feature_hwc : F rangé en
// Nhwc16 (kernels::rife_fused_nhwc16_pitch), sinon en plans.
Done record_rife_fused_finish_matrix(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                     bool motion, const BufferView& input, const BufferView& x_last,
                                     const BufferView& feature, const BufferView& weights,
                                     const BufferView& bias, int in_channels, const BufferView& first,
                                     const BufferView& mask, kernels::RifeWarp warp, bool hwc, bool flow_only,
                                     std::uint32_t subgroup_size, bool feature_hwc = false);
// La ConvTranspose finale du dernier bloc et la fin, fondues : feature, F (in_channels plans à h/4 × w/4) ;
// x_last, first, mask et warp comme pour record_rife_fused_finish.
Done record_rife_fused_finish_conv(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                   bool motion, const BufferView& input, const BufferView& x_last,
                                   const BufferView& feature, const BufferView& params, int in_channels,
                                   const BufferView& first, const BufferView& mask, kernels::RifeWarp warp,
                                   bool hwc, bool flow_only);

// La colle et la première Conv du bloc k : head, sa sortie en Nhwc16 (COUT × h/2 × w/2) ; flow, le flot
// accumulé de chaque pixel (4 valeurs, pleine résolution).
Done record_rife_fused_glue_conv(PipelineCache& pipelines, Recorder& recorder,
                                 const kernels::RifeFusedPlan& plan, int height, int width, int k,
                                 const BufferView& input, const BufferView& sources,
                                 std::span<const BufferView> y, const BufferView& params, int out_channels,
                                 const BufferView& head, const BufferView& flow);
// La même par matrices coopératives (rife_fused_glue_conv_matrix.comp), sous-groupes de subgroup_size
// (rife_fused_finish_matrix_subgroup) : weights et bias, rife_glue_conv_matrix.
Done record_rife_fused_glue_conv_matrix(PipelineCache& pipelines, Recorder& recorder,
                                        const kernels::RifeFusedPlan& plan, int height, int width, int k,
                                        const BufferView& input, const BufferView& sources,
                                        std::span<const BufferView> y, const BufferView& weights,
                                        const BufferView& bias, int out_channels, const BufferView& head,
                                        const BufferView& flow, std::uint32_t subgroup_size);

class RifeFusedEngine final : public Engine {
 public:
  // Les morceaux chargés (encodeur, puis un par bloc) : vérifie leurs entrées et sorties contre le
  // découpage et alloue les tampons intermédiaires. heads : la tête de chaque bloc rife_glue_conv_block, dans
  // l'ordre, lue dans son ONNX (son morceau en est privé) ; tail, la ConvTranspose finale du dernier bloc, de
  // même. matrix_subgroup : non nul, la tête du dernier bloc et la fin se calculent par matrices
  // coopératives, sous-groupes de cette taille (record_rife_fused_glue_conv_matrix,
  // record_rife_fused_finish_matrix). block_tails : la ConvTranspose finale des blocs 0 à N-2, dans l'ordre,
  // quand leurs morceaux s'arrêtent à F (RifeFusedKey::matrix_blocks, avec matrix_subgroup), vide sinon.
  // Refus : InputMismatch (morceau de forme inattendue), ShapeInvalid, ceux de l'allocation.
  static std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const RifeFusedKey& key,
      std::vector<std::unique_ptr<VulkanEngine>> pieces, std::span<const net::ConvHead> heads,
      const std::optional<net::ConvTail>& tail, std::uint32_t matrix_subgroup = 0,
      std::span<const net::ConvTail> block_tails = {});
  ~RifeFusedEngine() override;
  RifeFusedEngine(const RifeFusedEngine&) = delete;
  RifeFusedEngine& operator=(const RifeFusedEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  bool motion() const { return motion_; }
  // Le prochain enqueue reprend la même entrée, seul l'instant a changé : l'encodeur est sauté.
  void next_times_only() override { hint_ = Hint::TimesOnly; }
  // Le prochain enqueue prend pour A la B de l'appel précédent : son encodage est copié à la place de A,
  // seule la nouvelle B passe dans l'encodeur.
  void next_pair_follows() override { hint_ = Hint::Follows; }
  // L'annonce oubliée : le backend a refusé l'appel avant d'enfiler la chaîne.
  void drop_hint() { hint_ = Hint::None; }
  int height() const { return height_; }
  int width() const { return width_; }
  // Les passes de l'encodeur depuis la création, une image chacune (tests : deux par paire à froid, une quand
  // la paire suit, aucune pour un autre instant).
  std::uint64_t encodes() const { return encodes_; }

  // Soumet la chaîne sur queue, dans l'ordre : encodeur, entrée du bloc 0, bloc 0, colle, bloc 1… puis la
  // fin. Les enregistrements de la colle sont faits au premier passage de ces tenseurs, puis rejoués.
  // Refus : InputMismatch (tenseur de type ou de forme inattendus), ceux des enregistrements et de la file.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs);

 private:
  RifeFusedEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines)
      : context_(context), memory_(memory), pipelines_(pipelines), glues_(context.destroyed(), kMaxGlues) {}
  // Les enregistrements de colle pour ces vues : entrée du bloc 0, colle des blocs 1 à N-1, fin.
  struct Glue {
    std::array<BufferView, 3> io{};  // entrée, sortie (image ou flot), masque
    std::vector<std::unique_ptr<Recording>> steps;
    std::unique_ptr<Recording> pack;  // les sources du warp rangées, après chaque encodage
    void retire(RetiredRecordings& retired) {
      for (auto& step : steps) retired.retire(std::move(step));
      retired.retire(std::move(pack));
    }
  };
  // Les morceaux des blocs contre le découpage (create) ; les têtes prises au passage.
  Done expect_blocks(const RifeFusedKey& key, std::span<const std::unique_ptr<VulkanEngine>> pieces,
                     std::span<const net::ConvHead> heads, const std::optional<net::ConvTail>& tail,
                     std::span<const net::ConvTail> block_tails);
  // Les blocs, chacun après sa colle (glue) ; la queue d'un bloc à part après son morceau.
  Done submit_blocks(BackendQueue& queue, const Glue& glue);
  std::expected<Glue*, Refusal> glue_for(const BufferView& input, std::span<const BufferView> outputs);
  std::expected<std::unique_ptr<Recording>, Refusal> record_entry(const BufferView& input);
  std::expected<std::unique_ptr<Recording>, Refusal> record_glue(const BufferView& input, int k);
  std::expected<std::unique_ptr<Recording>, Refusal> record_finish(const BufferView& input,
                                                                   std::span<const BufferView> outputs);
  BufferView scratch(std::size_t offset, std::int64_t elements) const;
  // L'encodage de B copié à la place de celui de A, enregistré une fois.
  std::expected<Recording*, Refusal> shift_encoding();
  enum class Hint : std::uint8_t { None, TimesOnly, Follows };
  // L'encodage de la paire de input selon l'annonce et ce que le dernier appel mené au bout a encodé
  // (encoded_from, son entrée) : rien, B seule, ou A et B.
  // Vrai si l'encodage a changé (les sources du warp sont à ranger de nouveau).
  std::expected<bool, Refusal> encode_pair(BackendQueue& queue, const BufferView& input, Hint hint,
                                           const std::optional<BufferView>& encoded_from);
  static Done submit_net(BackendQueue& queue, VulkanEngine& piece, const BufferView& in,
                         const BufferView& out);

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  std::vector<std::unique_ptr<VulkanEngine>> pieces_;
  kernels::RifeFusedPlan plan_;
  int height_ = 0;
  int width_ = 0;
  bool motion_ = false;
  kernels::RifeWarp warp_ = kernels::RifeWarp::Bilinear;
  Hint hint_ = Hint::None;
  // L'entrée du dernier appel mené au bout, dont l'encodage est dans le tampon du moteur ; nul sinon.
  std::optional<BufferView> encoded_from_;
  std::uint64_t encodes_ = 0;  // passes de l'encodeur, une image chacune
  kernels::RifeFusedLayout layout_;
  // X_k lu en Nhwc16 par la tête du bloc k (la construction l'a pris, net/build.h, nhwc_input).
  std::array<bool, kernels::kFusedMaxBlocks> x_hwc_{};
  std::int64_t x_elements(int k) const;
  // Le bloc rife_glue_conv_block : poids de la tête et ses canaux de sortie ; son flot accumulé, rangé dans
  // la zone de X après la sortie de la tête. Par matrices (matrix_subgroup_), les poids float16 puis les
  // biais à head_bias_offset_.
  std::array<std::optional<Buffer>, kernels::kFusedMaxBlocks> head_params_;
  std::array<int, kernels::kFusedMaxBlocks> head_channels_{};
  std::array<VkDeviceSize, kernels::kFusedMaxBlocks> head_bias_offset_{};
  std::size_t flow_offset() const;
  // Les poids de la tête du bloc k rangés pour la colle fondue, sur l'appareil.
  Done take_head(int k, const net::ConvHead& head);
  Done take_tail(const net::ConvTail& tail);
  // La sortie du morceau du dernier bloc, dans la zone de Y : F (tail_channels_ plans à h/4 × w/4) quand la
  // fin calcule la ConvTranspose finale, sinon Y réduit à kRifeLastYChannels.
  std::int64_t last_net_elements() const {
    if (tail_params_) {
      const int channels = feature_hwc_ ? kernels::rife_fused_nhwc16_pitch(tail_channels_) : tail_channels_;
      return std::int64_t{channels} * (height_ / 4) * (width_ / 4);
    }
    kernels::FusedDims y = kernels::rife_fused_y(plan_, plan_.blocks - 1, height_, width_);
    y.channels = kRifeLastYChannels;
    return y.elements();
  }
  std::optional<Buffer> tail_params_;
  int tail_channels_ = 0;     // canaux de F, l'entrée de la queue
  bool feature_hwc_ = false;  // F écrit en Nhwc16 par le morceau du dernier bloc (net/build.h, nhwc_output)
  // Fin par matrices (record_rife_fused_finish_matrix) : la taille des sous-groupes, et dans tail_params_ les
  // poids float16, puis les biais à tail_bias_offset_ ; 0, la fin en FMA.
  std::uint32_t matrix_subgroup_ = 0;
  VkDeviceSize tail_bias_offset_ = 0;
  Done record_tail_finish(Recorder& recorder, const Buffer& tail, const BufferView& input,
                          const BufferView& x_last, std::span<const BufferView> outputs, bool flow_only);
  Done record_head(Recorder& recorder, const Buffer& params, const BufferView& input, int k,
                   std::span<const BufferView> y, const BufferView& flow);
  // Les dispositions des morceaux : X_k lu en Nhwc16, F écrit en Nhwc16 (tail : la fin calcule la queue ;
  // block_tails : celle des blocs 0 à N-2 aussi, à part). Refus : InputMismatch, F en Nhwc16 sans la fin par
  // matrices, F d'un bloc 0 à N-2 hors de Nhwc16 avec block_tails.
  Done read_layouts(bool tail, bool block_tails);
  // Les sources du warp rangées (packed_), après les têtes ; refus si le flot du dernier bloc ne tient pas
  // dans la zone de son X.
  Done allocate_packed();
  // Les queues des blocs 0 à N-2 par matrices (block_tails) : poids float16 puis biais à block_tail_bias_,
  // canaux de F ; F de chaque bloc dans feature_ (un tampon pour tous, ils se suivent dans la file).
  std::array<std::optional<Buffer>, kernels::kFusedMaxBlocks> block_tail_params_;
  std::array<VkDeviceSize, kernels::kFusedMaxBlocks> block_tail_bias_{};
  std::array<int, kernels::kFusedMaxBlocks> block_tail_channels_{};
  std::optional<Buffer> feature_;
  Done take_block_tails(std::span<const net::ConvTail> tails);
  BufferView feature_view(int k) const;
  // La queue de chaque bloc 0 à N-2 (block_tails), enregistrée une fois, après scratch_.
  Done record_projections();
  std::optional<Buffer> scratch_;
  std::optional<Buffer> packed_;
  BufferView sources_view() const;
  // Y_k (k < N-1), rangé par phase par son morceau (kRifeYHalves) ; Y_{N-1} ne sert qu'à la fin, lu en plans.
  BufferView y_view(int k) const;
  std::vector<std::string> inputs_{"input"};
  std::vector<std::string> outputs_;
  static constexpr std::size_t kMaxGlues = 16;
  RecordingSets<Glue> glues_;
  RetiredRecordings retired_;
  // Détruites avant les tampons qu'elles lient (chacune attend sa fin).
  std::array<std::unique_ptr<Recording>, kernels::kFusedMaxBlocks> projections_;
  std::unique_ptr<Recording> shift_;  // détruit le premier : il attend sa fin avant que le tampon parte
};

}  // namespace kirari::gpu::vk
