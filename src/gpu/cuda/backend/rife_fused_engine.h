// RIFE fusionné vu comme gpu::Engine (kernels/spec/rife_fused.h) : six petits moteurs TensorRT (l'encodeur et
// les blocs, des convolutions à basse résolution) reliés par les noyaux CUDA de rife_fused_kernels.h, le tout
// enfilé sur le flux du backend et capturé dans un seul graphe CUDA. L'interface est celle du moteur RIFE
// entier : une entrée 1 × 11 × H × W (rife_input) et une sortie 1 × 3 × H × W, ou, pour la variante
// mouvement, le flot 1 × 4 × H × W et le masque 1 × 1 × H × W. Les tampons intermédiaires vivent dans la zone
// partagée de la voie (SharedActivations), au-dessus des activations de tous les moteurs entiers qui la
// partagent (C03-01 : la zone grandit de leur taille quand SPAN y a les plus grandes activations).
// L'encodeur prend une image à la fois : l'encodage d'une paire se garde d'un appel à l'autre, entier pour un
// autre instant de la même paire (next_times_only), celui de B pour A à la paire suivante
// (next_pair_follows), tant qu'aucun autre moteur n'a écrit sur ces tampons : un SPAN qui passe entre deux
// appels sur la même voie n'écrit que sous eux.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gpu/backend.h"
#include "gpu/cuda/backend/fused_captured_graphs.h"
#include "gpu/cuda/backend/fused_graphs.h"
#include "gpu/cuda/backend/fused_keys.h"
#include "gpu/cuda/backend/rife_native_net.h"
#include "gpu/cuda/backend/rife_native_verdict.h"
#include "gpu/cuda/backend/trt_engine.h"
#include "kernels/spec/rife_fused.h"
#include "kernels/spec/warp.h"

namespace nvinfer1 {
class IRuntime;
}

namespace kirari::gpu::cuda {

class RifeFusedEngine final : public Engine {
 public:
  // Charge les 1 + blocs moteurs (chacun leurs activations dans shared), vérifie leurs formes, prend la place
  // des tampons intermédiaires dans shared et fait passer quatre fois une image de zéros par toute la chaîne
  // (un calcul direct, warm, capture/lancement, rejeu si admis) : un noyau ou un moteur qui ne tourne pas sur
  // cet appareil se voit ici, au chargement, pas en pleine lecture. Refus : un moteur illisible ou de forme
  // inattendue, mémoire, erreur CUDA de l'essai.
  static std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> load(
      nvinfer1::IRuntime& runtime, const std::filesystem::path& cache_dir, const RifeFusedKey& key,
      const std::shared_ptr<SharedActivations>& shared, bool partitioned = false);
  ~RifeFusedEngine() override;
  RifeFusedEngine(const RifeFusedEngine&) = delete;
  RifeFusedEngine& operator=(const RifeFusedEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  Shape input_shape() const { return {.dims = {1, kernels::kFusedInputPlanes, height_, width_}}; }
  bool motion() const { return motion_; }

  // Enfile la chaîne sur stream (arena : la zone de la voie de stream). Après direct utile et warm
  // terminé, capture les contextes dédiés ; les prochains hits rejouent le graphe sans reconfiguration.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

  // Le prochain enqueue reprend la même entrée, seul l'instant a changé : l'encodeur est sauté.
  void next_times_only() override { hint_ = Hint::TimesOnly; }
  // Le prochain enqueue prend pour A la B de l'appel précédent : son encodage passe à la place de A, seule la
  // nouvelle B est encodée.
  void next_pair_follows() override { hint_ = Hint::Follows; }
  // P6.15 : le prochain enqueue reprend les Y des blocs grossiers (ceux à la réduction du premier) de l'appel
  // précédent, si cet appel est allé au bout et que ses tampons sont intacts (comme le backend Vulkan).
  bool next_warm() override {
    warm_next_ = warm_ready_ && warm_blocks_ > 0;
    return warm_next_;
  }
  // L'annonce oubliée : le backend a refusé l'appel avant d'enfiler la chaîne.
  void drop_hint() {
    hint_ = Hint::None;
    warm_next_ = false;
  }
  // La fenêtre de l'image source dans le tenseur rempli (kernels::rife_window), que le backend connaît par
  // rife_input : le warp final de la variante image n'en sort pas (C03-03). Hors du tenseur : le tenseur.
  void set_window(const kernels::Window& window);
  // Les appels menés jusqu'à l'encodeur depuis le chargement : les deux images encodées, B seule, aucune (les
  // tests de l'encodage gardé, C03-09).
  struct EncodeCounts {
    std::uint64_t both = 0;
    std::uint64_t second = 0;
    std::uint64_t none = 0;
  };
  EncodeCounts encode_counts() const {
    return {.both = encodes_[0], .second = encodes_[1], .none = encodes_[2]};
  }

  // --l2-keep (essai, éteint par défaut) : les deux emplacements de l'encodage gardé sont tenus en L2 le
  // temps de la chaîne (fenêtre d'accès persistante sur le flux, capturée dans les graphes avec les noyaux) ;
  // persisting : la part de L2 réservée (cudaLimitPersistingL2CacheSize), max_window : la fenêtre la plus
  // grande que l'appareil accepte. 0 : rien n'est posé. Les graphes la portent dans leur clé.
  void keep_in_l2(std::size_t persisting, std::size_t max_window) {
    l2_persisting_ = persisting;
    l2_max_window_ = max_window;
  }

  // --rife-native (docs/rife-natif.md) : chaque morceau (pieces : l'encodeur puis les blocs) passe aux
  // noyaux natifs ou reste au moteur TensorRT déjà chargé, au plus rapide d'après son temps seul, tant que la
  // sortie de la chaîne, sur une paire de test, tient min_db contre celle de TensorRT : sinon le morceau le
  // moins juste monte d'un cran (f16, f16 et tête f32, mixtes et tête f32, f32, TensorRT). Le mélange n'est
  // gardé que s'il bat TensorRT d'au moins 2 % sur une passe de lecture ×2 chronométrée. Rend les lignes du
  // journal (temps et dB de chaque morceau, profil des couches, verdict en dernier). Refus (la chaîne reste
  // alors à TensorRT, intacte) : blocs TensorRT en plans, erreur CUDA de l'essai (DeviceLost : contexte
  // perdu).
  // Le journal de l'essai, et son verdict à garder sur le disque (rife_native_verdict.h).
  struct NativeTrial {
    std::vector<std::string> lines;
    rife_verdict::Verdict verdict;
  };
  std::expected<NativeTrial, Refusal> try_native(const std::vector<RifeNativePiece>& pieces,
                                                 const std::shared_ptr<SharedActivations>& shared,
                                                 double min_db);
  // Le verdict gardé d'un essai précédent, à la place de l'essai : seuls les réseaux de son mélange sont
  // réglés, et la chaîne rejugée une fois contre TensorRT (rife_verdict::still_holds). held : le verdict est
  // repris (TensorRT garde tout s'il le disait) ; faux, la chaîne est rendue à TensorRT et l'appelant refait
  // l'essai. Refus : comme try_native.
  struct CachedTrial {
    bool held = false;
    std::vector<std::string> lines;
  };
  std::expected<CachedTrial, Refusal> try_cached(const std::vector<RifeNativePiece>& pieces,
                                                 const std::shared_ptr<SharedActivations>& shared,
                                                 const rife_verdict::Verdict& verdict);
  bool can_try_hybrid_encoder() const { return encode_body_ != nullptr && piece_net(0) == nullptr; }
  std::expected<std::string, Refusal> try_hybrid_encoder(const RifeNativeConv& tail,
                                                         const std::shared_ptr<SharedActivations>& shared);
  // Un morceau au moins passe par les noyaux natifs.
  bool native() const { return native_on_ || encode_hybrid_; }

  // Le mot du moteur pour le journal du backend (graphes coupés, registre plein), une fois ; vide sinon.
  std::string take_notice() { return graphs_.take_notice(); }
  void force_direct_graphs() { graphs_.force_direct(); }
  bool trial_clean() const { return !trial_failure_; }
  bool partitioned() const { return partitioned_; }
  const GraphCounters& block_graph_counters() const { return graphs_.counters(); }
  const GraphCounters& encoder_graph_counters() const { return encode_->graph_counters(); }

 private:
  RifeFusedEngine() = default;
  std::expected<void, Refusal> check_loaded(const std::shared_ptr<SharedActivations>& shared);
  // Ce que l'encodeur fait à cet appel : les deux images, B seule (l'encodage de B d'avant devient celui de A
  // en changeant d'emplacement), rien (l'encodage de l'appel précédent sert tel quel).
  enum class Encode : std::uint8_t { Both, Second, None };
  enum class Hint : std::uint8_t { None, TimesOnly, Follows };
  // Ce que la chaîne refait à cet appel : le travail de l'encodeur, l'emplacement de A, le premier bloc
  // calculé (0, ou warm_blocks_ à chaud).
  struct Pass {
    Encode encode = Encode::Both;
    unsigned a_slot = 0;
    int first_block = 0;
  };
  using Dispatch = FusedCapturedGraphs::Dispatch;
  std::expected<void, Refusal> run_trt_encoder(Dispatch& dispatch, cudaStream_t stream,
                                               const std::shared_ptr<SharedActivations>& arena,
                                               const Tensor& image, const Tensor& encoded, bool hwc4 = false);
  // La chaîne, lancée ou capturée selon l'appelant.
  std::expected<void, Refusal> run(Dispatch& dispatch, cudaStream_t stream,
                                   const std::shared_ptr<SharedActivations>& arena, const Tensor& input,
                                   std::span<const Tensor> outputs, const Pass& pass);
  // Un dispatch nul n'est permis que pour la voie partitionnée TensorRT pure, hors capture : l'encodeur
  // garde son registre ordinaire, indépendant des graphes des blocs. Aucun changement de tampon.
  std::expected<void, Refusal> run_encoders(Dispatch* dispatch, cudaStream_t stream,
                                            const std::shared_ptr<SharedActivations>& arena,
                                            const Tensor& input, const Pass& pass);
  std::expected<void, Refusal> run_blocks(Dispatch& dispatch, cudaStream_t stream,
                                          const std::shared_ptr<SharedActivations>& arena,
                                          const Tensor& input, std::span<const Tensor> outputs,
                                          const Pass& pass, bool finish_inside);
  // La colle du bloc block (1 et après), de in (l'entrée), des encodages aux décalages encode_a et encode_b
  // et des Y des blocs d'avant vers X_block. En natif, le dernier bloc n'écrit que son flot compact.
  FusedGlueParams glue_params(const void* in, int block, std::byte* base, std::size_t encode_a,
                              std::size_t encode_b, bool native = false) const;
  std::expected<void, Refusal> launch_glue(cudaStream_t stream, const void* in, int block, std::byte* base,
                                           std::size_t encode_a, std::size_t encode_b);
  // Le bloc b, de X_b vers Y_b, par net (natif) ou par TensorRT (net nul). Un réseau qui calcule l'entrée de
  // b à la volée (glues) la refait depuis la colle ; sa colle seule n'a alors pas à passer avant lui. finish
  // (le dernier bloc d'un réseau qui sait faire la fin, nul sinon) : la fin se fait dans sa dernière couche.
  std::expected<void, Refusal> run_block(Dispatch& dispatch, cudaStream_t stream,
                                         const std::shared_ptr<SharedActivations>& arena, const void* in,
                                         int b, std::byte* base, std::size_t encode_a, std::size_t encode_b,
                                         const RifeNativeNet* net, const FusedFinishParams* finish = nullptr);
  // Les encodages de A et de B pendant l'essai (run_piece) : trial_output encode les deux images, A au
  // premier emplacement, B au second. Vrai de la passe de référence à trial_times, dont les passes de lecture
  // laissent B aux deux emplacements : aucun morceau seul ne passe après.
  std::pair<std::size_t, std::size_t> trial_encodes() const {
    const std::size_t bytes =
        std::size_t{4} * static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_) * 2U;
    return {layout_.encode, layout_.encode + bytes};
  }
  // Un réseau natif de piece_net(b + 1) calcule-t-il l'entrée du bloc b à la volée ?
  bool glued(int b) const {
    const RifeNativeNet* net = piece_net(b + 1);
    return net != nullptr && net->glues(b);
  }
  std::expected<void, Refusal> enqueue_chain(cudaStream_t stream,
                                             const std::shared_ptr<SharedActivations>& arena,
                                             std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                             const Pass& pass);
  // Le travail de l'encodeur à cet appel, d'après l'encodage gardé (kept_) et l'indice de l'appelant.
  Encode choose_encode(const SharedActivations& arena, Hint hint, std::uintptr_t input) const;
  // L'encodage et les Y du dernier appel sont encore dans la zone : même zone, même place, aucun autre moteur
  // n'y a écrit depuis.
  bool kept_intact(const SharedActivations& arena) const;
  std::expected<void, Refusal> use_zone(const std::shared_ptr<SharedActivations>& zone);
  std::expected<std::int64_t, Refusal> load_blocks(nvinfer1::IRuntime& runtime,
                                                   const std::filesystem::path& cache_dir,
                                                   const RifeFusedKey& key,
                                                   const std::shared_ptr<SharedActivations>& shared);
  std::size_t scratch_offset_for(SharedActivations& zone);

  // L'essai de try_native : la chaîne sur la paire de test, sortie copiée vers l'hôte ; entièrement NaN si
  // le flot du dernier bloc, refait à la volée, garde un pixel non écrit.
  std::expected<std::vector<float>, Refusal> trial_output(cudaStream_t stream,
                                                          const std::shared_ptr<SharedActivations>& shared,
                                                          const Tensor& input,
                                                          std::span<const Tensor> outputs,
                                                          std::size_t elements);
  // Un aiguillage chronométré par trial_times : le réseau de chaque morceau (set_route), la fin fondue dans
  // la dernière couche native ou à part (set_fused_end).
  struct TrialRoute {
    std::vector<int> pieces;
    bool fused_end = true;
  };
  // La mesure du temps de try_native : la médiane d'une passe de lecture ×2 (B encodée seule) de chaque
  // aiguillage, en tours intercalés.
  std::expected<std::vector<double>, Refusal> trial_times(cudaStream_t stream,
                                                          const std::shared_ptr<SharedActivations>& shared,
                                                          const Tensor& input,
                                                          std::span<const Tensor> outputs,
                                                          std::span<const TrialRoute> routes);
  // Le mélange route contre TensorRT seul (trial_times) : [TensorRT, le mélange] ; quand son dernier bloc
  // natif sait faire la fin, aussi le mélange avec la fin à part, en troisième (la fin fondue ne calcule que
  // la première tuile de la transposée, mais dans une forme que le réglage n'a pas chronométrée).
  std::expected<std::vector<double>, Refusal> trial_mix_times(
      cudaStream_t stream, const std::shared_ptr<SharedActivations>& shared, const Tensor& input,
      std::span<const Tensor> outputs, const std::vector<int>& route);
  // Le morceau piece seul (0 : l'encodeur sur l'image A de input, vers le premier emplacement d'encodage ;
  // 1 + k : le bloc k, du X_k de la zone vers Y_k) par net, ou par TensorRT si net est nul. Un bloc dont un
  // réseau natif sait calculer l'entrée à la volée passe, par chaque option, colle comprise.
  std::expected<void, Refusal> run_piece(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                         const Tensor& input, int piece, const RifeNativeNet* net);
  std::expected<void, Refusal> run_piece(Dispatch& dispatch, cudaStream_t stream,
                                         const std::shared_ptr<SharedActivations>& arena, const Tensor& input,
                                         int piece, const RifeNativeNet* net);
  std::expected<void, Refusal> forget_passes(cudaStream_t stream);
  void reset_passes();
  std::expected<void, Refusal> finish_trial(cudaStream_t stream);
  struct TrialGuard {
    RifeFusedEngine& owner;
    cudaStream_t stream;
    bool finished = false;
    ~TrialGuard();
    std::expected<void, Refusal> finish();
  };
  static Refusal merge_trial_refusal(Refusal initial, Refusal cleanup);
  // Garde les réseaux de route (renumérotés) et jette les autres, pose l'aiguillage, rend la zone (au-dessus
  // des activations de TensorRT et des réseaux gardés). Le détenteur a déjà drainé l'essai.
  void keep_route(std::vector<int> route, std::int64_t trt_activation);
  // Par morceau, l'indice du réseau de natives_ qui le fait, -1 pour TensorRT ; vide : tout à TensorRT.
  void set_route(std::vector<int> route);
  // La fin dans la dernière couche du dernier bloc quand son réseau natif sait la faire (vrai au départ), ou
  // fused_finish à part ; l'essai garde la plus rapide. Elle entre dans la clé des graphes.
  void set_fused_end(bool on);
  // Les paramètres de la fin d'une passe : entrée in, zone base (scratch_offset_ compris), sorties.
  FusedFinishParams finish_params(const void* in, std::byte* base, std::span<const Tensor> outputs) const;
  // Le dernier bloc fait-il la fin : un réseau natif qui la sait faire pour finish, et la fin fondue voulue.
  bool fused_end(const FusedFinishParams& finish) const {
    const RifeNativeNet* net = piece_net(plan_.blocks);
    return fused_end_ && net != nullptr && net->can_finish(plan_.blocks - 1, finish);
  }
  const RifeNativeNet* piece_net(int piece) const {
    const auto i = static_cast<std::size_t>(piece);
    return i < route_.size() && route_[i] >= 0 ? natives_[static_cast<std::size_t>(route_[i])].get()
                                               : nullptr;
  }
  friend class RifeNativeTrial;

  std::unique_ptr<TrtEngine> encode_;
  std::unique_ptr<TrtEngine> encode_body_;
  std::unique_ptr<RifeNativeNet> encode_tail_;
  bool encode_hybrid_ = false;
  std::vector<std::unique_ptr<TrtEngine>> blocks_;
  // Les noyaux natifs (try_native) : les réseaux, et par morceau celui qui le fait à la place de encode_ ou
  // d'un moteur de blocks_, qui restent chargés (set_route).
  std::vector<std::unique_ptr<RifeNativeNet>> natives_;
  std::vector<int> route_;
  bool native_on_ = false;             // un morceau au moins est natif
  std::int64_t native_workspace_ = 0;  // la plus grande zone de travail des réseaux aiguillés
  std::uintptr_t route_code_ = 0;      // l'aiguillage dans la clé des graphes : 3 bits par morceau, puis
                                       // kSeparateEnd
  bool fused_end_ = true;              // set_fused_end
  static constexpr std::uintptr_t kSeparateEnd = std::uintptr_t{1} << 18U;  // au-delà de 6 morceaux
  kernels::RifeFusedPlan plan_;
  int height_ = 0;
  int width_ = 0;
  bool motion_ = false;
  kernels::RifeWarp warp_ = kernels::RifeWarp::Bilinear;
  kernels::Window window_;  // set_window
  kernels::RifeFusedLayout layout_;
  // Les blocs lisent X et écrivent Y au format HWC8 (TrtEngine::input_pitch) : les noyaux de colle aussi.
  bool hwc8_ = false;
  // Le pas par pixel d'un tenseur de channels canaux pour les noyaux : 0 en plans.
  int pitch(int channels) const { return hwc8_ ? kernels::rife_fused_hwc8_pitch(channels) : 0; }
  // Début des tampons intermédiaires dans la zone : au-dessus des activations de ses morceaux et de celles
  // des moteurs entiers de la même zone (SharedActivations::activation_peak, C03-01).
  std::size_t scratch_offset_ = 0;
  std::int64_t own_activation_ = 0;  // les plus grandes activations de ses morceaux
  std::vector<std::string> inputs_{"input"};
  std::vector<std::string> outputs_;
  std::shared_ptr<SharedActivations> zone_;

  std::uint64_t zone_generation_ = 0;  // la génération de zone_ à use_zone

  // Graphes par jeu d'adresses (entrée, sortie ou flot, masque), de zone, de travail de l'encodeur,
  // d'emplacement de A, de premier bloc, de fenêtre L2 et d'aiguillage (TensorRT ou réseau natif de chaque
  // morceau, que la mesure du temps de try_native alterne) : jusqu'à cinq par jeu d'adresses à froid (Both,
  // puis Second et None sur chaque emplacement), autant à chaud.
  static constexpr std::size_t kMaxGraphs = 64;
  FusedCapturedGraphs graphs_{kMaxGraphs, "RIFE fusionné"};
  std::optional<Refusal> trial_failure_;
  bool trial_direct_ = false;  // amorçage utile et comparaison symétrique directe, seulement aux essais
  bool partitioned_ = false;   // essai TRT pur : encodeur ordinaire, blocs capturés, fin directe
  cudaStream_t partition_stream_ = nullptr;  // dernière fin directe : drain à la frontière de durée de vie
  // L'encodage que le dernier appel mené jusqu'au bout a laissé dans la zone, et l'entrée qu'il a lue.
  // Repris seulement si la zone est la même et qu'aucun autre moteur n'y a écrit depuis.
  struct Kept {
    std::uintptr_t input = 0;
    const void* zone = nullptr;
    std::uint64_t generation = 0;
    std::size_t offset = 0;  // scratch_offset_ de l'appel
  };
  std::optional<Kept> kept_;
  Hint hint_ = Hint::None;
  unsigned a_slot_ = 0;      // l'emplacement de l'encodage de A gardé (kept_)
  int warm_blocks_ = 0;      // blocs repris à chaud (next_warm)
  bool warm_ready_ = false;  // les Y de ces blocs sont ceux de l'appel précédent, mené au bout
  bool warm_next_ = false;
  std::size_t l2_persisting_ = 0;  // keep_in_l2
  std::size_t l2_max_window_ = 0;
  std::array<std::uint64_t, 3> encodes_{};  // appels par travail de l'encodeur (Encode), pour les tests
};

}  // namespace kirari::gpu::cuda
