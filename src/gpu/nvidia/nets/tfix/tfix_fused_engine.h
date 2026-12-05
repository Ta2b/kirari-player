// TemporalFix fusionné vu comme deux gpu::Engine (kernels/spec/tfix_fused.h), avec l'interface des deux
// moteurs du cache de l'encodeur (onnx/onnx_cache.h) qu'ils remplacent : l'étage (upscale_temporal.cpp)
// ne voit pas la différence, sauf le nombre de plans de ses tampons gardés (kernels::tfix_packed_planes).
//
// - L'encodeur : une image de travail (1 × 3) → son tampon gardé (1 × P) : en demi-taille l'image moyennée
//   2 × 2, puis les traits (noyaux natifs de l'encodeur), puis les trois niveaux de pyramide. Lancé une
//   fois par image ingérée.
// - La fenêtre : sept images de travail (« input_0 » à « input_6 ») et leurs sept tampons gardés
//   (« features_0 » à « features_6 ») → l'image du milieu stabilisée. Les six appuis passent en un lot de six
//   par les trois blocs et la tête (noyaux natifs, tfix_native_net.h), reliés par les noyaux de
//   tfix_fused_kernels.h ; toute la fenêtre est capturée dans un seul graphe CUDA, qui ne dépend pas des
//   tampons choisis (table d'adresses posée avant chaque lancement). Les tampons intermédiaires vivent dans
//   la zone partagée de la voie, dans la région du moteur (comme DistilDRBA fusionné).
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gpu/backend.h"
#include "gpu/nvidia/nets/tfix/tfix_native_net.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/verdict/keys.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda {

class TfixEncoderEngine final : public Engine {
 public:
  // Les noyaux natifs, sommes f16 (1 × 3 × H × W → 1 × 4 × H × W).
  static std::expected<std::unique_ptr<TfixEncoderEngine>, Refusal> load_direct(
      const TfixFusedKey& key, const std::vector<RifeNativePiece>& pieces,
      const std::shared_ptr<SharedActivations>& shared, TfixNativeTrials trials = {});

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  // L'image de travail et le tampon gardé.
  Shape input_shape() const;
  Shape output_shape() const;

  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

 private:
  TfixEncoderEngine() = default;
  std::unique_ptr<TfixNativeNet> native_;
  int height_ = 0;  // le réseau
  int width_ = 0;
  bool half_ = false;
  std::vector<std::string> inputs_{"input"};
  std::vector<std::string> outputs_{"features"};
};

class TfixWindowEngine final : public Engine {
 public:
  // Les noyaux natifs, sommes f16 ; prend la place des tampons dans shared et fait passer trois fois une
  // fenêtre de zéros par toute la chaîne (exécution à froid, capture, rejeu) : un noyau qui ne tourne pas sur
  // cet appareil se voit au chargement.
  static std::expected<std::unique_ptr<TfixWindowEngine>, Refusal> load_direct(
      const TfixFusedKey& key, const std::vector<RifeNativePiece>& pieces,
      const std::shared_ptr<SharedActivations>& shared, TfixNativeTrials trials = {});
  ~TfixWindowEngine() override;
  TfixWindowEngine(const TfixWindowEngine&) = delete;
  TfixWindowEngine& operator=(const TfixWindowEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  Shape image_shape() const;   // une image de travail, et la sortie
  Shape packed_shape() const;  // un tampon gardé

  // Entrées dans l'ordre de input_names : les sept images puis les sept tampons gardés.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

  std::string take_notice() { return graphs_.take_notice(); }
  // Les essais en vigueur pour le journal du chargement (vide sans essai).
  std::string trials_note() const;

 private:
  TfixWindowEngine() = default;
  std::expected<void, Refusal> run(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena);
  bool conf_fused() const;  // --tfix-conf-fused demandé et possible
  std::expected<void, Refusal> use_zone(const std::shared_ptr<SharedActivations>& zone);
  // Trois passes d'une fenêtre de zéros à la fin du chargement (exécution à froid, capture, rejeu).
  std::expected<void, Refusal> warm_up(const std::shared_ptr<SharedActivations>& shared);
  std::expected<void, Refusal> follow_zone(const std::shared_ptr<SharedActivations>& arena);
  std::size_t scratch_offset_for(SharedActivations& zone);

  int height_ = 0;  // le réseau
  int width_ = 0;
  bool half_ = false;
  bool conf_fused_ = false;  // --tfix-conf-fused
  kernels::TfixLayout layout_;
  std::unique_ptr<TfixNativeNet> native_;
  std::size_t scratch_offset_ = 0;
  std::int64_t own_activation_ = 0;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_{"output"};
  std::shared_ptr<SharedActivations> zone_;
  std::uint64_t zone_generation_ = 0;
  // Un graphe par zone : les adresses de la fenêtre passent par la table.
  static constexpr std::size_t kMaxGraphs = 4;
  FusedGraphs graphs_{kMaxGraphs, "TemporalFix fusionné"};
};

}  // namespace kirari::gpu::cuda
