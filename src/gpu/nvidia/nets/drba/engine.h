// DistilDRBA fusionné vu comme gpu::Engine (kernels/spec/drba_fused.h) : l'encodeur en lot de trois images
// et les blocs 0 à 2 (des convolutions à basse résolution) par nos noyaux, reliés par les noyaux CUDA de
// nets/drba/kernels.h, le tout enfilé sur le flux du backend et capturé dans un seul graphe
// CUDA. L'interface est celle du moteur DistilDRBA entier : deux entrées « pair01 » et « pair12 » de
// 1 × 7 × H × W (rife_input) et une sortie « out » de 1 × 3 × H × W. Les tampons intermédiaires vivent dans
// la zone partagée de la voie (SharedActivations), au-dessus des activations des autres réseaux qui la
// partagent (C03-01) : un SPAN qui passe entre deux appels sur la même voie n'écrit que sous eux.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "gpu/backend.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/bench.h"
#include "gpu/nvidia/nets/drba/net.h"
#include "gpu/nvidia/nets/rife/net.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/verdict/keys.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::cuda {

class DrbaFusedEngine final : public Engine {
 public:
  // En 1920×1088 à réduction 4, les noyaux dédiés ; à toute autre taille, le moteur de convolution commun
  // (generic).
  static std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> load_cuda(
      const DrbaFusedKey& key, const std::shared_ptr<SharedActivations>& shared,
      const std::array<RifeNativePiece, 4>& recipe, bool ada);
  bool generic() const { return generic_ != nullptr; }
  ~DrbaFusedEngine() override;
  DrbaFusedEngine(const DrbaFusedEngine&) = delete;
  DrbaFusedEngine& operator=(const DrbaFusedEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  Shape input_shape() const { return {.dims = {1, kernels::kDrbaFusedInputPlanes, height_, width_}}; }

  // Enfile la chaîne sur stream (arena : la zone de la voie de stream). Les mêmes adresses une troisième fois
  // : le lancement passe par un graphe CUDA capturé à la deuxième. Une sortie : l'image ; deux : le flot et
  // le masque du warp final (variante mouvement, le warp après SPAN).
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                       bool scalar_time = false);

  // D6 : le prochain enqueue reprend les mêmes paires, seul le temps a changé.
  void next_times_only() override { times_only_next_ = true; }
  // L'annonce oubliée : le backend a refusé l'appel avant d'enfiler la chaîne (C03-05).
  void drop_hint() { times_only_next_ = false; }

  // Le mot du moteur pour le journal du backend (graphes coupés, registre plein), une fois ; vide sinon.
  std::string take_notice() { return graphs_.take_notice(); }

 private:
  DrbaFusedEngine() = default;
  // La chaîne, lancée ou capturée selon l'appelant.
  // outputs : l'image (1 × 3), ou le flot (1 × 4) et le masque (1 × 1) de la variante mouvement.
  // times_only : pre n'écrit que les plans du temps, l'encodeur et post sont sautés (D6).
  std::expected<void, Refusal> run(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                   std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                   bool times_only, bool scalar_time);
  std::expected<void, Refusal> run_blocks(cudaStream_t stream,
                                          const std::shared_ptr<SharedActivations>& arena, const void* pair01,
                                          bool times_only, bool scalar_time);
  std::expected<void, Refusal> enqueue_chain(cudaStream_t stream,
                                             const std::shared_ptr<SharedActivations>& arena,
                                             std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                             bool times_only, bool scalar_time);
  std::expected<void, Refusal> use_zone(const std::shared_ptr<SharedActivations>& zone);
  // Les tampons repris au-dessus des activations si arena n'est plus la zone posée, a grandi, a changé de
  // génération, ou si un moteur entier y monte plus haut qu'eux.
  std::expected<void, Refusal> follow_zone(const std::shared_ptr<SharedActivations>& arena);
  std::size_t scratch_offset_for(SharedActivations& zone);

  void set_layout();
  static std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> load_generic(
      const DrbaFusedKey& key, const std::shared_ptr<SharedActivations>& shared,
      const std::array<RifeNativePiece, 4>& recipe);
  std::expected<void, Refusal> encode_generic(cudaStream_t stream, std::byte* base);
  std::expected<void, Refusal> block_generic(cudaStream_t stream, std::byte* base, int block);
  std::unique_ptr<DrbaBatchEncoder> cuda_encode_;
  std::array<std::unique_ptr<DrbaCoarseNative>, 2> coarse_;
  std::size_t cuda_encode_offset_ = 0;
  std::unique_ptr<DrbaTailNative> tail_;
  // Le chemin direct générique : le réseau, sa zone de travail et les entrées et sorties par pixel.
  std::unique_ptr<RifeNativeNet> generic_;
  DeviceBuffer generic_workspace_, generic_in_, generic_out_;
  kernels::DrbaFusedPlan plan_;
  int height_ = 0;
  int width_ = 0;
  bool ada_1080p_ = false;
  bool packed_tail_ = false;
  bool hot_glue_ = false;
  bool hot_xor_ = false;
  bool cold_glue_ = false;
  std::size_t packed_x_ = 0;
  kernels::DrbaFusedLayout layout_;
  // Début des tampons intermédiaires dans la zone : au-dessus des activations des autres réseaux de la même
  // zone (SharedActivations::activation_peak, C03-01).
  std::size_t scratch_offset_ = 0;
  std::vector<std::string> inputs_{"pair01", "pair12"};
  std::vector<std::string> outputs_{"out"};
  std::shared_ptr<SharedActivations> zone_;

  std::uint64_t zone_generation_ = 0;  // la génération de zone_ à use_zone

  // Graphes par jeu d'adresses (pair01, pair12, sortie ou flot, masque), de zone et de variante : deux par
  // jeu d'adresses, complet et temps seul (D6).
  static constexpr std::size_t kMaxGraphs = 16;
  FusedGraphs graphs_{kMaxGraphs, "DistilDRBA fusionné"};
  // Ce que le dernier appel mené jusqu'au bout a laissé dans la zone : images réduites et encodages de ces
  // paires (D6). Repris seulement si la zone est la même et qu'aucun autre moteur n'a écrit sur ces tampons.
  struct Kept {
    std::uintptr_t pair01 = 0;
    std::uintptr_t pair12 = 0;
    const void* zone = nullptr;
    std::uint64_t generation = 0;
    std::size_t offset = 0;  // scratch_offset_ de l'appel
  };
  std::optional<Kept> kept_;
  bool times_only_next_ = false;
};

}  // namespace kirari::gpu::cuda
