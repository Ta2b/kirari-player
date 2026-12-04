// Sections : Moteur fusionné ; Moteur par paire.
//
// La fusion de GMFSS Fortuna Union vue comme un gpu::Engine (docs/moteurs.md), avec les entrées et la sortie
// de la fusion entière qu'elle remplace : l'étage (upscale_gmfss.cpp) ne voit pas la différence. L'IFNet
// natif écrit l'image « rife », puis le GridNet natif la combine aux autres entrées.

#pragma once

#include <array>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "gpu/backend.h"
#include "gpu/nvidia/nets/gmflow/pair_flow_net.h"
#include "gpu/nvidia/nets/gmfss/net.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/verdict/keys.h"
#include "prepare/gmfss_pair_split.h"

// --- Moteur fusionné ---

namespace kirari::gpu::cuda {

// Les noms et les formes que l'appelant lie, dans l'ordre canonique.
struct GmfssContract {
  std::vector<std::string> inputs, outputs;
  std::vector<Shape> input_shapes, output_shapes;
};

class GmfssFusedEngine final : public Engine {
 public:
  static std::expected<std::unique_ptr<GmfssFusedEngine>, Refusal> load_direct(
      const prepare::GmfssGrid& grid, const std::array<RifeNativePiece, 4>& ifnet, int height, int width,
      cudaStream_t stream, bool direct_splats);
  ~GmfssFusedEngine() override;
  GmfssFusedEngine(const GmfssFusedEngine&) = delete;
  GmfssFusedEngine& operator=(const GmfssFusedEngine&) = delete;

  std::span<const std::string> input_names() const override;
  std::span<const std::string> output_names() const override;
  bool direct_tail() const { return native_->tail_ready(); }

  // Les entrées dans l'ordre de input_names(), la sortie 1 × 3 × 2h × 2w.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs, bool packed_features = false);

  struct SplatTarget {
    Tensor planar;  // l'ancienne tranche, pour la retrouver parmi les splats de l'appelant
    void* pixels = nullptr;
    int pitch = 0;  // positif : HWC. Négatif : plan par groupe C8.
  };
  std::optional<std::array<SplatTarget, 6>> packed_splats(std::span<const Tensor> inputs) const;

  // Les entrées de la fusion, par nom.
  enum Input : std::size_t { kHalf0, kHalf1, kTime, kW01, kW02, kW03, kW11, kW12, kW13, kInputs };

 private:
  GmfssFusedEngine() = default;
  std::expected<void, Refusal> enqueue_native(cudaStream_t stream, std::span<const Tensor> inputs,
                                              const Tensor& out, bool packed_features = false);

  std::unique_ptr<GmfssIfnetNative> native_ifnet_;
  std::unique_ptr<GmfssNativeNet> native_;
  GmfssContract contract_;
  bool features_c8_ = false;
  bool direct_splats_ = false;
  int height_ = 0;
  int width_ = 0;
  void* rife_ = nullptr;  // l'image de l'IFNet, 3 plans FP16
  // La fusion, IFNet compris, en un graphe par jeu d'adresses.
  static constexpr std::size_t kMaxGraphs = 64;
  FusedGraphs graphs_{kMaxGraphs, "GMFSS fusion"};

 public:
  std::string take_notice() { return graphs_.take_notice(); }
};

}  // namespace kirari::gpu::cuda

// --- Moteur par paire ---

// La paire de GMFSS Fortuna Union vue comme un gpu::Engine (docs/moteurs.md), avec l'entrée et les sorties
// de la paire entière qu'elle remplace : l'étage (upscale_gmfss.cpp) ne voit pas la différence. GMFlow natif
// (nets/gmflow/pair_flow_net.h) écrit half0, half1, les flots (les deux premiers plans de chaque
// motion{k}_{l}) et l'entrée du MetricNet ; puis le FeatureNet de chaque image et le MetricNet par les noyaux
// de nets/gmfss/net.h.

namespace kirari::gpu::cuda {

class GmfssPairEngine final : public Engine {
 public:
  // motion_height × motion_width : la taille où GMFlow estime le mouvement (0 : celle du graphe).
  static std::expected<std::unique_ptr<GmfssPairEngine>, Refusal> load_direct(
      std::span<const std::byte> pair, const prepare::GmfssPairNets& nets, int height, int width,
      cudaStream_t stream, bool feature_reuse, bool fast, int motion_height = 0, int motion_width = 0);
  ~GmfssPairEngine() override;
  GmfssPairEngine(const GmfssPairEngine&) = delete;
  GmfssPairEngine& operator=(const GmfssPairEngine&) = delete;

  std::span<const std::string> input_names() const override;
  std::span<const std::string> output_names() const override;
  bool next_gmfss_pair(bool follows) override {
    reuse_next_ = follows && feature_reuse_ && right_features_.front().handle != 0;
    return reuse_next_;
  }
  std::span<const Tensor> take_right_features();
  bool feature_already_bound(std::size_t output, const Tensor& tensor, std::span<const Tensor> reuse) const;

  // frames (1 × 6 × 2h × 2w), les quatorze sorties dans l'ordre d'output_names().
  std::expected<void, Refusal> enqueue(cudaStream_t stream, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs, std::span<const Tensor> reuse = {});

  // Les sorties de la paire, dans l'ordre de kOutputNames (nets/gmfss/pair_engine.cpp) : half0, half1, puis
  // par côté feature{k}_1, source{k}_2, source{k}_3, enfin motion{k}_{l}, rangés k · 3 + l - 1.
  enum Output : std::size_t {
    kHalf0,
    kHalf1,
    kFeature0,  // feature0_1, source0_2, source0_3
    kFeature1 = kFeature0 + 3,
    kMotion = kFeature1 + 3,  // motion0_1 … motion1_3
    kOutputs = kMotion + 6,
  };

 private:
  GmfssPairEngine() = default;
  std::expected<void, Refusal> enqueue_native(cudaStream_t stream, const Tensor& frames,
                                              std::span<const Tensor> outputs,
                                              std::span<const Tensor> reuse = {});
  std::expected<void, Refusal> enqueue_flow(cudaStream_t stream, const Tensor& frames,
                                            std::span<const Tensor> outputs,
                                            const GmflowPairFlowNet::State& state) const;
  // Un réseau natif (GmfssPairNativeNet::kFeatureNet, ses deux images ; kMetricNet) sur ce que le flot a
  // écrit : la fin de enqueue_native.
  std::expected<void, Refusal> enqueue_piece(cudaStream_t stream, int piece, const Tensor& frames,
                                             std::span<const Tensor> outputs,
                                             std::span<const Tensor> reuse = {}) const;

  std::unique_ptr<GmfssPairNativeNet> native_;
  std::unique_ptr<GmflowPairFlowNet> gmflow_;
  GmfssContract contract_;
  bool feature_reuse_ = false;
  bool reuse_next_ = false;
  std::array<Tensor, prepare::kGmfssFeatureLevels> right_features_{};
  int height_ = 0;
  int width_ = 0;
  void* metric_in_ = nullptr;  // l'entrée du MetricNet, 14 plans FP16
  // La paire, GMFlow compris, en un graphe par jeu d'adresses et état de GMFlow.
  static constexpr std::size_t kMaxGraphs = 64;
  FusedGraphs graphs_{kMaxGraphs, "GMFSS paire"};

 public:
  std::string take_notice() { return graphs_.take_notice(); }
};

}  // namespace kirari::gpu::cuda
