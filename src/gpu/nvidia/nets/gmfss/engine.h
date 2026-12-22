// Sections: Fused engine; Pair engine.
//
// The GMFSS Fortuna Union fusion seen as a gpu::Engine (docs/engines.md), with the inputs and the output of
// the whole fusion it replaces: the stage (upscale_gmfss.cpp) does not see the difference. The native IFNet
// writes the "rife" frame, then the native GridNet combines it with the other inputs.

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
#include "onnx/gmfss_pair_split.h"

// --- Fused engine ---

namespace kirari::gpu::cuda {

// The names and shapes the caller binds, in canonical order.
struct GmfssContract {
  std::vector<std::string> inputs, outputs;
  std::vector<Shape> input_shapes, output_shapes;
};

class GmfssFusedEngine final : public Engine {
 public:
  static std::expected<std::unique_ptr<GmfssFusedEngine>, Refusal> load_direct(
      const onnx::GmfssGrid& grid, const std::array<RifeNativePiece, 4>& ifnet, int height, int width,
      cudaStream_t stream, bool direct_splats);
  ~GmfssFusedEngine() override;
  GmfssFusedEngine(const GmfssFusedEngine&) = delete;
  GmfssFusedEngine& operator=(const GmfssFusedEngine&) = delete;

  std::span<const std::string> input_names() const override;
  std::span<const std::string> output_names() const override;
  bool direct_tail() const { return native_->tail_ready(); }

  // The inputs in the order of input_names(), the output 1 × 3 × 2h × 2w.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs, bool packed_features = false);

  struct SplatTarget {
    Tensor planar;  // the old slice, to find it among the caller's splats
    void* pixels = nullptr;
    int pitch = 0;  // negative: a plane per C8 group (SoftSplatParams::out_pitch)
  };
  std::optional<std::array<SplatTarget, 6>> packed_splats(std::span<const Tensor> inputs) const;

  // The inputs of the fusion, by name.
  enum Input : std::size_t { kHalf0, kHalf1, kTime, kW01, kW02, kW03, kW11, kW12, kW13, kInputs };

 private:
  GmfssFusedEngine() = default;
  std::expected<void, Refusal> enqueue_native(cudaStream_t stream, std::span<const Tensor> inputs,
                                              const Tensor& out, bool packed_features = false);

  std::unique_ptr<GmfssIfnetNative> native_ifnet_;
  std::unique_ptr<GmfssNativeNet> native_;
  GmfssContract contract_;
  bool direct_splats_ = false;  // the GridNet reads its features by C8 groups, which the splats can write
  int height_ = 0;
  int width_ = 0;
  void* rife_ = nullptr;  // the IFNet's frame, 3 FP16 planes
  // The fusion, IFNet included, in one graph per address set.
  static constexpr std::size_t kMaxGraphs = 64;
  FusedGraphs graphs_{kMaxGraphs, "GMFSS fusion"};

 public:
  std::string take_notice() { return graphs_.take_notice(); }
};

}  // namespace kirari::gpu::cuda

// --- Pair engine ---

// The GMFSS Fortuna Union pair seen as a gpu::Engine (docs/engines.md), with the input and the outputs of the
// whole pair it replaces: the stage (upscale_gmfss.cpp) does not see the difference. Native GMFlow
// (nets/gmflow/pair_flow_net.h) writes half0, half1, the flows (the first two planes of each motion{k}_{l})
// and the MetricNet's input; then the FeatureNet of each frame and the MetricNet through the kernels of
// nets/gmfss/net.h.

namespace kirari::gpu::cuda {

class GmfssPairEngine final : public Engine {
 public:
  static std::expected<std::unique_ptr<GmfssPairEngine>, Refusal> load_direct(std::span<const std::byte> pair,
                                                                              const onnx::GmfssPairNets& nets,
                                                                              int height, int width,
                                                                              cudaStream_t stream, bool fast);
  ~GmfssPairEngine() override;
  GmfssPairEngine(const GmfssPairEngine&) = delete;
  GmfssPairEngine& operator=(const GmfssPairEngine&) = delete;

  std::span<const std::string> input_names() const override;
  std::span<const std::string> output_names() const override;
  // Not empty: fast GMFlow was refused at load on this card, for this reason, and the ordinary one runs.
  const std::string& fast_refused() const { return fast_refused_; }
  // Fast GMFlow runs (GmflowPairFlowNet::fast).
  bool fast_gmflow() const { return gmflow_->fast(); }
  bool next_gmfss_pair(bool follows) override {
    reuse_next_ = follows && right_features_.front().handle != 0;
    return reuse_next_;
  }
  std::span<const Tensor> take_right_features();
  bool feature_already_bound(std::size_t output, const Tensor& tensor, std::span<const Tensor> reuse) const;

  // frames (1 × 6 × 2h × 2w), the fourteen outputs in the order of output_names().
  std::expected<void, Refusal> enqueue(cudaStream_t stream, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs, std::span<const Tensor> reuse = {});

  // The outputs of the pair, in the order of kOutputNames (nets/gmfss/pair_engine.cpp): half0, half1, then
  // per side feature{k}_1, source{k}_2, source{k}_3, finally motion{k}_{l}, stored at k · 3 + l - 1.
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
  // A native network (GmfssPairNativeNet::kFeatureNet, its two frames; kMetricNet) on what the flow wrote:
  // the end of enqueue_native.
  std::expected<void, Refusal> enqueue_piece(cudaStream_t stream, int piece, const Tensor& frames,
                                             std::span<const Tensor> outputs,
                                             std::span<const Tensor> reuse = {}) const;

  std::unique_ptr<GmfssPairNativeNet> native_;
  std::unique_ptr<GmflowPairFlowNet> gmflow_;
  GmfssContract contract_;
  std::string fast_refused_;
  bool reuse_next_ = false;
  std::array<Tensor, onnx::kGmfssFeatureLevels> right_features_{};
  int height_ = 0;
  int width_ = 0;
  void* metric_in_ = nullptr;  // the MetricNet's input, 14 FP16 planes
  // The pair, GMFlow included, in one graph per address set and GMFlow state.
  static constexpr std::size_t kMaxGraphs = 64;
  FusedGraphs graphs_{kMaxGraphs, "GMFSS pair"};

 public:
  std::string take_notice() { return graphs_.take_notice(); }
};

}  // namespace kirari::gpu::cuda
