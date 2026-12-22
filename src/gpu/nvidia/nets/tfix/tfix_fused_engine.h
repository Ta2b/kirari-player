// Fused TemporalFix seen as two gpu::Engine (kernels/spec/tfix_fused.h), with the interface of the two
// engines of the encoder cache (onnx/onnx_cache.h) they replace: the stage (upscale_temporal.cpp) does not
// see the difference, except for the number of planes of its kept buffers (kernels::tfix_packed_planes).
//
// - The encoder: a working frame (1 × 3) → its kept buffer (1 × P): at half size the 2 × 2 averaged frame,
//   then the features (native encoder kernels), then the three pyramid levels. Launched once per ingested
//   frame.
// - The window: seven working frames ("input_0" to "input_6") and their seven kept buffers ("features_0" to
//   "features_6") → the stabilized middle frame. The six supports go as one batch of six through the three
//   blocks and the head (native kernels, tfix_native_net.h), joined by the kernels of tfix_fused_kernels.h;
//   the whole window is captured in a single CUDA graph, which does not depend on the chosen buffers (address
//   table set before each launch). The intermediate buffers live in the lane's shared area, in the engine's
//   region (like fused DistilDRBA).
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
  // The native kernels (1 × 3 × H × W → 1 × 4 × H × W); sums: f32 unless the KIRARI_AB_TFIX_SUMS trial.
  static std::expected<std::unique_ptr<TfixEncoderEngine>, Refusal> load_direct(
      const TfixFusedKey& key, const std::vector<RifeNativePiece>& pieces,
      const std::shared_ptr<SharedActivations>& shared, ConvSums sums);

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  // The working frame and the kept buffer.
  Shape input_shape() const;
  Shape output_shape() const;

  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

 private:
  TfixEncoderEngine() = default;
  std::unique_ptr<TfixNativeNet> native_;
  int height_ = 0;  // the network
  int width_ = 0;
  bool half_ = false;
  std::vector<std::string> inputs_{"input"};
  std::vector<std::string> outputs_{"features"};
};

class TfixWindowEngine final : public Engine {
 public:
  // The native kernels (sums: f32 unless the KIRARI_AB_TFIX_SUMS trial); takes the place of the buffers in
  // shared and passes a window of zeros three times through the whole chain (cold run, capture, replay): a
  // kernel that does not run on this device shows up at load time.
  static std::expected<std::unique_ptr<TfixWindowEngine>, Refusal> load_direct(
      const TfixFusedKey& key, const std::vector<RifeNativePiece>& pieces,
      const std::shared_ptr<SharedActivations>& shared, ConvSums sums);
  ~TfixWindowEngine() override;
  TfixWindowEngine(const TfixWindowEngine&) = delete;
  TfixWindowEngine& operator=(const TfixWindowEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  Shape image_shape() const;   // a working frame, and the output
  Shape packed_shape() const;  // a kept buffer

  // Inputs in the order of input_names: the seven frames then the seven kept buffers.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

  std::string take_notice() { return graphs_.take_notice(); }
  // For the load log: empty when the block-2 flow is stored apart (compact).
  std::string layout_note() const;

 private:
  TfixWindowEngine() = default;
  std::expected<void, Refusal> run(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena);
  std::expected<void, Refusal> use_zone(const std::shared_ptr<SharedActivations>& zone);
  // Three passes of a window of zeros at the end of loading (cold run, capture, replay).
  std::expected<void, Refusal> warm_up(const std::shared_ptr<SharedActivations>& shared);
  std::expected<void, Refusal> follow_zone(const std::shared_ptr<SharedActivations>& arena);
  std::size_t scratch_offset_for(SharedActivations& zone);

  int height_ = 0;  // the network
  int width_ = 0;
  bool half_ = false;
  kernels::TfixCompact compact_;  // what the plan of native_ allows (tfix_window_compact)
  kernels::TfixLayout layout_;
  std::unique_ptr<TfixNativeNet> native_;
  std::size_t scratch_offset_ = 0;
  std::int64_t own_activation_ = 0;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_{"output"};
  std::shared_ptr<SharedActivations> zone_;
  std::uint64_t zone_generation_ = 0;
  // One graph per area: the window's addresses go through the table.
  static constexpr std::size_t kMaxGraphs = 4;
  FusedGraphs graphs_{kMaxGraphs, "fused TemporalFix"};
};

}  // namespace kirari::gpu::cuda
