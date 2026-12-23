// Fused TemporalFix seen as two gpu::Engine (kernels/spec/tfix_fused.h), with the interface of the two
// engines of the encoder cache (onnx/onnx_cache.h) they replace: the stage (upscale_temporal.cpp) does not
// see the difference, except for the number of planes of its kept buffers (kernels::tfix_packed_planes).
//
// - The encoder: a working frame (1 × 3) → its kept buffer (1 × P), what the windows sample of it
//   (nets/tfix/frame.h). Launched once per ingested frame.
// - The window: seven working frames ("input_0" to "input_6") and their seven kept buffers ("features_0" to
//   "features_6") → the stabilized middle frame. The three blocks (nets/tfix/tfix_native_net.h), the
//   confidence (nets/tfix/confidence.h), the blend (nets/tfix/blend.h), captured in a single CUDA graph,
//   which does not depend on the chosen buffers (tfix::Table, set before each launch).
//
// What a call computes on its way lives in the lane's shared area, from its start: nothing of it serves the
// next call.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gpu/backend.h"
#include "gpu/nvidia/nets/tfix/confidence.h"
#include "gpu/nvidia/nets/tfix/frame.h"
#include "gpu/nvidia/nets/tfix/tfix_native_net.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/verdict/keys.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda {

class TfixEncoderEngine final : public Engine {
 public:
  // piece: the encoder's layers up to its last convolution; sums: f16 unless the KIRARI_AB_TFIX_SUMS trial.
  static std::expected<std::unique_ptr<TfixEncoderEngine>, Refusal> load_direct(
      const TfixFusedKey& key, const RifeNativePiece& piece, const std::shared_ptr<SharedActivations>& shared,
      ConvSums sums);

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  // The working frame and the kept buffer.
  Shape input_shape() const;
  Shape output_shape() const;

  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

 private:
  explicit TfixEncoderEngine(const TfixFusedKey& key) : key_(key), frames_(key.height, key.width) {}
  // At half size, the three planes that the convolutions read: at the start of the area, before their own
  // workspace.
  std::int64_t image_bytes() const;
  std::int64_t work_bytes() const { return image_bytes() + net_->workspace_bytes(); }

  TfixFusedKey key_;
  std::unique_ptr<TfixNativeNet> net_;
  tfix::Frames frames_;
  std::vector<std::string> inputs_{"input"};
  std::vector<std::string> outputs_{"features"};
};

class TfixWindowEngine final : public Engine {
 public:
  // pieces: the three blocks, then the confidence head. sums: of the blocks, f16 unless the
  // KIRARI_AB_TFIX_SUMS trial. Passes a window of zeros three times through the whole chain (sched/trial.h):
  // a kernel that does not run on this device shows up at load time.
  static std::expected<std::unique_ptr<TfixWindowEngine>, Refusal> load_direct(
      const TfixFusedKey& key, std::span<const RifeNativePiece> pieces,
      const std::shared_ptr<SharedActivations>& shared, ConvSums sums);

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  Shape image_shape() const;   // a working frame, and the output
  Shape packed_shape() const;  // a kept buffer

  // Inputs in the order of input_names: the seven frames then the seven kept buffers.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

  std::string take_notice() { return graphs_.take_notice(); }

 private:
  explicit TfixWindowEngine(const TfixFusedKey& key);
  std::expected<void, Refusal> try_out(const std::shared_ptr<SharedActivations>& shared);
  // The places of a window in the area, after the workspace that the blocks and the confidence share.
  TfixZone zone(void* after) const { return tfix_zone(key_.height, key_.width, net_->glued(), after); }
  std::expected<void, Refusal> chain(cudaStream_t stream, const TfixShape& shape, void* workspace) const;

  TfixFusedKey key_;
  std::unique_ptr<TfixNativeNet> net_;
  std::unique_ptr<tfix::Confidence> confidence_;
  tfix::Frames frames_;
  int sms_ = 1;
  std::int64_t work_bytes_ = 0, zone_bytes_ = 0;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_{"output"};
  std::shared_ptr<SharedActivations> area_;  // of the last call
  std::uint64_t area_generation_ = 0;
  // One graph per area: the window's addresses go through the table.
  static constexpr std::size_t kMaxGraphs = 4;
  FusedGraphs graphs_{kMaxGraphs, "fused TemporalFix"};
};

}  // namespace kirari::gpu::cuda
