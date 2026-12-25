// Fused TemporalFix on the Vulkan backend (kernels/spec/tfix_fused.h, docs/temporalfix.md): the two engines
// of the encoder cache, with the interface of the CUDA backend's (gpu/nvidia/nets/tfix/tfix_fused_engine.h),
// which the stage does not tell apart.
//
// - The encoder: a work image (1 × 3) → its kept buffer (1 × P planes): at half size the 2 × 2 averaged
//   image, then the features (the encoder's piece, a Vulkan engine), then the three pyramid levels.
// - The window: seven work images ("input_0" to "input_6") and their seven kept buffers ("features_0" to
//   "features_6") → the stabilized middle image. The six supports go in a batch of six through the three
//   blocks and the head (four Vulkan engines), joined by the tfix_fused_*.comp kernels; the intermediate
//   buffers live in the engine's buffer (kernels::tfix_layout, in planes, the inputs that the Convs read in
//   Nhwc16 stored per pixel).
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
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::vk {

// The key of an Artifact of this engine: "tfix-fused-vk:<encoder|window>:<w>x<h>:<half|full>:<a0>|<a1>…", the
// network's size and the artifacts of the pieces (full paths, in the order of the manifest).
struct TfixFusedKey {
  bool window = false;
  int height = 0;  // the network
  int width = 0;
  bool half = false;
  std::vector<std::string> artifacts;
};
std::string tfix_fused_artifact_key(const TfixFusedKey& key);
// Nothing if the key is that of another engine or unreadable.
std::optional<TfixFusedKey> tfix_fused_artifact_key_parse(std::string_view text);

// The input and the output of a piece (batch of 1 for the encoder, of 6 supports for the window), in planes:
// the contract of the build and of the load.
struct TfixPieceDims {
  std::array<std::int64_t, 4> input{};
  std::array<std::int64_t, 4> output{};
};
TfixPieceDims tfix_piece_dims(bool window, int piece, int height, int width);

class TfixFusedEngine final : public Engine {
 public:
  // The kernel recordings kept: of the encoder, per (image, kept buffer) pair; of the window, per set of
  // inputs and output, which rotate at their own pace (net::NetEngine::kMaxRecordings).
  static constexpr std::size_t kMaxSteps = 40;

  // The loaded pieces (the encoder alone, or the three blocks and the head): checks their shapes and
  // allocates the engine's buffer. Refusal: InputMismatch (piece of unexpected shape), those of the
  // allocation.
  static std::expected<std::unique_ptr<TfixFusedEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const TfixFusedKey& key,
      std::vector<std::unique_ptr<VulkanEngine>> pieces);
  ~TfixFusedEngine() override;
  TfixFusedEngine(const TfixFusedEngine&) = delete;
  TfixFusedEngine& operator=(const TfixFusedEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  bool window() const { return window_; }

  // The encoder: the work image → the kept buffer. The window: the seven images then the seven kept buffers →
  // the middle image. The kernel recordings are made at the first pass of these tensors, then replayed.
  // Refusal: InputMismatch (tensor of unexpected type or shape), those of the recordings and of the queue.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs);

 private:
  TfixFusedEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines)
      : context_(context), memory_(memory), pipelines_(pipelines), steps_(context.destroyed(), kMaxSteps) {}
  // The window's kernels for these fourteen inputs and this output: X0, glue of levels 1 and 2, input of the
  // head, blend (and at half size the transfer onto the whole image).
  struct Steps {
    std::array<BufferView, 15> io{};  // the encoder: the image and the kept buffer, the rest null
    std::vector<std::unique_ptr<Recording>> steps;
    void retire(RetiredRecordings& retired) {
      for (auto& step : steps) retired.retire(std::move(step));
    }
  };
  std::expected<Steps*, Refusal> steps_for(std::span<const BufferView> io);
  std::expected<std::unique_ptr<Steps>, Refusal> make_window_steps(std::span<const BufferView> io);
  std::expected<std::unique_ptr<Steps>, Refusal> make_encoder_steps(std::span<const BufferView> io);
  std::expected<void, Refusal> enqueue_encoder(BackendQueue& queue, const BufferView& rgb,
                                               const BufferView& packed);
  std::expected<void, Refusal> enqueue_window(BackendQueue& queue, std::span<const BufferView> io);
  BufferView zone(std::size_t offset, std::int64_t elements) const;

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  std::vector<std::unique_ptr<VulkanEngine>> pieces_;
  bool window_ = false;
  int height_ = 0;  // the network
  int width_ = 0;
  bool half_ = false;
  kernels::TfixLayout layout_;
  // The inputs of the pieces read in Nhwc16 (the build took them, net/build.h): bit i for piece i
  // (kernels::tfix_layout, X_b then the head).
  unsigned hwc_ = 0;
  std::optional<Buffer> zone_;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_;
  RecordingSets<Steps> steps_;
  RetiredRecordings retired_;
};

}  // namespace kirari::gpu::vk
