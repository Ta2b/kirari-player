// Fused TemporalFix on the Vulkan backend (kernels/spec/tfix_fused.h, docs/temporalfix.md): the two engines
// of the encoder cache, with the interface of the CUDA backend's (gpu/nvidia/nets/tfix/tfix_fused_engine.h),
// which the stage does not tell apart. The kernels around the convolutions are in steps.h.
//
// - The encoder: a work image (1 × 3) → its kept buffer, and the images beside it that a flow moves
//   (frames.h): the image that the network sees, averaged by fours at half size, and its features, from one
//   kernel (encoder.h) or from the encoder's piece, a Vulkan engine; then their three levels.
// - The window: seven work images ("input_0" to "input_6") and their seven kept buffers ("features_0" to
//   "features_6") → the stabilized middle image. The six supports go in a batch of six through the three
//   blocks (three Vulkan engines, blocks 1 and 2 after a kernel that makes their input and their first Conv,
//   entry.h, where one runs), then through the head: a kernel (head.h), or a fourth engine, which takes them
//   one after the other. What lies between them is in the engine's zone (kernels::tfix_layout, in planes,
//   the inputs that the Convs read in Nhwc16 stored per pixel).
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
#include "gpu/vulkan/backend/nets/encoder.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/tfix/entry.h"
#include "gpu/vulkan/backend/nets/tfix/frames.h"
#include "gpu/vulkan/backend/nets/tfix/head.h"
#include "gpu/vulkan/backend/nets/tfix/steps.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/backend/sched/stage_clock.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::vk {

// The key of an Artifact of this engine:
// "tfix-fused-vk:<encoder|window|window-entries>:<w>x<h>:<half|full>:<a0>|<a1>…", the network's size and the
// artifacts of the pieces (full paths, in the order of the manifest). A window without the last one, the
// head, computes it with its own kernel; one with entries, the first Conv of blocks 1 and 2; an encoder
// without any, the whole of it.
struct TfixFusedKey {
  bool window = false;
  bool own_entries = false;
  int height = 0;  // the network
  int width = 0;
  bool half = false;
  std::vector<std::string> artifacts;
  bool own_head() const { return window && artifacts.size() == kernels::kTfixLevels; }
  bool own_encoder() const { return !window && artifacts.empty(); }
};
std::string tfix_fused_artifact_key(const TfixFusedKey& key);
// Nothing if the key is that of another engine or unreadable.
std::optional<TfixFusedKey> tfix_fused_artifact_key_parse(std::string_view text);

// The input and the output of a piece (batch of 1 for the encoder, of 6 supports for the window), in planes:
// the contract of the build, and of the load under the key's own_entries.
struct TfixPieceDims {
  std::array<std::int64_t, 4> input{};
  std::array<std::int64_t, 4> output{};
};
TfixPieceDims tfix_piece_dims(bool window, int piece, int height, int width, bool own_entries = false);

// The layers that kernels of the engine compute, read from its pieces.
struct TfixFusedLayers {
  net::ConvTraits encoder;                          // under own_encoder()
  std::array<net::ConvHead, kTfixEntries> entries;  // under own_entries: blocks 1 and 2
  net::ConvConfidence head;                         // under own_head()
};

class TfixFusedEngine final : public Engine {
 public:
  // The kernel recordings kept: of the encoder, per (image, kept buffer) pair; of the window, per set of
  // inputs and output, which rotate at their own pace (net::NetEngine::kMaxRecordings).
  static constexpr std::size_t kMaxSteps = 40;

  // The loaded pieces (the encoder's, or the three blocks and the head): checks their shapes and
  // allocates the engine's buffer. frames: the images that the two engines share. Refusal: InputMismatch
  // (piece of unexpected shape, layer outside the kernels), those of the allocation.
  static std::expected<std::unique_ptr<TfixFusedEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, TfixFrames& frames,
      const TfixFusedKey& key, std::vector<std::unique_ptr<VulkanEngine>> pieces,
      const TfixFusedLayers& layers, const net::Target& target);
  ~TfixFusedEngine() override;
  TfixFusedEngine(const TfixFusedEngine&) = delete;
  TfixFusedEngine& operator=(const TfixFusedEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  bool window() const { return window_; }

  // The encoder: the work image → the kept buffer. The window: the seven images then the seven kept buffers →
  // the middle image. The kernel recordings are made at the first pass of these tensors, then replayed.
  // Refusal: InputMismatch (tensor of unexpected type or shape), those of the recordings and of the queue.
  // clock: that of the steps, which their timestamps slow down; null outside a profile by dispatch.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, StageClock* clock, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs);

 private:
  TfixFusedEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, TfixFrames& frames)
      : context_(context),
        memory_(memory),
        pipelines_(pipelines),
        frames_(frames),
        steps_(context.destroyed(), kMaxSteps) {}
  // What goes between the pieces, for these inputs and this output. The encoder: before its piece, then after
  // it, or all at once without it. The window: before each block, before the head for each support, or the
  // head itself with what comes before it, then the blend.
  struct Steps {
    std::array<BufferView, 15> io{};  // the encoder: the image and the kept buffer, the rest null
    std::vector<std::unique_ptr<Recording>> steps;
    void retire(RetiredRecordings& retired) {
      for (auto& step : steps) retired.retire(std::move(step));
    }
  };
  // The layers that the kernels of the engine compute.
  Done take_layers(const TfixFusedKey& key, const TfixFusedLayers& layers, const net::Target& target);
  // The zone and the images of the engine alone.
  Done allocate();
  std::expected<Steps*, Refusal> steps_for(std::span<const BufferView> io);
  std::expected<std::unique_ptr<Steps>, Refusal> make_steps(std::span<const BufferView> io);
  Done add_encoder_steps(Steps& steps);
  Done add_window_steps(Steps& steps);
  Done submit_encoder(BackendQueue& queue, StageClock* clock, std::span<const BufferView> io);
  Done submit_window(BackendQueue& queue, StageClock* clock, std::span<const BufferView> io);
  // The confidence of the supports, by the recordings `steps`.
  Done submit_head(BackendQueue& queue, StageClock* clock, std::span<const std::unique_ptr<Recording>> steps);
  Done submit_piece(BackendQueue& queue, std::size_t piece, const BufferView& in, const BufferView& out);
  BufferView zone(std::size_t offset, std::int64_t elements) const;

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  TfixFrames& frames_;
  std::vector<std::unique_ptr<VulkanEngine>> pieces_;
  bool window_ = false;
  TfixSize size_;
  kernels::TfixLayout layout_;  // of the window
  // The inputs of the pieces read in Nhwc16 (the build took them, net/build.h): bit i for piece i
  // (kernels::tfix_layout, X_b then the head, or kTfixOwnHead).
  unsigned hwc_ = 0;
  // Of its own encoder, of its own head, and of its own entries: blocks 1 and 2.
  TakenWeights encoder_;
  EncoderCut encoder_cut_;
  TakenWeights head_;
  TfixHeadCut head_cut_;
  std::array<TakenWeights, kTfixEntries> entries_;
  std::array<TfixEntryCut, kTfixEntries> entry_cuts_;
  std::optional<TfixFound> found_;
  // Of the encoder: the features that its piece returns, then at half size the image that it reads; nothing
  // without a piece.
  std::optional<Buffer> zone_;
  // Of the encoder, these features; of the window at half size, what it changes in the network's image.
  std::optional<ImageSet> texels_;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_;
  RecordingSets<Steps> steps_;
  RetiredRecordings retired_;
};

}  // namespace kirari::gpu::vk
