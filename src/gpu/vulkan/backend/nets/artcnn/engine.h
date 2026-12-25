// ArtCNN by its own kernel (shaders/artcnn.comp), with the interface of a network's engine: one dispatch by
// frame, from the R'G'B' planes in float16 to those of the frame twice as large. The backend checks it on the
// card, then takes it instead of the graph (nets/artcnn/backend.cpp).
#pragma once

#include <array>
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
#include "gpu/vulkan/backend/nets/artcnn/plan.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "onnx/artcnn_native.h"

namespace kirari::gpu::vk {

// The key of an Artifact of this engine:
// "artcnn-vk:<height>x<width>:<kernel>:<ahead>:<strip>:<subgroup>:<rows>", the frame and what was checked on
// the card. Its path is the ONNX itself, which load reads again.
std::string artcnn_artifact_key(const artcnn::Frame& frame, const artcnn::Plan& plan);
// The frame of a key; nothing if it is that of another engine or unreadable.
std::optional<artcnn::Frame> artcnn_artifact_key_parse(std::string_view text);

class ArtcnnEngine final : public Engine {
 public:
  // Folds the weights and sends them to the card. plan: that of the frame. Refusal: FormatUnsupported (a luma
  // whose weights do not add up to 1), those of the pipeline and of the allocation.
  static std::expected<std::unique_ptr<ArtcnnEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const onnx::ArtcnnNative& net,
      const artcnn::Plan& plan, const artcnn::Frame& frame);

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }

  // The frame to the frame twice as large, recorded at the first pass of these two tensors, then replayed.
  // Refusal: InputMismatch (tensor of another type or shape), those of the recording and of the queue.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs);
  // The dispatch alone.
  std::expected<std::unique_ptr<Recording>, Refusal> record(const BufferView& source,
                                                            const BufferView& enlarged) const;

 private:
  struct Run {
    std::array<BufferView, 2> io{};
    std::unique_ptr<Recording> recording;
    void retire(RetiredRecordings& retired) { retired.retire(std::move(recording)); }
  };
  ArtcnnEngine(VkContext& context, MemoryAllocator& memory, Buffer weights);

  VkContext& context_;
  MemoryAllocator& memory_;
  Buffer weights_;
  const Pipeline* pipeline_ = nullptr;
  std::vector<std::byte> push_;
  std::array<std::uint32_t, 3> groups_{};
  Shape input_, output_;
  std::vector<std::string> inputs_, outputs_;
  RecordingSets<Run> runs_;
  RetiredRecordings retired_;
};

// What the card made of a small frame, against the computation in f32 on the processor (artcnn_forward).
struct ArtcnnCheck {
  double db = 0.0;     // PSNR, the peak being 1; −∞ for a value that is not finite
  double worst = 0.0;  // the largest difference
  // Above 60 dB a loss cannot be seen (tune/gate.h, kGateInvisibleDb). A border that would be wrong alone
  // hardly weighs on the PSNR: no value may be off by more than 4 levels out of 255 either.
  bool passes() const;
};
// The kernel of `plan` on a small frame that the gate draws (tune/gate.h), of two strips by two pieces: each
// border and each corner, at the parity of `frame`. Refusal: those of the engine, of the allocation and of
// the run.
std::expected<ArtcnnCheck, Refusal> check_artcnn(VkContext& context, MemoryAllocator& memory,
                                                 PipelineCache& pipelines, const onnx::ArtcnnNative& net,
                                                 const artcnn::Plan& plan, const artcnn::Frame& frame);

}  // namespace kirari::gpu::vk
