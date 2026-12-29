// ArtCNN by its own kernels (shaders/artcnn.comp, shaders/artcnn_matrix.glsl), with the interface of a
// network's engine: one dispatch by frame, from the R'G'B' planes in float16 to those of the frame twice as
// large. The backend checks it on the card, then takes it instead of the graph (nets/artcnn/backend.cpp).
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
#include "gpu/vulkan/backend/nets/artcnn/held.h"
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

// The key of an Artifact of this engine, "artcnn-vk:<height>x<width>:<cut>:<form>": the frame, its cut
// (artcnn::groups_of), and the form of the kernel (artcnn::Form::key) that was checked on the card. Its path
// is the ONNX itself, which load reads again.
struct ArtcnnKey {
  artcnn::Frame frame;
  std::uint32_t cut = 0;
  std::string form;
  friend bool operator==(const ArtcnnKey&, const ArtcnnKey&) = default;
};
std::string artcnn_artifact_key(const ArtcnnKey& key);
// Nothing if it is the key of another engine or unreadable.
std::optional<ArtcnnKey> artcnn_artifact_key_parse(std::string_view text);

class ArtcnnEngine final : public Engine {
 public:
  // Folds the weights and sends them to the card. cut: as for artcnn::groups_of. Refusal: FormatUnsupported
  // (a luma whose weights do not add up to 1, or bounds that the kernel does not have), those of the pipeline
  // and of the allocation.
  static std::expected<std::unique_ptr<ArtcnnEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const onnx::ArtcnnNative& net,
      const artcnn::Form& form, const artcnn::Frame& frame, std::uint32_t cut);
  // Another cut, for the recordings to come.
  void set_cut(std::uint32_t cut);
  static VkDeviceSize source_bytes(const artcnn::Frame& frame);
  static VkDeviceSize enlarged_bytes(const artcnn::Frame& frame);

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }

  // The frame to the frame twice as large, recorded at the first pass of these two tensors, then replayed.
  // Refusal: InputMismatch (tensor of another type or shape), those of the recording and of the queue.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs);
  // The dispatches alone.
  std::expected<std::unique_ptr<Recording>, Refusal> record(const BufferView& source,
                                                            const BufferView& enlarged) const;

 private:
  struct Run {
    std::array<BufferView, 2> io{};
    std::unique_ptr<Recording> recording;
    void retire(RetiredRecordings& retired) { retired.retire(std::move(recording)); }
  };
  // The push constants of the kernels (Frame in artcnn_group.glsl and in artcnn_matrix.glsl), whose cut the
  // matrix units read in the number of groups instead.
  using Push = artcnn::HeldKernels::Numbers;
  ArtcnnEngine(VkContext& context, MemoryAllocator& memory, const artcnn::Form& form,
               const artcnn::Frame& frame);
  std::expected<void, Refusal> prepare(PipelineCache& pipelines, const onnx::ArtcnnNative& net);

  VkContext& context_;
  MemoryAllocator& memory_;
  std::optional<Buffer> weights_;            // of the single dispatch,
  const Pipeline* pipeline_ = nullptr;       // and its pipeline;
  std::optional<artcnn::HeldKernels> held_;  // or the kernels on held weights
  artcnn::Form form_;
  artcnn::Frame frame_;
  Shape input_, output_;
  Push push_;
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
// The kernel on a small frame that the gate draws (tune/gate.h), with each border and each corner, at the
// parity of `frame` (artcnn::sample_of). Refusal: those of the engine, of the allocation and of the run.
std::expected<ArtcnnCheck, Refusal> check_artcnn(VkContext& context, MemoryAllocator& memory,
                                                 PipelineCache& pipelines, const onnx::ArtcnnNative& net,
                                                 const artcnn::Form& form, const artcnn::Frame& frame);

}  // namespace kirari::gpu::vk
