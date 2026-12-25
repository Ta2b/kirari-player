// Fused DistilDRBA on the Vulkan backend (kernels/spec/drba_fused.h): the four small networks of the split
// (the encoder and blocks 0 to 2, each a NetEngine) joined by the GLSL glue kernels
// (kernels/glsl/drba_fused_*.comp, port of the CUDA backend's kernels). The encoder takes one image at a
// time: those of the previous call that the next one starts from keep their encodings, in their slots of X_1
// and X_2 (gpu/image_ring.h). The head of each block is split (net/head_split.h): its fixed part, on the
// channels of the images and encodings, is a separate NetEngine, played once per pair. On a card with
// cooperative matrices, the first Conv of block 2 is computed by the glue on X_2 computed on the fly
// (drba_fused_glue_conv_matrix.comp, the hot path of the CUDA engine): the piece of block 2 starts from its
// output, without a separate fixed part; the sums of the fixed channels are kept in float from one instant to
// the next. Its final ConvTranspose is computed separately there by phases (drba_fused_project_matrix.comp,
// the projection of the CUDA engine): the piece stops at its input, F, written in Nhwc16. The interface is
// that of the whole DistilDRBA engine: two inputs "pair01" and "pair12" of 1 × 7 × H × W and one output of 1
// × 3 × H × W; or, motion variant, two outputs: the 1 × 4 flow and the 1 × 1 mask of the final warp. The
// intermediate buffers (X_k, Y_k) live in a buffer of the engine (drba_fused_layout).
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
#include "gpu/image_ring.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/backend/nets/step.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::vk {

// The key of an Artifact of this engine: "drba-fused-vk:<h>x<w>:<head>:<artifact0>|<artifact1>…", the
// artifacts of the pieces (full paths) in the order encoder, blocks 0 to 2 without the fixed part of their
// head, then these fixed parts; <head> is "colle-conv" when the glue computes the head of block 2 (no fixed
// part for it) and the projection its tail, "parties" otherwise.
struct DrbaFusedKey {
  int height = 0;
  int width = 0;
  std::vector<std::string> artifacts;
  bool glue_conv = false;
  friend bool operator==(const DrbaFusedKey&, const DrbaFusedKey&) = default;
};
std::string drba_fused_artifact_key(const DrbaFusedKey& key);
// Nothing if the key is that of another engine or unreadable.
std::optional<DrbaFusedKey> drba_fused_artifact_key_parse(std::string_view text);

// The first 57 channels of X_1 or X_2, in planes: the images of the trio and their encodings, each in its
// slot (drba_fused.glsl, drba_kept_plane).
struct DrbaKept {
  BufferView planes;
  std::uint32_t first = 0;  // the slot of image 0
};
// The glue of block k (drba_fused_glue.comp): X_k of height × width written in Nhwc16, its fixed channels
// into x_fixed, unless skip_fixed (another instant of the same images), the others into x_time.
Done record_drba_fused_glue(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                            int full_height, int full_width, bool skip_fixed, const BufferView& y,
                            const BufferView& pair01, const DrbaKept& kept, const BufferView& x_fixed,
                            const BufferView& x_time);
// The weights of the head of block 2 stored for drba_fused_glue_conv_matrix.comp (glue_conv_matrix): the 109
// channels of X_2 padded to 112, 48 outputs. Refusal: ShapeInvalid.
std::expected<RifeMatrixWeights, Refusal> drba_glue_conv_matrix(const net::ConvHead& head);
// The head of block 2 computed by the glue (drba_fused_glue_conv_matrix.comp) on X_2 of height × width,
// subgroups of subgroup_size (rife_fused_finish_matrix_subgroup): cold, the sums of the fixed channels
// computed and written into cache (otherwise read again); head, its output in Nhwc16.
Done record_drba_fused_glue_conv_matrix(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                        int full_height, int full_width, bool cold, const BufferView& y,
                                        const BufferView& pair01, const DrbaKept& kept,
                                        const BufferView& cache, const BufferView& head,
                                        const BufferView& weights, const BufferView& bias,
                                        std::uint32_t subgroup_size);
// The final ConvTranspose of block 2 through matrices (drba_fused_project_matrix.comp) on F of f_height ×
// f_width in Nhwc16 (channels channels, multiple of 16): the first kDrbaFusedReadChannels planes of y, of 2
// f_height × 2 f_width; weights and bias, rife_fused_tail_matrix; subgroups of subgroup_size
// (rife_fused_finish_matrix_subgroup).
Done record_drba_fused_project_matrix(PipelineCache& pipelines, Recorder& recorder, int f_height, int f_width,
                                      int channels, const BufferView& feature, const BufferView& y,
                                      const BufferView& weights, const BufferView& bias,
                                      std::uint32_t subgroup_size);
// Columns of the fixed sums cache: those of the head's output, rounded up to 16.
constexpr int drba_glue_conv_cache_width(int out_width) {
  return (out_width + 15) / 16 * 16;
}

class DrbaFusedEngine final : public Engine {
 public:
  // The loaded pieces (encoder, then one per block): checks their inputs and outputs against the split and
  // allocates the intermediate buffers. key.glue_conv: head and tail, the head and the tail of block 2 (read
  // from its ONNX), and subgroup, the subgroup size of the glue and of the matrix projection. Refusal:
  // InputMismatch, ShapeInvalid (head, tail), those of the allocation.
  static std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DrbaFusedKey& key,
      std::vector<std::unique_ptr<VulkanEngine>> pieces, const std::optional<net::ConvHead>& head = {},
      const std::optional<net::ConvTail>& tail = {}, std::uint32_t subgroup = 0);
  ~DrbaFusedEngine() override;
  DrbaFusedEngine(const DrbaFusedEngine&) = delete;
  DrbaFusedEngine& operator=(const DrbaFusedEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  // The next enqueue takes the same inputs again, only the instant has changed: the encoder and the fixed
  // parts of the heads are skipped.
  void next_times_only() override { ring_.announce_same(); }
  // The next enqueue starts from the last two images of the previous call: only its last one is encoded.
  void next_pair_follows() override { ring_.announce_follows(); }
  // The announcement forgotten: the backend refused the call before queuing the chain.
  void drop_hint() { ring_.drop_hint(); }
  int height() const { return height_; }
  int width() const { return width_; }
  // The calls by encoder work since creation (tests).
  using Ring = ImageRing<std::array<BufferView, 2>>;
  Ring::Counts encode_counts() const { return ring_.counts(); }

  // Submits the chain on queue: pre, encoder, post, block 0, glue, block 1, glue, block 2, end; each block
  // plays the fixed part of its head then its remainder. One output: the image; two: the flow and the mask.
  // Its recordings are made when a call first wants them, then replayed. Refusal: InputMismatch, those of the
  // recordings and of the queue.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs);

 private:
  DrbaFusedEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines)
      : context_(context),
        memory_(memory),
        pipelines_(pipelines),
        ring_(kernels::kDrbaFusedImages),
        starts_(context.destroyed(), kMaxSets),
        ends_(context.destroyed(), kMaxSets) {}
  // A step by the encoder's work (Ring::Encode) and the slot of image 0.
  using StepPerPass = std::array<std::array<Step, kernels::kDrbaFusedImages>, 3>;
  // What the calls on a pair of inputs replay: pre, then the glues of blocks 1 and 2.
  struct Start {
    std::array<BufferView, 2> io{};  // pair01, pair12
    std::array<StepPerPass, kernels::kDrbaFusedBlocks> steps;
    void retire(RetiredRecordings& retired) {
      for (StepPerPass& step : steps)
        for (auto& slots : step)
          for (Step& recording : slots) retired.retire(std::move(recording));
    }
  };
  // The end, for the inputs and the outputs.
  struct End {
    std::array<BufferView, 4> io{};  // pair01, pair12, output (or flow), mask
    Step step;
    void retire(RetiredRecordings& retired) { retired.retire(std::move(step)); }
  };
  static Step& step_of(StepPerPass& steps, const Ring::Pass& pass) {
    return steps[static_cast<std::size_t>(pass.encode)][pass.first];
  }
  // The chain on these tensors: pair01, pair12, output (or flow), mask.
  Done submit_chain(BackendQueue& queue, std::span<const BufferView, 4> io, bool motion);
  // The reduced images and the encodings of what the pass encodes, and the instant.
  Done submit_images(BackendQueue& queue, Start& start, const Ring::Pass& pass);
  // Block k: its glue (k ≥ 1), the fixed part of its head (unless the pass encodes nothing), its remainder.
  Done submit_block(BackendQueue& queue, Start& start, const Ring::Pass& pass, int k);
  Done record_pre(Recorder& recorder, std::span<const BufferView, 2> io, const Ring::Pass& pass) const;
  Done record_post(Recorder& recorder, const Ring::Pass& pass) const;
  // The glue of block k ≥ 1.
  Done record_glue(Recorder& recorder, const BufferView& pair01, const Ring::Pass& pass, int k) const;
  // Every kernel that a call records, on no tensor (PipelineCache::rehearse).
  Done record_all(Recorder& recorder) const;
  BufferView scratch(std::size_t offset, std::int64_t elements) const;
  // What is stored of X_k (kernels::drba_fused_stored), and Y_k.
  BufferView x_view(int k) const;
  BufferView y_view(int k) const;
  // key.glue_conv: the weights of the head of block 2, the fixed sums cache and the head's output; those of
  // its tail, and F.
  Done take_glue_conv(const net::ConvHead& head, std::uint32_t subgroup);
  Done take_projection(const net::ConvTail& tail);
  // The tail of block 2 (glue_conv_): Y_2 from F.
  Done record_projection(Recorder& recorder) const;
  // The end, preceded by the projection with glue_conv_; io, like End::io.
  Done record_finish(Recorder& recorder, std::span<const BufferView, 4> io, bool motion) const;
  // The glue that computes the head of block 2 (glue_conv_): cold, the sums of the fixed channels computed.
  Done record_glue_conv(Recorder& recorder, const BufferView& pair01, const DrbaKept& kept, bool cold) const;
  // The input of the fixed part of the head of block k, that of its remainder: in the planes of X_0, in
  // Nhwc16 for the others.
  BufferView fixed_view(int k) const;
  BufferView time_view(int k) const;

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  std::vector<std::unique_ptr<VulkanEngine>> pieces_;
  int height_ = 0;
  int width_ = 0;
  Ring ring_;  // of the slots of X_1 and X_2
  kernels::DrbaFusedLayout layout_;
  std::optional<Buffer> scratch_;
  // X_k (k ≥ 1) in Nhwc16, fixed channels (48 per pixel) and the following ones (64), written by the glue of
  // block k and read without a copy by the two parts of its head (net/build.h, nhwc_input); not those of a
  // block 2 whose head the glue computes.
  std::array<std::optional<Buffer>, kernels::kDrbaFusedBlocks> x_fixed_;
  std::array<std::optional<Buffer>, kernels::kDrbaFusedBlocks> x_time_;
  // The output of the fixed part of the head of block k, kept from one instant of the pair to the next.
  std::array<std::optional<Buffer>, kernels::kDrbaFusedBlocks> head_;
  // The head of block 2 computed by the glue (glue_conv_): weights and biases (the latter at
  // conv_bias_offset_), the sums of the fixed channels in float, kept from one instant to the next, and the
  // head's output (48 channels in Nhwc16), the input of the piece of block 2.
  bool glue_conv_ = false;
  std::uint32_t subgroup_ = 0;
  std::optional<Buffer> conv_params_;
  VkDeviceSize conv_bias_offset_ = 0;
  std::optional<Buffer> conv_cache_;
  std::optional<Buffer> conv_out_;
  // Its tail computed by the projection: weights and biases (the latter at project_bias_offset_), and F, the
  // output of the piece of block 2 in Nhwc16, which it reads.
  std::optional<Buffer> project_params_;
  VkDeviceSize project_bias_offset_ = 0;
  std::optional<Buffer> feature_;
  int feature_channels_ = 0;
  std::vector<std::string> inputs_{"pair01", "pair12"};
  std::vector<std::string> outputs_{"out"};
  static constexpr std::size_t kMaxSets = 16;
  RecordingSets<Start> starts_;
  RecordingSets<End> ends_;
  StepPerPass posts_;  // it only reads and writes what the engine stores
  RetiredRecordings retired_;
};

}  // namespace kirari::gpu::vk
