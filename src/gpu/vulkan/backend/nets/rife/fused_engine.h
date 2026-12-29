// Fused RIFE on the Vulkan backend (kernels/spec/rife_fused.h): the six small networks of the split (the
// encoder and the blocks, low-resolution convolutions, each a NetEngine) joined by the GLSL glue kernels
// (kernels/glsl/rife_fused_*.comp). The interface is that of the whole RIFE: one 1 × 11 × H × W input
// (rife_input) and one 1 × 3 × H × W output, or, for the motion variant, the 1 × 4 × H × W flow and the 1 × 1
// × H × W mask. What works at full resolution no longer goes through the graph's operators one by one
// (Resize, Split, Mul, Add, GridSample, Concat…): three kernels per pair instead of some twenty dispatches,
// which sample the images and the flows through the texture units (nets/rife/textures.h). The encoder takes
// one image at a time, stored with its encoding in a slot of the engine (gpu/image_ring.h): the pair's still
// serve another instant (next_times_only), and B's becomes A's at the next pair (next_pair_follows), where it
// is.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/cadence.h"
#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/image_ring.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/rife/encoder.h"
#include "gpu/vulkan/backend/nets/rife/ends.h"
#include "gpu/vulkan/backend/nets/rife/glue.h"
#include "gpu/vulkan/backend/nets/rife/held.h"
#include "gpu/vulkan/backend/nets/rife/textures.h"
#include "gpu/vulkan/backend/nets/step.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/backend/sched/stage_clock.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk {

// The key of an Artifact of this engine:
// "rife-fused-vk:<h>x<w>:<image|motion|image-cubic>:<d0,d1…>:<fin|fin-fondue|fins-fondues>:<artifact0>|
// <artifact1>…", the artifacts of the pieces (full paths) in the order encoder, blocks 0 to N-1; with
// matrix_blocks, the blocks alone.
struct RifeFusedKey {
  int height = 0;
  int width = 0;
  bool motion = false;
  kernels::RifeWarp warp = kernels::RifeWarp::Bilinear;  // the image's warp ("image-cubic" output)
  kernels::RifeFusedPlan plan;
  std::vector<std::string> artifacts;
  bool fused_tail =
      false;  // the last piece stops at F, the end computes its ConvTranspose (without matrices)
  // Every piece stops at F (Nhwc16), the input of its final ConvTranspose, that one kernel computes with the
  // texels that the glues sample: through matrices (nets/rife/ends.h), or on the cards whose registers hold
  // the weights (nets/rife/held.h). "fins-fondues" in the key.
  bool fused_ends = false;
  // The blocks through matrices, with their ends: the head of every block is computed in its glue too
  // (rife_glue_conv_block). The encoder is not a piece: one kernel makes it (nets/rife/encoder.h).
  // "fin-matrices" in the key.
  bool matrix_blocks = false;
  // The artifact of block 0.
  std::size_t first_block() const { return matrix_blocks ? 0 : 1; }
  friend bool operator==(const RifeFusedKey&, const RifeFusedKey&) = default;
};
std::string rife_fused_artifact_key(const RifeFusedKey& key);
// Nothing if the key is that of another engine or unreadable.
std::optional<RifeFusedKey> rife_fused_artifact_key_parse(std::string_view text);

// The outputs Y_0 to Y_{N-2}, which the glues need, written by their piece stored by phase
// (net/head_split.h, output_by_phase, groups of kRifeYPhaseGroup): for pixel (y, x) of Y, at pixel (y >> 1, x
// >> 1) of F, the spatial phase 2 (y & 1) + (x & 1), then for each phase p of the DepthToSpace (CRD, 2) its
// 13 channels 4 c + p, padded to 16. 64 FP16 values per pixel of Y.
constexpr int kRifeYPhaseGroup = 16;
constexpr std::int64_t kRifeYHalves = std::int64_t{4} * kRifeYPhaseGroup;

// The glue kernels, recorded as is (the engine; the tests against kernels/ref/rife_fused.h). FP16 tensors
// with the shapes of the split: input 11 planes, X_k, Y_k; textures, the images that the kernels exchange,
// image A in slot first.

// An image (3 planes) and its encoding (4) stored into a slot of textures.
Done record_rife_fused_pack(PipelineCache& pipelines, Recorder& recorder, const RifeTextures& textures,
                            unsigned slot, const BufferView& image, const BufferView& encode);
// What a block found, from its Y stored by phase (kRifeYHalves), into table.
Done record_rife_fused_tables(PipelineCache& pipelines, Recorder& recorder, const BlockTable& table,
                              const BufferView& y);
// The input of block 0, from the images. hwc: stored in Nhwc16 (kernels::rife_fused_nhwc16_pitch), otherwise
// in planes.
Done record_rife_fused_entry(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                             const BufferView& input, const RifeTextures& textures, unsigned first,
                             const BufferView& x0, bool hwc = false);
// The input of block k ≥ 1: the glue reads the instant in input, the images and the tables of blocks 0 to
// k-1.
Done record_rife_fused_glue(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                            int k, const BufferView& input, const RifeTextures& textures, unsigned first,
                            const BufferView& xk, bool hwc = false);
// What the end writes: the image (3 planes, warp: how it warps), or, motion, the flow (4 planes) and the
// mask.
struct RifeEnd {
  bool motion = false;
  kernels::RifeWarp warp = kernels::RifeWarp::Bilinear;
  BufferView first;
  BufferView mask;
};
// The end, from Y of the last block in planes (52 channels, or its first kRifeLastYChannels) and from the
// flows of the blocks before it.
Done record_rife_fused_finish(PipelineCache& pipelines, Recorder& recorder, const BufferView& input,
                              const RifeTextures& textures, const BufferView& y_last, const RifeEnd& end);

// The block whose glue also computes the first Conv, without writing X_k; its piece is built without its head
// (net/build.h, head_dropped). Through matrices (matrix_blocks, RifeFusedKey), every one (nets/rife/glue.h).
// In FMA (rife_fused_glue_conv.comp), the last one alone, at full resolution (134 MB of X at 1920 × 1088):
// with the second-to-last one too, RIFE 4.25 takes 0.6 ms more per image (L4 at 900 MHz, 1080p).
constexpr bool rife_glue_conv_block(const kernels::RifeFusedPlan& plan, int k, bool matrix_blocks = false) {
  if (k < 0 || k >= plan.blocks) return false;
  return matrix_blocks || (k == plan.blocks - 1 && plan.reduce[static_cast<std::size_t>(k)] == 1);
}
// The channels of Y of the last block that the end reads: flow and mask, at the four phases of the
// DepthToSpace (channels 4c + p for c = 0 to 4). The end computes them itself, from F
// (rife_fused_finish_conv.comp): the piece of the last block is built without its final ConvTranspose
// (net/build.h, tail_dropped).
constexpr int kRifeLastYChannels = 4 * (kernels::kFusedFlowChannels + 1);

// The weights of a head, stored for rife_fused_glue_conv.comp (28 input channels, 16 or 32 outputs).
// Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> rife_glue_conv_params(const net::ConvHead& head);
// The weights of the tail (its kRifeLastYChannels outputs), stored for rife_fused_finish_conv.comp: per point
// class (y & 3, x & 3) and tap. Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> rife_fused_tail_params(const net::ConvTail& tail);
// The weights of the tail stored for rife_fused_finish_matrix.comp: B of each phase of Y and each tap,
// [phase][tap][channel of F, padded to a multiple of 16][32 channels of Y, the first kRifeLastYChannels
// non-zero], and the biases of the 32 channels. Refusal: ShapeInvalid.
std::expected<KernelWeights, Refusal> rife_fused_tail_matrix(const net::ConvTail& tail);
// The weights of a 3 × 3 head stored for DistilDRBA's matrix glue: B of each tap, [tap ky·3 + kx][input
// channel, padded to padded_in with zero weights][output], then the biases repeated over 16 rows and the
// negative slope (one vec4). The caller checks the shape (drba_glue_conv_matrix).
KernelWeights glue_conv_matrix(const net::ConvHead& head, std::size_t padded_in);
// The subgroup size required by rife_fused_finish_matrix.comp on target: 32 if the device allows requiring
// it; 0, the matrix end does not run there (its sums hold four subgroups per group).
std::uint32_t rife_fused_finish_matrix_subgroup(const net::Target& target);
// The subgroup size of the glue kernels on cooperative matrices of fused RIFE and DistilDRBA; 0: the device
// plays their FMA twins. Unlike the layers, which the autotuner and the gate check, nothing compares their
// output in playback: only an identified family takes them (Target::matrix_first).
std::uint32_t fused_glue_matrix_subgroup(const net::Target& target);
// The final ConvTranspose of the last block and the end, fused: feature, F at h/4 × w/4 in Nhwc16
// (kernels::rife_fused_nhwc16_pitch); tail, rife_fused_tail_params.
Done record_rife_fused_finish_conv(PipelineCache& pipelines, Recorder& recorder, const BufferView& input,
                                   const RifeTextures& textures, const BufferView& feature,
                                   const TakenWeights& tail, const RifeEnd& end);
// The same on cooperative matrices (rife_fused_finish_matrix.comp), subgroups of subgroup_size
// (rife_fused_finish_matrix_subgroup), for the frame: tail, rife_fused_tail_matrix. The motion variant has
// its own (nets/rife/ends.h).
Done record_rife_fused_finish_matrix(PipelineCache& pipelines, Recorder& recorder, const BufferView& input,
                                     const RifeTextures& textures, const BufferView& feature,
                                     const TakenWeights& tail, const RifeEnd& end,
                                     std::uint32_t subgroup_size);

// The glue and the first Conv of block k (rife_glue_conv_block): head, its output in Nhwc16 (COUT × h/2 ×
// w/2); weights, rife_glue_conv_params.
Done record_rife_fused_glue_conv(PipelineCache& pipelines, Recorder& recorder,
                                 const kernels::RifeFusedPlan& plan, int k, const BufferView& input,
                                 const RifeTextures& textures, unsigned first, const TakenWeights& weights,
                                 const BufferView& head);

// The layers that the engine computes itself, that the pieces do not have, read from their ONNX.
struct RifeFusedLayers {
  std::vector<net::ConvHead> heads;           // of each block rife_glue_conv_block, in order
  std::optional<net::ConvTail> tail;          // the final ConvTranspose of the last block
  std::vector<net::ConvTail> block_tails;     // those of blocks 0 to N-2, in order (RifeFusedKey::fused_ends)
  std::optional<net::ConvTail> encoder_tail;  // that of the encoder, when it is a piece (likewise)
  std::optional<net::ConvEncoder> encoder;    // RifeFusedKey::matrix_blocks
};

class RifeFusedEngine final : public Engine {
 public:
  // The sets of tensors whose recordings are kept: in motion, two inputs × one motion per output of a pair
  // with strong motion, plus those of the middle.
  static constexpr std::size_t kMaxSets = (2 * core::kMaxInstantsPerPair) + 4;

  // The loaded pieces (RifeFusedKey::artifacts) and the layers that they do not have: checks their inputs and
  // outputs against the split and allocates what they exchange. target: the device, which says whether the
  // layers that the engine computes are on its cooperative matrices (fused_glue_matrix_subgroup), and how.
  // Refusal: InputMismatch (piece of unexpected shape), ShapeInvalid (a split that the tables do not hold:
  // rife_tables_hold), those of the allocation.
  static std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const RifeFusedKey& key,
      std::vector<std::unique_ptr<VulkanEngine>> pieces, const RifeFusedLayers& layers,
      const net::Target& target);
  ~RifeFusedEngine() override;
  RifeFusedEngine(const RifeFusedEngine&) = delete;
  RifeFusedEngine& operator=(const RifeFusedEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  bool motion() const { return motion_; }
  // The next enqueue takes the same input again, only the instant has changed: the encoder is skipped.
  void next_times_only() override { ring_.announce_same(); }
  // The next enqueue takes the previous call's B as A: only the new B goes through the encoder.
  void next_pair_follows() override { ring_.announce_follows(); }
  // The announcement forgotten: the backend refused the call before queuing the chain.
  void drop_hint() { ring_.drop_hint(); }
  int height() const { return height_; }
  int width() const { return width_; }
  // The calls by encoder work since creation (tests: both images when cold, one when the pair follows, none
  // for another instant).
  using Ring = ImageRing<BufferView>;
  Ring::Counts encode_counts() const { return ring_.counts(); }

  // Submits the chain on queue, in order: encoder, input of block 0, block 0, glue, block 1… then the end.
  // Its recordings are made when a call first wants them, then replayed. Refusal: InputMismatch (tensor of
  // unexpected type or shape), those of the recordings and of the queue. Its steps go to the clock, which may
  // be null.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, StageClock* clock, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs);

 private:
  RifeFusedEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines,
                  RifeTextures textures)
      : context_(context),
        memory_(memory),
        pipelines_(pipelines),
        textures_(std::move(textures)),
        ring_(kernels::kFusedImages),
        starts_(context.destroyed(), kMaxSets),
        ends_(context.destroyed(), kMaxSets) {}
  // What the calls on an input replay: its images stored into the slots, then the input of each block (that
  // of block 0, the glues of the others).
  struct Start {
    std::array<BufferView, 1> io{};
    std::array<std::array<Step, kernels::kFusedImages>, kernels::kFusedImages> images;  // [image][slot]
    std::array<std::array<Step, kernels::kFusedMaxBlocks>, kernels::kFusedImages>
        blocks;                                     // [slot of A][block]
    std::array<Step, kernels::kFusedImages> chain;  // the blocks with their layers, by slot of A
    void retire(RetiredRecordings& retired) {
      for (auto& slots : images)
        for (Step& step : slots) retired.retire(std::move(step));
      for (auto& steps : blocks)
        for (Step& step : steps) retired.retire(std::move(step));
      for (Step& step : chain) retired.retire(std::move(step));
    }
  };
  // The end, for an input and the outputs: the image, or the flow and the mask.
  struct End {
    std::array<BufferView, 3> io{};
    Step step;
    void retire(RetiredRecordings& retired) { retired.retire(std::move(step)); }
  };

  Done take(TakenWeights& taken, const std::expected<KernelWeights, Refusal>& host, int channels);
  Done take_head(int k, const net::ConvHead& head, const net::Target& target);
  Done take_tail(int k, const net::ConvTail& tail, const net::Target& target);
  // The pieces of the blocks against the split (create), and the weights that they left to the engine.
  Done take_blocks(const RifeFusedKey& key, std::span<const std::unique_ptr<VulkanEngine>> pieces,
                   const RifeFusedLayers& layers, const net::Target& target);
  // The encoder: a kernel, or a piece and the kernel of its end.
  Done take_encoder(std::span<const std::unique_ptr<VulkanEngine>> pieces, const RifeFusedLayers& layers,
                    const net::Target& target);
  // The layouts of the pieces: X_k read in Nhwc16 or in planes. Refusal: InputMismatch, an F outside Nhwc16
  // (net/build.h, nhwc_output).
  Done read_layouts();
  // The work buffer.
  Done allocate();
  // The chain on these tensors: input, then the image, or the flow and the mask.
  Done submit_chain(BackendQueue& queue, StageClock* clock, const BufferView& input,
                    std::span<const BufferView> outputs);
  // The images that the pass encodes, each into its slot.
  Done submit_images(BackendQueue& queue, StageClock* clock, Start& start, const Ring::Pass& pass);
  // The blocks, each after its glue, image A in slot first; what each found, into the tables.
  Done submit_blocks(BackendQueue& queue, StageClock* clock, Start& start, unsigned first);
  // The same in a single recording: a card empties itself between two of them.
  Done record_blocks(Recorder& recorder, const BufferView& input, unsigned first);
  // An image into its slot, with its encoding, or its features, that the encoder's piece left in the work
  // buffer if there is one.
  Done record_image(Recorder& recorder, unsigned slot, const BufferView& planes);
  // The input of block k, image A in slot first.
  Done record_block_input(Recorder& recorder, const BufferView& input, unsigned first, int k);
  // The glue and the head of block k.
  Done record_head(Recorder& recorder, const BufferView& input, unsigned first, int k);
  // What block k < N-1 found, into its table.
  Done record_found(Recorder& recorder, int k);
  Done record_finish(Recorder& recorder, const BufferView& input, std::span<const BufferView> outputs);
  // found_, once and for all: neither the input nor the outputs of a call enter it.
  Done make_found();
  // Every kernel that a call records, on no tensor (PipelineCache::rehearse).
  Done record_all(Recorder& recorder);
  // Image image of an input: its 3 planes.
  BufferView image_view(const BufferView& input, unsigned image) const;
  static Done submit_net(BackendQueue& queue, VulkanEngine& piece, const BufferView& in,
                         const BufferView& out);

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  RifeTextures textures_;
  std::vector<std::unique_ptr<VulkanEngine>> pieces_;
  std::size_t first_block_ = 1;  // of pieces_
  kernels::RifeFusedPlan plan_;
  int height_ = 0;
  int width_ = 0;
  bool motion_ = false;
  kernels::RifeWarp warp_ = kernels::RifeWarp::Bilinear;
  // The subgroup size of the kernels on cooperative matrices; 0, their FMA twins.
  std::uint32_t matrix_subgroup_ = 0;
  // X_k read in Nhwc16 by the head of block k (the build took it, net/build.h, nhwc_input).
  std::array<bool, kernels::kFusedMaxBlocks> x_hwc_{};
  std::array<TakenWeights, kernels::kFusedMaxBlocks> heads_;
  std::array<EntryCut, kernels::kFusedMaxBlocks> glue_cuts_{};   // through matrices
  std::array<RifeEndCut, kernels::kFusedMaxBlocks> end_cuts_{};  // likewise
  std::array<TakenWeights, kernels::kFusedMaxBlocks> tails_;
  // Without matrices, the kernels that keep their weights in registers, where the device takes them
  // (nets/rife/held.h): the glue of the last block, the ends.
  std::optional<RifeHeldGlueCut> held_glue_;
  std::array<std::optional<RifeHeldEndCut>, kernels::kFusedMaxBlocks> held_ends_;
  TakenWeights encoder_;  // whole, or its end when it is a piece
  RifeEncoderCut encoder_cut_;
  std::uint32_t encoding_groups_ = 0;
  // What the pieces read, then what they write. They run one after the other, each after the kernels that use
  // up what the one before it left: one area for all their inputs, one for all their outputs.
  std::optional<Buffer> work_;
  VkDeviceSize outputs_at_ = 0;
  BufferView area(VkDeviceSize offset, std::int64_t elements) const;
  // X_k, or the output of its head when the glue computes it.
  std::int64_t input_elements(int k) const;
  // F when another kernel computes the final ConvTranspose. Otherwise Y: by phase, or for the last block its
  // kRifeLastYChannels in planes.
  std::int64_t output_elements(int k) const;
  std::int64_t encode_elements() const;
  std::vector<std::string> inputs_{"input"};
  std::vector<std::string> outputs_;
  Ring ring_;  // of the slots of textures_
  RecordingSets<Start> starts_;
  RecordingSets<End> ends_;
  RetiredRecordings retired_;
  // Destroyed before what they bind (each waits for its end).
  std::array<Step, kernels::kFusedMaxBlocks> found_;
};

}  // namespace kirari::gpu::vk
