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
#include "gpu/vulkan/backend/nets/rife/textures.h"
#include "gpu/vulkan/backend/nets/step.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk {

// The key of an Artifact of this engine:
// "rife-fused-vk:<h>x<w>:<image|motion|image-cubic>:<d0,d1…>:<fin|fin-fondue>:<artifact0>|<artifact1>…", the
// artifacts of the pieces (full paths) in the order encoder, blocks 0 to N-1.
struct RifeFusedKey {
  int height = 0;
  int width = 0;
  bool motion = false;
  kernels::RifeWarp warp = kernels::RifeWarp::Bilinear;  // the image's warp ("image-cubic" output)
  kernels::RifeFusedPlan plan;
  std::vector<std::string> artifacts;
  bool fused_tail =
      false;  // the last piece stops at F, the end computes its ConvTranspose (without matrices)
  // The blocks through matrices (with the matrix end): the pieces of blocks 0 to N-2 also stop at F (Nhwc16),
  // their final ConvTranspose done separately (rife_fused_project_matrix), and the head of the second-to-last
  // block, reduced by 2, is computed in its glue (rife_glue_conv_block); "fin-matrices" in the key.
  bool matrix_blocks = false;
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
// What block k < N-1 found, from its Y stored by phase (kRifeYHalves), into the table of its reduction.
Done record_rife_fused_tables(PipelineCache& pipelines, Recorder& recorder,
                              const kernels::RifeFusedPlan& plan, int k, const RifeTextures& textures,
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

// The block whose glue also computes the first Conv (rife_fused_glue_conv.comp), without writing X_k: the
// last one, at full resolution (134 MB of X at 1920 × 1088). Its piece is built without its head
// (net/build.h, head_dropped). The second-to-last, at half resolution (33 MB), only through matrices
// (matrix_blocks, RifeFusedKey): in FMA, RIFE 4.25 takes 0.6 ms more per image (L4 at 900 MHz, 1080p).
constexpr bool rife_glue_conv_block(const kernels::RifeFusedPlan& plan, int k, bool matrix_blocks = false) {
  const int last = plan.blocks - 1;
  if (k < 1 || k > last) return false;
  const int d = plan.reduce[static_cast<std::size_t>(k)];
  return (k == last && d == 1) || (matrix_blocks && k == last - 1 && d == 2);
}
// The channels of Y of the last block that the end reads: flow and mask, at the four phases of the
// DepthToSpace (channels 4c + p for c = 0 to 4). The end computes them itself, from F
// (rife_fused_finish_conv.comp): the piece of the last block is built without its final ConvTranspose
// (net/build.h, tail_dropped).
constexpr int kRifeLastYChannels = 4 * (kernels::kFusedFlowChannels + 1);

// The weights of a head, stored for rife_fused_glue_conv.comp (28 input channels, outputs a multiple of 8).
// Refusal: ShapeInvalid.
std::expected<std::vector<float>, Refusal> rife_glue_conv_params(const net::ConvHead& head);
// The weights of the tail (its kRifeLastYChannels outputs), stored for rife_fused_finish_conv.comp: per point
// class (y & 3, x & 3) and tap. Refusal: ShapeInvalid.
std::expected<std::vector<float>, Refusal> rife_fused_tail_params(const net::ConvTail& tail);
// Weights stored for a kernel on cooperative matrices: B in float16 (bits), and the biases in float, repeated
// over 16 rows (the start of the sums), followed by the kernel's constants.
struct RifeMatrixWeights {
  std::vector<std::uint16_t> weights;
  std::vector<float> bias;
};
// A device buffer: the weights, then the biases at bias_offset (aligned). Refusal: those of the allocation
// and of the upload.
std::expected<Buffer, Refusal> upload_matrix(VkContext& context, MemoryAllocator& memory,
                                             const RifeMatrixWeights& matrix, VkDeviceSize& bias_offset);
// The weights of the tail stored for rife_fused_finish_matrix.comp: B of each phase of Y and each tap,
// [phase][tap][channel of F, padded to a multiple of 16][32 channels of Y, the first kRifeLastYChannels
// non-zero], and the biases of the 32 channels. Refusal: ShapeInvalid.
std::expected<RifeMatrixWeights, Refusal> rife_fused_tail_matrix(const net::ConvTail& tail);
// The weights of the tail of a block that a glue reads, stored for rife_fused_project_matrix.comp: B of each
// spatial phase and each tap, [phase][tap][channel of F, padded to a multiple of 16][64 columns: p · 16 + c
// carries channel 4c + p of Y, zero for c ≥ 13], and the biases of the 64 columns. Refusal: ShapeInvalid.
std::expected<RifeMatrixWeights, Refusal> rife_fused_phase_tail_matrix(const net::ConvTail& tail);
// The shared memory of rife_fused_project_matrix.comp, in bytes: its window of F, 5 × 17 points of channels
// FP16 values and pad words, or the tile of Y it writes back (4 × 16 points of 36 words).
constexpr std::uint32_t rife_fused_project_shared_bytes(int channels, std::uint32_t pad) {
  const auto words = static_cast<std::uint32_t>(kernels::rife_fused_nhwc16_pitch(channels)) / 2;
  return std::max(5U * 17U * (words + pad), 4U * 16U * 36U) * 4U;
}
// The words that spread the window over the shared-memory banks: 4, or 0 when only the bare window fits
// max_shared_memory. The 192 channels of block 0 (RIFE 4.22 lite and 4.25) take 34,000 bytes with them and
// 32,640 without, on drivers that offer 32,768 (AMD on Windows). Nothing when even the bare window is too
// large.
constexpr std::optional<std::uint32_t> rife_fused_project_pad(int channels, std::uint32_t max_shared_memory) {
  for (const std::uint32_t pad : {4U, 0U})
    if (rife_fused_project_shared_bytes(channels, pad) <= max_shared_memory) return pad;
  return std::nullopt;
}
// The final ConvTranspose of block k < N-1 through matrices (rife_fused_project_matrix.comp), subgroups of
// subgroup_size (rife_fused_finish_matrix_subgroup), into the table of its reduction: feature, F in Nhwc16
// (channels channels); weights and bias, rife_fused_phase_tail_matrix; pad, rife_fused_project_pad.
Done record_rife_fused_project_matrix(PipelineCache& pipelines, Recorder& recorder,
                                      const kernels::RifeFusedPlan& plan, int k, const RifeTextures& textures,
                                      int channels, const BufferView& feature, const BufferView& weights,
                                      const BufferView& bias, std::uint32_t subgroup_size, std::uint32_t pad);
// The weights of a 3 × 3 head stored for a matrix glue: B of each tap, [tap ky·3 + kx][input channel, padded
// to padded_in with zero weights][output], then the biases repeated over 16 rows and the negative slope (one
// vec4). The caller checks the shape (rife_glue_conv_matrix, drba_glue_conv_matrix).
RifeMatrixWeights glue_conv_matrix(const net::ConvHead& head, std::size_t padded_in);
// Those of a RIFE head for rife_fused_glue_conv_matrix.comp: the 28 channels of X padded to 32, the mask
// after the flow. Refusal: ShapeInvalid.
std::expected<RifeMatrixWeights, Refusal> rife_glue_conv_matrix(const net::ConvHead& head);
// The subgroup size required by rife_fused_finish_matrix.comp on target: 32 if the device allows requiring
// it; 0, the matrix end does not run there (its sums hold four subgroups per group).
std::uint32_t rife_fused_finish_matrix_subgroup(const net::Target& target);
// The subgroup size of the glue kernels on cooperative matrices of fused RIFE and DistilDRBA; 0: the device
// plays their FMA twins. Unlike the layers, which the autotuner and the gate check, nothing compares their
// output in playback: only an identified family takes them (Target::matrix_first).
std::uint32_t fused_glue_matrix_subgroup(const net::Target& target);
// The final ConvTranspose of the last block and the end, fused: feature, F (in_channels planes at h/4 × w/4);
// params, rife_fused_tail_params.
Done record_rife_fused_finish_conv(PipelineCache& pipelines, Recorder& recorder, const BufferView& input,
                                   const RifeTextures& textures, const BufferView& feature,
                                   const BufferView& params, int in_channels, const RifeEnd& end);
// The same on cooperative matrices (rife_fused_finish_matrix.comp), subgroups of subgroup_size
// (rife_fused_finish_matrix_subgroup): weights and bias, rife_fused_tail_matrix. feature_hwc: F stored in
// Nhwc16 (kernels::rife_fused_nhwc16_pitch), otherwise in planes.
Done record_rife_fused_finish_matrix(PipelineCache& pipelines, Recorder& recorder, const BufferView& input,
                                     const RifeTextures& textures, const BufferView& feature,
                                     const BufferView& weights, const BufferView& bias, int in_channels,
                                     const RifeEnd& end, std::uint32_t subgroup_size,
                                     bool feature_hwc = false);

// The glue and the first Conv of block k (rife_glue_conv_block): head, its output in Nhwc16 (COUT × h/2 ×
// w/2); params, rife_glue_conv_params.
Done record_rife_fused_glue_conv(PipelineCache& pipelines, Recorder& recorder,
                                 const kernels::RifeFusedPlan& plan, int k, const BufferView& input,
                                 const RifeTextures& textures, unsigned first, const BufferView& params,
                                 int out_channels, const BufferView& head);
// The same on cooperative matrices (rife_fused_glue_conv_matrix.comp), subgroups of subgroup_size
// (rife_fused_finish_matrix_subgroup): weights and bias, rife_glue_conv_matrix.
Done record_rife_fused_glue_conv_matrix(PipelineCache& pipelines, Recorder& recorder,
                                        const kernels::RifeFusedPlan& plan, int k, const BufferView& input,
                                        const RifeTextures& textures, unsigned first,
                                        const BufferView& weights, const BufferView& bias, int out_channels,
                                        const BufferView& head, std::uint32_t subgroup_size);

class RifeFusedEngine final : public Engine {
 public:
  // The sets of tensors whose recordings are kept: in motion, two inputs × one motion per output of a pair
  // with strong motion, plus those of the middle.
  static constexpr std::size_t kMaxSets = (2 * core::kMaxInstantsPerPair) + 4;

  // The loaded pieces (encoder, then one per block): checks their inputs and outputs against the split and
  // allocates what they exchange. heads: the head of each block rife_glue_conv_block, in order, read from its
  // ONNX (its piece is deprived of it); tail, the final ConvTranspose of the last block, likewise.
  // matrix_subgroup: non-zero, the head of the last block and the end are computed on cooperative matrices,
  // subgroups of this size (record_rife_fused_glue_conv_matrix, record_rife_fused_finish_matrix).
  // block_tails: the final ConvTranspose of blocks 0 to N-2, in order, when their pieces stop at F
  // (RifeFusedKey::matrix_blocks, with matrix_subgroup), empty otherwise. Refusal: InputMismatch (piece of
  // unexpected shape), ShapeInvalid (a split that the tables do not hold: rife_tables_hold), those of the
  // allocation.
  static std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const RifeFusedKey& key,
      std::vector<std::unique_ptr<VulkanEngine>> pieces, std::span<const net::ConvHead> heads,
      const std::optional<net::ConvTail>& tail, std::uint32_t matrix_subgroup = 0,
      std::span<const net::ConvTail> block_tails = {});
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
  // unexpected type or shape), those of the recordings and of the queue.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, std::span<const Tensor> inputs,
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
    std::array<std::array<Step, kernels::kFusedImages>, kernels::kFusedImages> packs;  // [image][slot]
    std::array<std::array<Step, kernels::kFusedMaxBlocks>, kernels::kFusedImages>
        blocks;  // [slot of A][block]
    void retire(RetiredRecordings& retired) {
      for (auto& slots : packs)
        for (Step& step : slots) retired.retire(std::move(step));
      for (auto& steps : blocks)
        for (Step& step : steps) retired.retire(std::move(step));
    }
  };
  // The end, for an input and the outputs: the image, or the flow and the mask.
  struct End {
    std::array<BufferView, 3> io{};
    Step step;
    void retire(RetiredRecordings& retired) { retired.retire(std::move(step)); }
  };

  // Weights that a kernel of the engine takes from a piece, on the device: the first Conv of a block, that
  // its glue computes, or its final ConvTranspose. Through matrices, the float16 weights, then the biases at
  // bias_offset.
  struct Taken {
    std::optional<Buffer> weights;
    VkDeviceSize bias_offset = 0;
    int channels = 0;  // those of the Conv's output, or of F
    BufferView view() const { return weights ? weights->view() : BufferView{}; }
  };
  struct MatrixViews {
    BufferView weights;
    BufferView bias;
  };
  static MatrixViews matrix_views(const Taken& taken);
  Done take(Taken& taken, const std::expected<RifeMatrixWeights, Refusal>& matrix, int channels);
  Done take(Taken& taken, const std::expected<std::vector<float>, Refusal>& params, int channels);
  Done take_head(int k, const net::ConvHead& head);
  Done take_tail(int k, const net::ConvTail& tail);
  // The pieces of the blocks against the split (create), and the weights that they left to the engine.
  Done take_blocks(const RifeFusedKey& key, std::span<const std::unique_ptr<VulkanEngine>> pieces,
                   std::span<const net::ConvHead> heads, const std::optional<net::ConvTail>& tail,
                   std::span<const net::ConvTail> block_tails);
  // The layouts of the pieces: X_k read in Nhwc16, F written in Nhwc16. Refusal: InputMismatch, an F in
  // Nhwc16 without the matrix end, or one outside Nhwc16 that a projection reads.
  Done read_layouts();
  // The work buffer.
  Done allocate();
  // The chain on these tensors: input, then the image, or the flow and the mask.
  Done submit_chain(BackendQueue& queue, const BufferView& input, std::span<const BufferView> outputs);
  // The images that the pass encodes, each into its slot.
  Done submit_images(BackendQueue& queue, Start& start, const Ring::Pass& pass);
  // The blocks, each after its glue, image A in slot first; what each found, into the tables.
  Done submit_blocks(BackendQueue& queue, Start& start, unsigned first);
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
  kernels::RifeFusedPlan plan_;
  int height_ = 0;
  int width_ = 0;
  bool motion_ = false;
  kernels::RifeWarp warp_ = kernels::RifeWarp::Bilinear;
  // The subgroup size of the kernels on cooperative matrices; 0, their FMA twins.
  std::uint32_t matrix_subgroup_ = 0;
  // X_k read in Nhwc16 by the head of block k (the build took it, net/build.h, nhwc_input), F written in
  // Nhwc16 by its piece (nhwc_output).
  std::array<bool, kernels::kFusedMaxBlocks> x_hwc_{};
  std::array<bool, kernels::kFusedMaxBlocks> feature_hwc_{};
  std::array<Taken, kernels::kFusedMaxBlocks> heads_;
  std::array<Taken, kernels::kFusedMaxBlocks> tails_;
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
