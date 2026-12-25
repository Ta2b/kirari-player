// Fused RIFE on the Vulkan backend (kernels/spec/rife_fused.h): the six small networks of the split (the
// encoder and the blocks, low-resolution convolutions, each a NetEngine) joined by the GLSL glue kernels
// (kernels/glsl/rife_fused_*.comp, port of the CUDA backend's kernels). The interface is that of the whole
// RIFE: one 1 × 11 × H × W input (rife_input) and one 1 × 3 × H × W output, or, for the motion variant, the 1
// × 4 × H × W flow and the 1 × 1 × H × W mask. The intermediate buffers (encoding, X_k and Y_k) live in a
// buffer of the engine, laid out by rife_fused_layout. What works at full resolution no longer goes through
// the graph's operators one by one (Resize, Split, Mul, Add, GridSample, Concat…): three kernels per pair
// instead of some twenty dispatches. The encoder takes one image at a time, stored with its encoding in a
// slot of the engine (gpu/image_ring.h): the pair's still serve another instant (next_times_only), and B's
// becomes A's at the next pair (next_pair_follows), where it is.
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
#include <vector>

#include "core/cadence.h"
#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/image_ring.h"
#include "gpu/tensor.h"
#include "gpu/vulkan/backend/backend.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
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

// The warp sources that the glues read, stored per pixel (rife_fused_pack.comp): the two images of the pair,
// each in its slot of h × w words of 16 bytes, its 3 planes and its 4 encoding planes.
struct RifeSources {
  BufferView texels;        // the two slots
  std::uint32_t first = 0;  // that of A, B in the other
};
// An image (3 planes) and its encoding stored into a slot.
Done record_rife_fused_pack(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                            const BufferView& image, const BufferView& encode, const BufferView& slot);
// The outputs Y_0 to Y_{N-2}, which the glues read, written by their piece stored by phase (net/head_split.h,
// output_by_phase, groups of kRifeYPhaseGroup): for pixel (y, x) of Y, at pixel (y >> 1, x >> 1) of F, the
// spatial phase 2 (y & 1) + (x & 1), then for each phase p of the DepthToSpace (CRD, 2) that the glue reads
// its 13 channels 4 c + p, padded to 16. 64 FP16 values per pixel of Y.
constexpr int kRifeYPhaseGroup = 16;
constexpr std::int64_t kRifeYHalves = std::int64_t{4} * kRifeYPhaseGroup;

// The three glue kernels, recorded as is (the engine; the tests against kernels/ref/rife_fused.h). FP16
// tensors with the shapes of the split: input 11 planes, X_k, Y_k (y: Y_0 to Y_{k-1}).
// first: the image (3 planes), or the flow (4 planes) with mask (1 plane) if motion. hwc: X_k stored in
// Nhwc16 (kernels::rife_fused_nhwc16_pitch), otherwise in planes.
Done record_rife_fused_entry(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                             int height, int width, const BufferView& input, const RifeSources& sources,
                             const BufferView& x0, bool hwc = false);
// The glue reads the instant in input, the stored warp sources and Y_0 to Y_{k-1} stored by phase
// (kRifeYHalves).
Done record_rife_fused_glue(PipelineCache& pipelines, Recorder& recorder, const kernels::RifeFusedPlan& plan,
                            int height, int width, int k, const BufferView& input, const RifeSources& sources,
                            const BufferView& xk, std::span<const BufferView> y, bool hwc = false);
// warp: the image's (ignored if motion). flow_only: x_last only holds the accumulated flow, four values per
// pixel (record_rife_fused_glue_conv).
Done record_rife_fused_finish(PipelineCache& pipelines, Recorder& recorder,
                              const kernels::RifeFusedPlan& plan, int height, int width, bool motion,
                              const BufferView& input, const BufferView& x_last, const BufferView& y_last,
                              const BufferView& first, const BufferView& mask,
                              kernels::RifeWarp warp = kernels::RifeWarp::Bilinear, bool hwc = false,
                              bool flow_only = false);

// The block whose glue also computes the first Conv (rife_fused_glue_conv.comp), without writing X_k: the
// last one, at full resolution (134 MB of X at 1920 × 1088). Its piece is built without its head
// (net/build.h, head_dropped). The second-to-last, at half resolution (33 MB), only through matrices
// (matrix_blocks, RifeFusedKey): four invocations per point of X, one per point that its input Resize
// averages. In FMA, and through matrices when one thread chained the four points, it lost there
// (docs/engines.md).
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
// The final ConvTranspose of a block by phases and matrices (rife_fused_project_matrix.comp), subgroups of
// subgroup_size (rife_fused_finish_matrix_subgroup): feature, F of f_height × f_width points in Nhwc16
// (channels channels); y, Y stored by phase (kRifeYHalves); weights and bias, rife_fused_phase_tail_matrix;
// pad, rife_fused_project_pad.
Done record_rife_fused_project_matrix(PipelineCache& pipelines, Recorder& recorder, int f_height, int f_width,
                                      int channels, const BufferView& feature, const BufferView& y,
                                      const BufferView& weights, const BufferView& bias,
                                      std::uint32_t subgroup_size, std::uint32_t pad);
// The weights of a 3 × 3 head stored for a matrix glue: B of each tap, [tap ky·3 + kx][input channel, padded
// to padded_in with zero weights][output], then the biases repeated over 16 rows and the negative slope (one
// vec4). The caller checks the shape (rife_glue_conv_matrix, drba_glue_conv_matrix).
RifeMatrixWeights glue_conv_matrix(const net::ConvHead& head, std::size_t padded_in);
// Those of a RIFE head for rife_fused_glue_conv_matrix.comp: the 28 channels of X padded to 32. Refusal:
// ShapeInvalid.
std::expected<RifeMatrixWeights, Refusal> rife_glue_conv_matrix(const net::ConvHead& head);
// The subgroup size required by rife_fused_finish_matrix.comp on target: 32 if the device allows requiring
// it; 0, the matrix end does not run there (its sums hold four subgroups per group).
std::uint32_t rife_fused_finish_matrix_subgroup(const net::Target& target);
// The subgroup size of the glue kernels on cooperative matrices of fused RIFE and DistilDRBA; 0: the device
// plays their FMA twins. Unlike the layers, which the autotuner and the gate check, nothing compares their
// output in playback: only an identified family takes them (Target::matrix_first).
std::uint32_t fused_glue_matrix_subgroup(const net::Target& target);
// The same fused end on cooperative matrices (rife_fused_finish_matrix.comp), subgroups of subgroup_size
// (rife_fused_finish_matrix_subgroup): weights and bias, rife_fused_tail_matrix. feature_hwc: F stored in
// Nhwc16 (kernels::rife_fused_nhwc16_pitch), otherwise in planes.
Done record_rife_fused_finish_matrix(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                     bool motion, const BufferView& input, const BufferView& x_last,
                                     const BufferView& feature, const BufferView& weights,
                                     const BufferView& bias, int in_channels, const BufferView& first,
                                     const BufferView& mask, kernels::RifeWarp warp, bool hwc, bool flow_only,
                                     std::uint32_t subgroup_size, bool feature_hwc = false);
// The final ConvTranspose of the last block and the end, fused: feature, F (in_channels planes at h/4 × w/4);
// x_last, first, mask and warp as for record_rife_fused_finish.
Done record_rife_fused_finish_conv(PipelineCache& pipelines, Recorder& recorder, int height, int width,
                                   bool motion, const BufferView& input, const BufferView& x_last,
                                   const BufferView& feature, const BufferView& params, int in_channels,
                                   const BufferView& first, const BufferView& mask, kernels::RifeWarp warp,
                                   bool hwc, bool flow_only);

// The glue and the first Conv of block k: head, its output in Nhwc16 (COUT × h/2 × w/2); flow, the
// accumulated flow of each pixel (4 values, full resolution).
Done record_rife_fused_glue_conv(PipelineCache& pipelines, Recorder& recorder,
                                 const kernels::RifeFusedPlan& plan, int height, int width, int k,
                                 const BufferView& input, const RifeSources& sources,
                                 std::span<const BufferView> y, const BufferView& params, int out_channels,
                                 const BufferView& head, const BufferView& flow);
// The same on cooperative matrices (rife_fused_glue_conv_matrix.comp), subgroups of subgroup_size
// (rife_fused_finish_matrix_subgroup): weights and bias, rife_glue_conv_matrix.
Done record_rife_fused_glue_conv_matrix(PipelineCache& pipelines, Recorder& recorder,
                                        const kernels::RifeFusedPlan& plan, int height, int width, int k,
                                        const BufferView& input, const RifeSources& sources,
                                        std::span<const BufferView> y, const BufferView& weights,
                                        const BufferView& bias, int out_channels, const BufferView& head,
                                        const BufferView& flow, std::uint32_t subgroup_size);

class RifeFusedEngine final : public Engine {
 public:
  // The sets of tensors whose recordings are kept: in motion, two inputs × one motion per output of a pair
  // with strong motion, plus those of the middle.
  static constexpr std::size_t kMaxSets = (2 * core::kMaxInstantsPerPair) + 4;

  // The loaded pieces (encoder, then one per block): checks their inputs and outputs against the split and
  // allocates the intermediate buffers. heads: the head of each block rife_glue_conv_block, in order, read
  // from its ONNX (its piece is deprived of it); tail, the final ConvTranspose of the last block, likewise.
  // matrix_subgroup: non-zero, the head of the last block and the end are computed on cooperative matrices,
  // subgroups of this size (record_rife_fused_glue_conv_matrix, record_rife_fused_finish_matrix).
  // block_tails: the final ConvTranspose of blocks 0 to N-2, in order, when their pieces stop at F
  // (RifeFusedKey::matrix_blocks, with matrix_subgroup), empty otherwise. Refusal: InputMismatch (piece of
  // unexpected shape), ShapeInvalid, those of the allocation.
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
  RifeFusedEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines)
      : context_(context),
        memory_(memory),
        pipelines_(pipelines),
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
  // The pieces of the blocks against the split (create); the heads taken along the way.
  Done expect_blocks(const RifeFusedKey& key, std::span<const std::unique_ptr<VulkanEngine>> pieces,
                     std::span<const net::ConvHead> heads, const std::optional<net::ConvTail>& tail,
                     std::span<const net::ConvTail> block_tails);
  // The chain on these tensors: input, then the image, or the flow and the mask.
  Done submit_chain(BackendQueue& queue, const BufferView& input, std::span<const BufferView> outputs);
  // The images that the pass encodes, each into its slot.
  Done submit_images(BackendQueue& queue, Start& start, const Ring::Pass& pass);
  // The blocks, each after its glue, image A in slot first; the tail of a block separately after its piece.
  Done submit_blocks(BackendQueue& queue, Start& start, unsigned first);
  // Image image of the input stored with its encoding into a slot.
  Done record_pack(Recorder& recorder, const BufferView& input, unsigned image, unsigned slot);
  // The input of block k, image A in slot first.
  Done record_block_input(Recorder& recorder, const BufferView& input, unsigned first, int k);
  Done record_finish(Recorder& recorder, const BufferView& input, std::span<const BufferView> outputs);
  // Every kernel that a call records, on no tensor (PipelineCache::rehearse).
  Done record_all(Recorder& recorder);
  // Image image of an input: its 3 planes.
  BufferView image_view(const BufferView& input, unsigned image) const;
  BufferView scratch(std::size_t offset, std::int64_t elements) const;
  static Done submit_net(BackendQueue& queue, VulkanEngine& piece, const BufferView& in,
                         const BufferView& out);

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  std::vector<std::unique_ptr<VulkanEngine>> pieces_;
  kernels::RifeFusedPlan plan_;
  int height_ = 0;
  int width_ = 0;
  bool motion_ = false;
  kernels::RifeWarp warp_ = kernels::RifeWarp::Bilinear;
  Ring ring_;  // of the slots of packed_
  kernels::RifeFusedLayout layout_;
  // X_k read in Nhwc16 by the head of block k (the build took it, net/build.h, nhwc_input).
  std::array<bool, kernels::kFusedMaxBlocks> x_hwc_{};
  std::int64_t x_elements(int k) const;
  // The rife_glue_conv_block block: weights of the head and its output channels; its accumulated flow, stored
  // in the area of X after the head's output. Through matrices (matrix_subgroup_), the float16 weights then
  // the biases at head_bias_offset_.
  std::array<std::optional<Buffer>, kernels::kFusedMaxBlocks> head_params_;
  std::array<int, kernels::kFusedMaxBlocks> head_channels_{};
  std::array<VkDeviceSize, kernels::kFusedMaxBlocks> head_bias_offset_{};
  BufferView flow_view() const;
  // The weights of the head of block k stored for the fused glue, on the device.
  Done take_head(int k, const net::ConvHead& head);
  Done take_tail(const net::ConvTail& tail);
  // The output of the last block's piece, in the area of Y: F (tail_channels_ planes at h/4 × w/4) when the
  // end computes the final ConvTranspose, otherwise Y reduced to kRifeLastYChannels.
  std::int64_t last_net_elements() const {
    if (tail_params_) {
      const int channels = feature_hwc_ ? kernels::rife_fused_nhwc16_pitch(tail_channels_) : tail_channels_;
      return std::int64_t{channels} * (height_ / 4) * (width_ / 4);
    }
    kernels::FusedDims y = kernels::rife_fused_y(plan_, plan_.blocks - 1, height_, width_);
    y.channels = kRifeLastYChannels;
    return y.elements();
  }
  std::optional<Buffer> tail_params_;
  int tail_channels_ = 0;     // channels of F, the tail's input
  bool feature_hwc_ = false;  // F written in Nhwc16 by the last block's piece (net/build.h, nhwc_output)
  // Matrix end (record_rife_fused_finish_matrix): the subgroup size, and in tail_params_ the float16 weights,
  // then the biases at tail_bias_offset_; 0, the end in FMA.
  std::uint32_t matrix_subgroup_ = 0;
  VkDeviceSize tail_bias_offset_ = 0;
  Done record_tail_finish(Recorder& recorder, const Buffer& tail, const BufferView& input,
                          const BufferView& x_last, std::span<const BufferView> outputs, bool flow_only);
  Done record_head(Recorder& recorder, const Buffer& params, const BufferView& input,
                   const RifeSources& sources, int k, std::span<const BufferView> y, const BufferView& flow);
  // The layouts of the pieces: X_k read in Nhwc16, F written in Nhwc16 (tail: the end computes the tail;
  // block_tails: that of blocks 0 to N-2 too, separately). Refusal: InputMismatch, F in Nhwc16 without the
  // matrix end, F of a block 0 to N-2 outside Nhwc16 with block_tails.
  Done read_layouts(bool tail, bool block_tails);
  // The stored warp sources (packed_), after the heads; refusal if the last block's flow does not fit in the
  // area of its X.
  Done allocate_packed();
  // The tails of blocks 0 to N-2 through matrices (block_tails): float16 weights then biases at
  // block_tail_bias_, channels of F; F of each block in feature_ (one buffer for all, they follow each other
  // in the queue).
  std::array<std::optional<Buffer>, kernels::kFusedMaxBlocks> block_tail_params_;
  std::array<VkDeviceSize, kernels::kFusedMaxBlocks> block_tail_bias_{};
  std::array<int, kernels::kFusedMaxBlocks> block_tail_channels_{};
  std::optional<Buffer> feature_;
  Done take_block_tails(std::span<const net::ConvTail> tails);
  BufferView feature_view(int k) const;
  // The tail of each block 0 to N-2 (block_tails), recorded once, after scratch_.
  Done record_projections();
  std::optional<Buffer> scratch_;
  std::optional<Buffer> packed_;  // the slots of the images
  BufferView encode_view() const;
  BufferView slot_view(unsigned slot) const;
  RifeSources sources(unsigned first) const;
  // Y_k (k < N-1), stored by phase by its piece (kRifeYHalves); Y_{N-1} only serves the end, read in planes.
  BufferView y_view(int k) const;
  std::vector<std::string> inputs_{"input"};
  std::vector<std::string> outputs_;
  RecordingSets<Start> starts_;
  RecordingSets<End> ends_;
  RetiredRecordings retired_;
  // Destroyed before the buffers they bind (each waits for its end).
  std::array<Step, kernels::kFusedMaxBlocks> projections_;
};

}  // namespace kirari::gpu::vk
