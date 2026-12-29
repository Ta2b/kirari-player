// Fused DistilDRBA on the Vulkan backend (kernels/spec/drba_fused.h): the four small networks of the split
// (the encoder and blocks 0 to 2, each a NetEngine) joined by the GLSL glue kernels
// (kernels/glsl/drba_fused_*.comp), which sample the images, their encodings and what the blocks find through
// the texture units (nets/drba/textures.h). The encoder takes one image at a time: those of the previous call
// that the next one starts from keep their encodings, in their slots (gpu/image_ring.h). The head of each
// block is split (net/head_split.h): its fixed part, on the channels of the images and encodings, is a
// separate NetEngine, played once per trio.
//
// On a card with cooperative matrices, kernels compute what binds the blocks (DrbaEnds). The final
// ConvTranspose of each block (nets/rife/ends.h, nets/drba/end.h): the piece stops at its input, F, written
// in Nhwc16. The first Conv, with its input computed on the fly, the sums of the fixed channels kept from one
// instant to the next: of block 2 (drba_fused_glue_conv_matrix.comp), or of the three blocks
// (nets/drba/glue.h); the piece starts from its output, without a separate fixed part. In the second case, a
// kernel makes the encoder too (nets/drba/encoder.h).
//
// The interface is that of the whole DistilDRBA engine: two inputs "pair01" and "pair12" of 1 × 7 × H × W and
// one output of 1 × 3 × H × W; or, motion variant, two outputs: the 1 × 4 flow and the 1 × 1 mask of the
// final warp.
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
#include "gpu/vulkan/backend/io/placed_input.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/drba/encoder.h"
#include "gpu/vulkan/backend/nets/drba/end.h"
#include "gpu/vulkan/backend/nets/drba/glue.h"
#include "gpu/vulkan/backend/nets/drba/held.h"
#include "gpu/vulkan/backend/nets/drba/textures.h"
#include "gpu/vulkan/backend/nets/encoder.h"
#include "gpu/vulkan/backend/nets/rife/ends.h"
#include "gpu/vulkan/backend/nets/rife/fused_engine.h"
#include "gpu/vulkan/backend/nets/step.h"
#include "gpu/vulkan/backend/sched/queue.h"
#include "gpu/vulkan/backend/sched/stage_clock.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/recording_sets.h"
#include "kernels/spec/drba_fused.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::vk {

// What computes the encoder, and the first and the last Conv of the blocks.
enum class DrbaEnds : std::uint8_t {
  Pieces,    // the pieces
  Matrices,  // kernels on cooperative matrices, but the encoder and the first Conv of blocks 0 and 1
  Teams,     // the same for them all (nets/drba/encoder.h, nets/drba/glue.h)
  Held,      // without matrices, the pieces but the first Conv of block 2 (nets/drba/held.h)
};
DrbaEnds drba_ends(const net::Target& target);
// Kernels on matrices take the final ConvTranspose of the blocks.
constexpr bool drba_tails_by_kernels(DrbaEnds ends) {
  return ends == DrbaEnds::Matrices || ends == DrbaEnds::Teams;
}
// The glue of block k computes its first Conv.
constexpr bool drba_head_in_glue(DrbaEnds ends, int k) {
  return ends == DrbaEnds::Teams || (ends != DrbaEnds::Pieces && k == kernels::kDrbaFusedBlocks - 1);
}

// The pieces that these ends leave to networks, in this order: the encoder (piece 0 of the split), blocks 0
// to 2 (pieces 1 to 3) without the fixed part of their head, then these fixed parts, but where the glue
// computes the head.
struct DrbaPiece {
  int piece = 0;
  bool fixed = false;
};
std::vector<DrbaPiece> drba_pieces(DrbaEnds ends);

// The key of an Artifact of this engine: "drba-fused-vk:<h>x<w>:<ends>:<artifact0>|<artifact1>…", the
// artifacts (full paths) of drba_pieces; <ends> is "pieces", "matrices" or "teams".
struct DrbaFusedKey {
  int height = 0;
  int width = 0;
  std::vector<std::string> artifacts;
  DrbaEnds ends = DrbaEnds::Pieces;
  friend bool operator==(const DrbaFusedKey&, const DrbaFusedKey&) = default;
};
std::string drba_fused_artifact_key(const DrbaFusedKey& key);
// Nothing if the key is that of another engine or unreadable.
std::optional<DrbaFusedKey> drba_fused_artifact_key_parse(std::string_view text);

// --- The glue kernels, recorded as is (the engine; the tests against kernels/ref/drba_fused.h) ---

// X_k as the two parts of the head of its block read it: the channels that do not depend on the instant
// (kernels::kDrbaFusedFixedChannels), then the others. X_0 in planes, the others in Nhwc16, padding included.
struct DrbaInput {
  BufferView fixed;
  BufferView moving;
};
// The channels per point of DrbaInput::moving: the ten planes of X_0, the 61 channels of the others at a
// stride of 64.
constexpr int drba_moving_channels(int k) {
  return k == 0 ? kernels::kDrbaFusedFirstChannels - kernels::kDrbaFusedFixedChannels : 64;
}

// An image (3 planes) reduced: the colours that the glues sample, into slot, and what the encoder reads, 3
// planes at a quarter of its size. frame: the pixels of its window, black around it, by
// PlacedInput::kColumns.
Done record_drba_fused_reduce(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                              unsigned slot, const BufferView& frame, const kernels::Window& window,
                              const BufferView& reduced);
// The encoding of an image, as the encoder writes it, into slot.
Done record_drba_fused_pack(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                            unsigned slot, const BufferView& encoding);
// X_0, image 0 of the trio in slot first. cold: new images; otherwise another instant of the same ones, whose
// fixed channels are not written.
Done record_drba_fused_entry(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures,
                             unsigned first, bool cold, const BufferView& pair01, const DrbaInput& x);
// X_k, k ≥ 1, likewise, from what block k-1 found.
Done record_drba_fused_glue(PipelineCache& pipelines, Recorder& recorder, const DrbaTextures& textures, int k,
                            unsigned first, bool cold, const BufferView& pair01, const DrbaInput& x);
// The weights of the head of block 2 stored for drba_fused_glue_conv_matrix.comp (glue_conv_matrix): the 109
// channels of X_2 padded to 112, in the order in which the glue makes them, 48 outputs. Refusal:
// ShapeInvalid.
std::expected<KernelWeights, Refusal> drba_glue_conv_matrix(const net::ConvHead& head);
// Columns of the fixed sums cache: those of the head's output, rounded up to 16.
constexpr int drba_glue_conv_cache_width(int out_width) {
  return (out_width + 15) / 16 * 16;
}
// The head of block 2 computed by the glue (drba_fused_glue_conv_matrix.comp), subgroups of subgroup_size
// (rife_fused_finish_matrix_subgroup): cold, the sums of the fixed channels computed and written into cache
// (otherwise read again); weights, drba_glue_conv_matrix; head, its output in Nhwc16.
Done record_drba_fused_glue_conv_matrix(PipelineCache& pipelines, Recorder& recorder,
                                        const DrbaTextures& textures, unsigned first, bool cold,
                                        const BufferView& pair01, const BufferView& cache,
                                        const TakenWeights& weights, const BufferView& head,
                                        std::uint32_t subgroup_size);
// What the pieces leave to kernels on cooperative matrices, read from their ONNX: the encoder, the first Conv
// and the final ConvTranspose of each block. Nothing with DrbaEnds::Pieces.
struct DrbaFusedLayers {
  std::optional<net::ConvEncoder> encoder;
  std::vector<net::ConvHead> heads;
  std::vector<net::ConvTail> tails;
};

class DrbaFusedEngine final : public Engine {
 public:
  // The loaded pieces (DrbaFusedKey::artifacts): checks their inputs and outputs against the split and
  // allocates what they exchange. layers: what kernels on the matrices of target compute instead. Refusal:
  // InputMismatch, ShapeInvalid (layers), those of the allocation.
  static std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> create(
      VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines, const DrbaFusedKey& key,
      std::vector<std::unique_ptr<VulkanEngine>> pieces, const DrbaFusedLayers& layers = {},
      const net::Target& target = {});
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
  int height() const { return textures_.height(); }
  int width() const { return textures_.width(); }
  // The calls by encoder work since creation (tests).
  using Ring = ImageRing<std::array<BufferView, 2>>;
  Ring::Counts encode_counts() const { return ring_.counts(); }

  // Submits the chain on queue: each new image reduced and encoded, then each block after its glue, the fixed
  // part of its head first, then the end. One output: the image; two: the flow and the mask. Its recordings
  // are made when a call first wants them, then replayed. Refusal: InputMismatch, those of the recordings and
  // of the queue. Its steps go to the clock, which may be null. placed: the inputs whose images are to be
  // read where they are, for the motion alone; none if empty.
  std::expected<void, Refusal> enqueue(BackendQueue& queue, StageClock* clock, std::span<const Tensor> inputs,
                                       std::span<const Tensor> outputs, PlacedInputs placed = {});

 private:
  DrbaFusedEngine(VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines,
                  DrbaTextures textures, DrbaEnds ends)
      : context_(context),
        memory_(memory),
        pipelines_(pipelines),
        textures_(std::move(textures)),
        by_kernels_(ends),
        ring_(kernels::kDrbaFusedImages),
        reduces_(context.destroyed(), kMaxSets),
        starts_(context.destroyed(), kMaxSets),
        ends_(context.destroyed(), kMaxSets) {}
  template <class T>
  using PerBlock = std::array<T, kernels::kDrbaFusedBlocks>;
  template <class T>
  using PerSlot = std::array<T, kernels::kDrbaFusedImages>;
  // What the calls that encode an image replay: it is reduced into a slot.
  struct Reduce {
    std::array<BufferView, 1> io{};
    PerSlot<Step> steps;
    void retire(RetiredRecordings& retired) {
      for (Step& step : steps) retired.retire(std::move(step));
    }
  };
  // What the calls on a pair of inputs replay: the input of each block.
  struct Start {
    std::array<BufferView, 2> io{};                 // pair01, pair12
    std::array<PerSlot<PerBlock<Step>>, 2> blocks;  // [cold][slot of image 0][block]
    void retire(RetiredRecordings& retired) {
      for (auto& slots : blocks)
        for (auto& steps : slots)
          for (Step& step : steps) retired.retire(std::move(step));
    }
  };
  // The end, for the inputs and the outputs.
  struct End {
    std::array<BufferView, 4> io{};  // pair01, pair12, output (or flow), mask
    Step step;
    void retire(RetiredRecordings& retired) { retired.retire(std::move(step)); }
  };

  // The weights that the pieces left to the engine.
  Done take_layers(const DrbaFusedLayers& layers, const net::Target& target);
  Done take_held_glue(const net::Target& target, const net::ConvHead& head);
  // The work buffer, and what a trio keeps: heads, the outputs of the fixed parts.
  Done allocate(std::span<const lower::Dims, kernels::kDrbaFusedBlocks> heads);
  // The chain on these tensors: pair01, pair12, output (or flow), mask.
  Done submit_chain(BackendQueue& queue, StageClock* clock, std::span<const BufferView, 4> io, bool motion,
                    PlacedInputs placed);
  // The images that the pass encodes, each into its slot.
  Done submit_images(BackendQueue& queue, StageClock* clock, const Start& start, const Ring::Pass& pass,
                     PlacedInputs placed);
  // Block k: its glue, the fixed part of its head for new images, its remainder, then what makes of its
  // output what the next kernel reads.
  Done submit_block(BackendQueue& queue, StageClock* clock, Start& start, const Ring::Pass& pass, int k);
  // Its layers alone; cold: the fixed part of its head too, where the glue leaves it.
  Done submit_layers(BackendQueue& queue, StageClock* clock, bool cold, int k);
  // The input of block k, image 0 in slot first, or the output of its head when the glue computes it.
  Done record_block_input(Recorder& recorder, const BufferView& pair01, unsigned first, bool cold,
                          int k) const;
  // What a kernel makes of the output of block k: what it found, into its table.
  Done record_after(Recorder& recorder, int k) const;
  // io, like End::io.
  Done record_finish(Recorder& recorder, std::span<const BufferView, 4> io, bool motion) const;
  // Every kernel that a call records, on no tensor (PipelineCache::rehearse).
  Done record_all(Recorder& recorder) const;
  // An encoding into its slot: by the encoder's kernel from the image reduced, or from what its piece wrote.
  Done record_encoding(Recorder& recorder, unsigned slot) const;
  // encodings_, kept_ and after_, once and for all: neither the inputs nor the outputs of a call enter them.
  Done make_own_steps();
  bool head_in_glue(int k) const { return drba_head_in_glue(by_kernels_, k); }
  // The remainder of block k, and the fixed part of its head: the encoder, if it is a piece, comes first.
  VulkanEngine& block(int k) const { return *pieces_[static_cast<std::size_t>(k) + (glues_ ? 0 : 1)]; }
  VulkanEngine& fixed_part(int k) const { return block(kernels::kDrbaFusedBlocks + k); }
  // Block k leaves its output to a kernel, before the one that uses it up.
  bool has_after(int k) const { return k < kernels::kDrbaFusedBlocks - 1 || tail(k).buffer.has_value(); }
  const TakenWeights& tail(int k) const { return tails_[static_cast<std::size_t>(k)]; }

  VkContext& context_;
  MemoryAllocator& memory_;
  PipelineCache& pipelines_;
  DrbaTextures textures_;
  std::vector<std::unique_ptr<VulkanEngine>> pieces_;
  // With matrices: the encoder and the glues of the three blocks, or the weights of the head of block 2;
  // those of the final ConvTranspose of each block; for subgroups of subgroup_.
  DrbaEnds by_kernels_;
  TakenWeights encoder_;
  EncoderCut encoder_cut_;
  std::optional<DrbaGlues> glues_;
  TakenWeights head_;
  // With DrbaEnds::Held, the glue of block 2, and the sums that it keeps.
  struct HeldGlue {
    DrbaHeldGlueCut cut;
    TakenWeights images;
    TakenWeights instant;
    Buffer kept;
  };
  std::optional<HeldGlue> held_;
  PerBlock<TakenWeights> tails_;
  PerBlock<RifeEndCut> end_cuts_{};
  std::uint32_t subgroup_ = 0;
  // What a trio keeps from one instant to the next, beside glues_: the output of the fixed part of the head
  // of each block, or the sums of the fixed channels in float.
  PerBlock<std::optional<Buffer>> fixed_;
  std::optional<Buffer> sums_;
  // What the pieces read, then what they write (nets/rife/fused_engine.h, work_). The tables of the last
  // block, which only the end reads, go to the first area.
  std::optional<Buffer> work_;
  VkDeviceSize outputs_at_ = 0;
  BufferView area(VkDeviceSize offset, std::int64_t elements) const;
  std::int64_t points(int reduce) const;  // of an image reduced
  std::int64_t image_elements() const;    // reduced, as the encoder reads it
  std::int64_t encoding_elements() const;
  DrbaInput input_views(int k) const;
  BufferView head_view(int k) const;  // the output of a head that the glue computes
  BufferView output_view(int k) const;
  DrbaFound found() const;  // by the last block
  std::int64_t output_elements(int k) const;
  std::vector<std::string> inputs_{"pair01", "pair12"};
  std::vector<std::string> outputs_{"out"};
  static constexpr std::size_t kMaxSets = RifeFusedEngine::kMaxSets;
  Ring ring_;  // of the slots of textures_
  RecordingSets<Reduce> reduces_;
  RecordingSets<Start> starts_;
  RecordingSets<End> ends_;
  RetiredRecordings retired_;
  // Destroyed before what they bind (each waits for its end).
  PerSlot<Step> encodings_;
  PerSlot<Step> kept_;  // by the slot of image 0
  PerBlock<Step> after_;
};

}  // namespace kirari::gpu::vk
