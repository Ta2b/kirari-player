// Fused RIFE seen as a gpu::Engine (kernels/spec/rife_fused.h). A chain of CUDA kernels queued on the
// backend's stream and captured in a single CUDA graph: the encoder (nets/rife/encoder.h), then for each
// block the assembly of its input with its first convolution (nets/rife/glue.h), its second convolution
// (kernels/conv/down.h), its residual layers (kernels/conv/residual.h), and its last layer with what the
// blocks after it need of it, or the motion (nets/rife/head.h). The interface is that of the whole RIFE
// engine: an input 1 × 11 × H × W (rife_input) and an output 1 × 3 × H × W (nets/rife/image.h), or, for the
// motion variant, the flow 1 × 4 × H × W and the mask 1 × 1 × H × W. What a call computes on its way lives in
// the lane's shared area (SharedActivations), or where its motion goes. Not the pair's images and their
// encodings, which the engine keeps from one call to the next (nets/rife/frames.h): whole for another instant
// of the same pair (next_times_only), B's for A at the next pair (next_pair_follows). The backend orders the
// lanes on the engine: they never run it at the same time.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gpu/backend.h"
#include "gpu/nvidia/kernels/conv/down.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/nets/rife/encoder.h"
#include "gpu/nvidia/nets/rife/frames.h"
#include "gpu/nvidia/nets/rife/glue.h"
#include "gpu/nvidia/nets/rife/head.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/verdict/keys.h"
#include "kernels/spec/rife_fused.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::cuda {

class RifeFusedEngine final : public Engine {
 public:
  // Loads the pieces (the encoder, then the blocks), makes room in shared and passes a frame of zeros three
  // times through the whole chain (a cold run, a graph capture, a replay): a kernel that does not run on this
  // device shows up here, at load time, not in the middle of playback. Refusal: a split or layers the kernels
  // do not take, memory, CUDA error of the test.
  static std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> load(
      const RifeFusedKey& key, const std::vector<RifeNativePiece>& pieces,
      const std::shared_ptr<SharedActivations>& shared);
  ~RifeFusedEngine() override = default;
  RifeFusedEngine(const RifeFusedEngine&) = delete;
  RifeFusedEngine& operator=(const RifeFusedEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  Shape input_shape() const { return {.dims = {1, kernels::kFusedInputPlanes, height_, width_}}; }
  bool motion() const { return motion_; }

  // Queues the chain on stream (arena: the area of stream's lane). The same addresses a third time: the
  // launch goes through a CUDA graph captured at the second.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);

  // The next enqueue takes the same input, only the instant has changed: the encoder is skipped.
  void next_times_only() override { hint_ = Hint::TimesOnly; }
  // The next enqueue takes as A the B of the previous call: its encoding goes in A's place, only the new B is
  // encoded.
  void next_pair_follows() override { hint_ = Hint::Follows; }
  // The announcement forgotten: the backend refused the call before queuing the chain.
  void drop_hint() { hint_ = Hint::None; }
  // The window of the source frame in the filled tensor (kernels::rife_window), which the backend knows
  // through rife_input: the final warp of the frame variant does not go outside it. Outside the tensor: the
  // tensor.
  void set_window(const kernels::Window& window);
  // The calls carried as far as the encoder since loading: both frames encoded, B alone, none (the tests of
  // the kept encoding).
  struct EncodeCounts {
    std::uint64_t both = 0;
    std::uint64_t second = 0;
    std::uint64_t none = 0;
  };
  EncodeCounts encode_counts() const {
    return {.both = encodes_[0], .second = encodes_[1], .none = encodes_[2]};
  }

  // The engine's word for the backend log (graphs off, registry full), once; empty otherwise.
  std::string take_notice() { return graphs_.take_notice(); }

 private:
  RifeFusedEngine() = default;
  static std::unique_ptr<RifeFusedEngine> for_key(const RifeFusedKey& key);
  // A block of the network, in the order of its layers.
  struct Block {
    std::unique_ptr<rife::Glue> glue;
    std::unique_ptr<Down> down;
    std::unique_ptr<residual::Chain> chain;
    std::unique_ptr<rife::Head> head;
  };
  // The parts of the network, their weights through loading. Empty, or why they are refused.
  std::expected<void, Refusal> build(const std::vector<RifeNativePiece>& pieces, cudaStream_t loading);
  std::expected<void, Refusal> add_block(const RifeNativePiece& piece, cudaStream_t loading);
  void lay_out();
  std::expected<void, Refusal> check_loaded(const std::shared_ptr<SharedActivations>& shared);
  // What the encoder does at this call: both frames, B alone (the encoding of the previous B becomes A's by
  // changing slot), nothing (the encoding of the previous call serves as is).
  enum class Encode : std::uint8_t { Both, Second, None };
  enum class Hint : std::uint8_t { None, TimesOnly, Follows };
  // What the chain redoes at this call: the encoder's work, A's slot.
  struct Pass {
    Encode encode = Encode::Both;
    unsigned a_slot = 0;
  };
  // Input and outputs of the shapes and type of the engine.
  std::expected<void, Refusal> check_tensors(std::span<const Tensor> inputs,
                                             std::span<const Tensor> outputs) const;
  // The chain, launched or captured depending on the caller.
  std::expected<void, Refusal> run(cudaStream_t stream, const SharedActivations& arena, const Tensor& input,
                                   std::span<const Tensor> outputs, const Pass& pass) const;
  std::expected<void, Refusal> enqueue_chain(cudaStream_t stream, const SharedActivations& arena,
                                             std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                             const Pass& pass);
  // The encoder's work at this call: encoded, the input whose pair the frames hold.
  static Encode choose_encode(Hint hint, std::optional<std::uintptr_t> encoded, std::uintptr_t input);
  void forget_passes();
  // The tables in the area whose start is base.
  rife::Tables tables(std::byte* base) const;
  // The pixels of an image reduced by scale, and the bytes of the motion before the mask.
  std::size_t points(int scale) const;
  std::size_t flow_bytes() const;

  std::unique_ptr<rife::Frames> frames_;
  std::unique_ptr<rife::Encoder> encoder_;
  std::vector<Block> blocks_;
  kernels::RifeFusedPlan plan_;
  int height_ = 0;
  int width_ = 0;
  bool motion_ = false;
  kernels::RifeWarp warp_ = kernels::RifeWarp::Bilinear;
  kernels::Window window_;  // set_window
  // Where each thing starts in the area, in bytes.
  struct Layout {
    std::array<std::size_t, rife::kFlowTables> flow{};
    std::size_t features = 0;
    std::size_t mask = 0;
    std::size_t motion = 0;  // of the image variant: from the last head to the image
    std::int64_t bytes = 0;
  };
  Layout layout_;
  std::vector<std::string> inputs_{"input"};
  std::vector<std::string> outputs_;
  std::shared_ptr<SharedActivations> zone_;
  std::uint64_t zone_generation_ = 0;

  // Graphs per address set (input, output or flow, mask), area, encoder work, A's slot and window: up to five
  // per address set when cold (Both, then Second and None on each slot), as many when warm.
  static constexpr std::size_t kMaxGraphs = 64;
  FusedGraphs graphs_{kMaxGraphs, "fused RIFE"};
  std::optional<std::uintptr_t>
      encoded_;  // the input whose pair the frames hold, if the last call ended well
  Hint hint_ = Hint::None;
  unsigned a_slot_ = 0;                     // where A is, in the frames
  std::array<std::uint64_t, 3> encodes_{};  // calls per encoder work (Encode), for the tests
};

}  // namespace kirari::gpu::cuda
