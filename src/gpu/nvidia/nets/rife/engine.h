// Fused RIFE seen as a gpu::Engine (kernels/spec/rife_fused.h): the encoder and the blocks (low-resolution
// convolutions) through the native network of nets/rife/net.h, joined by the CUDA kernels of
// nets/rife/kernels.h, all queued on the backend's stream and captured in a single CUDA graph. The interface
// is that of the whole RIFE engine: an input 1 × 11 × H × W (rife_input) and an output 1 × 3 × H × W, or, for
// the motion variant, the flow 1 × 4 × H × W and the mask 1 × 1 × H × W. The intermediate buffers live in the
// lane's shared area (SharedActivations), above the activations of all the integer engines that share it (the
// area grows by their size when SPAN has the largest activations there). The encoder takes one frame at a
// time: a pair's encoding is kept from one call to the next, whole for another instant of the same pair
// (next_times_only), B's for A at the next pair (next_pair_follows), as long as no other engine has written
// to these buffers: a SPAN that passes between two calls on the same lane only writes below them.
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
#include "gpu/nvidia/nets/rife/net.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/verdict/keys.h"
#include "kernels/spec/rife_fused.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::cuda {

class RifeFusedEngine final : public Engine {
 public:
  // Tunes the native network on the pieces, takes the place of the intermediate buffers in shared and passes
  // a frame of zeros three times through the whole chain (a cold run, a graph capture, a replay): a kernel
  // that does not run on this device shows up here, at load time, not in the middle of playback. fast: f16
  // sums for the residual layers of its finer blocks (RifeNativeNet::create). Refusal: layers the kernels do
  // not take, memory, CUDA error of the test.
  static std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> load(
      const RifeFusedKey& key, const std::vector<RifeNativePiece>& pieces, bool fast,
      const std::shared_ptr<SharedActivations>& shared);
  ~RifeFusedEngine() override;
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
  std::expected<void, Refusal> finish_loading(const std::shared_ptr<SharedActivations>& shared);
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
  // The chain, launched or captured depending on the caller.
  std::expected<void, Refusal> run(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                   const Tensor& input, std::span<const Tensor> outputs, const Pass& pass);
  // The glue of block block (1 and after), from in (the input), the encodings at offsets encode_a and
  // encode_b and the Y of the earlier blocks to X_block. In native mode, the last block only writes its
  // compact flow.
  FusedGlueParams glue_params(const void* in, int block, std::byte* base, std::size_t encode_a,
                              std::size_t encode_b, bool native = false) const;
  std::expected<void, Refusal> launch_glue(cudaStream_t stream, const void* in, int block, std::byte* base,
                                           std::size_t encode_a, std::size_t encode_b);
  // Block b, from X_b to Y_b. A network that computes b's input on the fly (glues) redoes it from the glue;
  // its glue alone then does not have to run before it. finish (the last block of a network that can do the
  // end, null otherwise): the end is done in its last layer.
  std::expected<void, Refusal> run_block(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                         const void* in, int b, std::byte* base, std::size_t encode_a,
                                         std::size_t encode_b, const FusedFinishParams* finish = nullptr);
  // Does the network compute the input of block b on the fly?
  bool glued(int b) const { return net_->glues(b); }
  std::expected<void, Refusal> enqueue_chain(cudaStream_t stream,
                                             const std::shared_ptr<SharedActivations>& arena,
                                             std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                             const Pass& pass);
  // The encoder's work at this call, from the kept encoding (kept_) and the caller's hint.
  Encode choose_encode(const SharedActivations& arena, Hint hint, std::uintptr_t input) const;
  // The encoding and the Y of the last call are still in the area: same area, same place, no other engine has
  // written there since.
  bool kept_intact(const SharedActivations& arena) const;
  std::expected<void, Refusal> use_zone(const std::shared_ptr<SharedActivations>& zone);
  std::size_t scratch_offset_for(SharedActivations& zone);

  void forget_passes();
  // The parameters of the end of a pass: input in, area base (scratch_offset_ included), outputs.
  FusedFinishParams finish_params(const void* in, std::byte* base, std::span<const Tensor> outputs) const;
  // The pitch the end reads the last block's X at: its compact flow when the network computes that block on
  // the fly, its full X otherwise.
  int last_x_pitch() const {
    return glued(plan_.blocks - 1)
               ? kRifeCompactFlowPitch
               : pitch(kernels::rife_fused_x(plan_, plan_.blocks - 1, height_, width_).channels);
  }
  // Does the last block do the end: the network can do it for finish.
  bool fused_end(const FusedFinishParams& finish) const { return net_->can_finish(plan_.blocks - 1, finish); }

  std::unique_ptr<RifeNativeNet> net_;  // the encoder and the blocks
  kernels::RifeFusedPlan plan_;
  int height_ = 0;
  int width_ = 0;
  bool motion_ = false;
  kernels::RifeWarp warp_ = kernels::RifeWarp::Bilinear;
  kernels::Window window_;  // set_window
  kernels::RifeFusedLayout layout_;
  // The blocks read X and write Y in HWC8 format: the per-pixel pitch of a tensor of channels channels.
  static int pitch(int channels) { return kernels::rife_fused_hwc8_pitch(channels); }
  // Start of the intermediate buffers in the area: above the network's work area and the activations of the
  // other networks of the same area (SharedActivations::activation_peak).
  std::size_t scratch_offset_ = 0;
  std::int64_t own_activation_ = 0;  // the network's work area
  std::vector<std::string> inputs_{"input"};
  std::vector<std::string> outputs_;
  std::shared_ptr<SharedActivations> zone_;

  std::uint64_t zone_generation_ = 0;  // the generation of zone_ at use_zone

  // Graphs per address set (input, output or flow, mask), area, encoder work, A's slot, first block and
  // window: up to five per address set when cold (Both, then Second and None on each slot), as many when
  // warm.
  static constexpr std::size_t kMaxGraphs = 64;
  FusedGraphs graphs_{kMaxGraphs, "fused RIFE"};
  // The encoding that the last call carried through to the end left in the area, and the input it read.
  // Reused only if the area is the same and no other engine has written there since.
  struct Kept {
    std::uintptr_t input = 0;
    const void* zone = nullptr;
    std::uint64_t generation = 0;
    std::size_t offset = 0;  // scratch_offset_ of the call
  };
  std::optional<Kept> kept_;
  Hint hint_ = Hint::None;
  unsigned a_slot_ = 0;                     // the slot of A's kept encoding (kept_)
  std::array<std::uint64_t, 3> encodes_{};  // calls per encoder work (Encode), for the tests
};

}  // namespace kirari::gpu::cuda
