// Fused DistilDRBA seen as a gpu::Engine (kernels/spec/drba_fused.h): the encoder as a batch of three frames
// and blocks 0 to 2 (low-resolution convolutions) through our kernels, joined by the CUDA kernels of
// nets/drba/kernels.h, all queued on the backend's stream and captured in a single CUDA graph. The interface
// is that of the whole DistilDRBA engine: two inputs "pair01" and "pair12" of 1 × 7 × H × W (rife_input) and
// one output "out" of 1 × 3 × H × W. The intermediate buffers live in the lane's shared area
// (SharedActivations), above the activations of the other networks that share it: a SPAN that passes between
// two calls on the same lane only writes below them.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "gpu/backend.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/bench.h"
#include "gpu/nvidia/nets/drba/net.h"
#include "gpu/nvidia/nets/rife/net.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/verdict/keys.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::cuda {

class DrbaFusedEngine final : public Engine {
 public:
  // At 1920×1088 with a downscale of 4, the dedicated kernels; at any other size, the common convolution
  // engine (generic). tuned: the measurement card (tuned_card), which alone takes the hot and cold glue, the
  // shared finish tile and the interleaved B0 → B1 glue tuned on it.
  static std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> load_cuda(
      const DrbaFusedKey& key, const std::shared_ptr<SharedActivations>& shared,
      const std::array<RifeNativePiece, 4>& recipe, bool tuned, bool float_tail = false);
  // The sizes of the dedicated kernels, whose block-2 tail sums in f16 unless float_tail.
  static bool dedicated(const DrbaFusedKey& key) {
    return key.width == 1920 && key.height == 1088 && key.plan.tail == 4;
  }
  bool generic() const { return generic_ != nullptr; }
  ~DrbaFusedEngine() override;
  DrbaFusedEngine(const DrbaFusedEngine&) = delete;
  DrbaFusedEngine& operator=(const DrbaFusedEngine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  Shape input_shape() const { return {.dims = {1, kernels::kDrbaFusedInputPlanes, height_, width_}}; }

  // Queues the chain on stream (arena: the area of stream's lane). The same addresses a third time: the
  // launch goes through a CUDA graph captured at the second. One output: the frame; two: the flow and the
  // mask of the final warp (motion variant, the warp after SPAN).
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                       bool scalar_time = false);

  // The next enqueue takes the same pairs, only the time has changed.
  void next_times_only() override { times_only_next_ = true; }
  // The announcement forgotten: the backend refused the call before queuing the chain.
  void drop_hint() { times_only_next_ = false; }

  // The engine's word for the backend log (graphs off, registry full), once; empty otherwise.
  std::string take_notice() { return graphs_.take_notice(); }

 private:
  DrbaFusedEngine() = default;
  // The chain, launched or captured depending on the caller. outputs: the frame (1 × 3), or the flow (1 × 4)
  // and the mask (1 × 1) of the motion variant. times_only: pre only writes the time planes, the encoder and
  // post are skipped.
  std::expected<void, Refusal> run(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                   std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                   bool times_only, bool scalar_time);
  std::expected<void, Refusal> run_blocks(cudaStream_t stream,
                                          const std::shared_ptr<SharedActivations>& arena, const void* pair01,
                                          bool times_only, bool scalar_time);
  std::expected<void, Refusal> enqueue_chain(cudaStream_t stream,
                                             const std::shared_ptr<SharedActivations>& arena,
                                             std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                             bool times_only, bool scalar_time);
  std::expected<void, Refusal> use_zone(const std::shared_ptr<SharedActivations>& zone);
  // The buffers taken again above the activations if arena is no longer the area set, has grown, has changed
  // generation, or if an integer engine climbs higher than them there.
  std::expected<void, Refusal> follow_zone(const std::shared_ptr<SharedActivations>& arena);
  std::size_t scratch_offset_for(SharedActivations& zone);

  void set_layout();
  static std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> load_generic(
      const DrbaFusedKey& key, const std::shared_ptr<SharedActivations>& shared,
      const std::array<RifeNativePiece, 4>& recipe);
  std::expected<void, Refusal> encode_generic(cudaStream_t stream, std::byte* base);
  std::expected<void, Refusal> block_generic(cudaStream_t stream, std::byte* base, int block);
  std::unique_ptr<DrbaBatchEncoder> cuda_encode_;
  std::array<std::unique_ptr<DrbaCoarseNative>, 2> coarse_;
  std::size_t cuda_encode_offset_ = 0;
  std::unique_ptr<DrbaTailNative> tail_;
  // The generic direct path: the network, its work area and the per-pixel inputs and outputs.
  std::unique_ptr<RifeNativeNet> generic_;
  DeviceBuffer generic_workspace_, generic_in_, generic_out_;
  kernels::DrbaFusedPlan plan_;
  int height_ = 0;
  int width_ = 0;
  // The measurement card at 1920 × 1088: shared Resize in the finish, interleaved B0 → B1 glue, and the glue
  // into the last block fused with its narrow tile (the tail refuses it anywhere else).
  bool tuned_ = false;
  bool packed_tail_ = false;
  std::size_t packed_x_ = 0;
  kernels::DrbaFusedLayout layout_;
  // Start of the intermediate buffers in the area: above the activations of the other networks of the same
  // area (SharedActivations::activation_peak).
  std::size_t scratch_offset_ = 0;
  std::vector<std::string> inputs_{"pair01", "pair12"};
  std::vector<std::string> outputs_{"out"};
  std::shared_ptr<SharedActivations> zone_;

  std::uint64_t zone_generation_ = 0;  // the generation of zone_ at use_zone

  // Graphs per address set (pair01, pair12, output or flow, mask), area and variant: two per address set,
  // full and time only.
  static constexpr std::size_t kMaxGraphs = 16;
  FusedGraphs graphs_{kMaxGraphs, "fused DistilDRBA"};
  // What the last call carried through to the end left in the area: downscaled frames and encodings of these
  // pairs. Reused only if the area is the same and no other engine has written to these buffers.
  struct Kept {
    std::uintptr_t pair01 = 0;
    std::uintptr_t pair12 = 0;
    const void* zone = nullptr;
    std::uint64_t generation = 0;
    std::size_t offset = 0;  // scratch_offset_ of the call
  };
  std::optional<Kept> kept_;
  bool times_only_next_ = false;
};

}  // namespace kirari::gpu::cuda
