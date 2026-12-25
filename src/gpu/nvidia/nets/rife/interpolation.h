// What the engines that create an image between others have in common, RIFE (nets/rife/engine.h) and
// DistilDRBA (nets/drba/engine.h), seen as gpu::Engine: a chain of CUDA kernels queued on the backend's
// stream and captured in a single CUDA graph, one or two inputs, and an output, the image 1 × 3 × H × W, or
// two, its motion: the flow 1 × 4 × H × W and the mask 1 × 1 × H × W of the final warp. The images of an
// input are in its planes, or left where the chain has them (nets/rife/filled.h). What a call computes
// on its way lives in the lane's shared area (SharedActivations), or where its motion goes. Not the images
// and their encodings, which the engine keeps from one call to the next (gpu/image_ring.h). The backend
// orders the lanes on the engine: they never run it at the same time.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gpu/backend.h"
#include "gpu/image_ring.h"
#include "gpu/nvidia/nets/rife/encoder.h"
#include "gpu/nvidia/nets/rife/filled.h"
#include "gpu/nvidia/nets/rife/head.h"
#include "gpu/nvidia/nets/rife/tables.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/tensor_access.h"

namespace kirari::gpu::cuda {

namespace rife {
// The addresses of the inputs, the second zero without.
using Ring = ImageRing<std::array<std::uintptr_t, 2>>;
}  // namespace rife

class InterpolationEngine : public Engine {
 public:
  std::span<const std::string> input_names() const final { return is_.inputs; }
  std::span<const std::string> output_names() const final { return is_.outputs; }
  const std::string& name() const { return is_.name; }
  Shape input_shape() const { return {.dims = {1, is_.planes, is_.height, is_.width}}; }

  // Queues the chain on stream (arena: the area of stream's lane). The same addresses a third time: the
  // launch goes through a CUDA graph captured at the second. filled: how each input was; without it, whole
  // images in the planes.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                       std::span<const rife::Filled> filled = {});
  // Of the images left where they are, those that the next enqueue reads, as announced: a null handle for
  // the others.
  using Frames = std::array<Tensor, 3>;
  Frames frames_read(std::span<const Tensor> inputs, std::span<const rife::Filled> filled) const;

  // The next enqueue takes the same inputs, only the instant has changed: nothing to encode.
  void next_times_only() final { ring_.announce_same(); }
  // The next enqueue starts from the last images of the previous one: only its last image is to encode.
  void next_pair_follows() final { ring_.announce_follows(); }
  // The announcement forgotten: the backend refused the call before queuing the chain.
  void drop_hint() { ring_.drop_hint(); }
  // The calls by encoder work since loading (the tests of the kept encodings).
  rife::Ring::Counts encode_counts() const { return ring_.counts(); }

  // The engine's word for the backend log (graphs off, registry full), once; empty otherwise.
  std::string take_notice() { return graphs_.take_notice(); }

 protected:
  struct Identity {
    std::string name;     // in refusals and in the log ("fused RIFE")
    int planes = 0;       // of an input: its images, then the instant, the same value everywhere
    unsigned images = 0;  // that a call reads
    int height = 0;
    int width = 0;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
  };
  explicit InterpolationEngine(Identity identity)
      : is_(std::move(identity)), ring_(is_.images), graphs_(kMaxGraphs, is_.name) {}
  int height() const { return is_.height; }
  int width() const { return is_.width; }
  // Of an image: a plane of the inputs and outputs, in bytes.
  std::size_t plane() const {
    return static_cast<std::size_t>(is_.height) * static_cast<std::size_t>(is_.width) * sizeof(std::uint16_t);
  }
  const rife::Ring& ring() const { return ring_; }

  // The tables of the network (nets/rife/tables.h) in the area, from its start: scales, those of its flows to
  // the images, the coarsest first. Their bytes.
  std::int64_t lay_out(const std::array<int, rife::kFlowTables>& scales);
  rife::Tables tables(std::byte* area) const;

  // The end of a load: what a call needs of the area besides the motion of an image, then the trial of the
  // chain (sched/trial.h). motion: with the outputs of the motion.
  std::expected<void, Refusal> try_out(const std::shared_ptr<SharedActivations>& shared,
                                       std::int64_t work_bytes, bool motion);

  struct Call {
    std::span<const Tensor> inputs;
    std::array<rife::Source, 3> images;  // in the order of time
    kernels::Window window;              // of the images, in the planes of the input
    std::byte* area = nullptr;
    rife::Motion motion;
    void* image = nullptr;  // null: the motion is what the call gives
    rife::Ring::Pass pass;
  };
  // The instant of a call, on the card: after the two images of the first input.
  const void* time(const Call& call) const {
    return static_cast<const std::byte*>(tensor_address(call.inputs[0])) + 6 * plane();
  }
  // The chain, launched or captured depending on the caller.
  virtual std::expected<void, Refusal> chain(cudaStream_t stream, const Call& call) const = 0;

 private:
  // Whether the outputs of a call are those of a motion; a refusal if its tensors are not the engine's.
  std::expected<bool, Refusal> gives_motion(std::span<const Tensor> inputs,
                                            std::span<const Tensor> outputs) const;
  std::expected<void, Refusal> queue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                     std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                     std::span<const rife::Filled> filled);
  // The image of a call in the order of time: the first one of the first input, then the second of each.
  rife::Source source(std::span<const Tensor> inputs, std::span<const rife::Filled> filled,
                      unsigned image) const;

  Identity is_;
  // Where each table starts in the area, in bytes.
  struct Layout {
    std::array<int, rife::kFlowTables> scales{};
    std::array<std::size_t, rife::kFlowTables> flow{};
    std::size_t features = 0;
    std::size_t mask = 0;
  };
  Layout layout_;
  std::int64_t work_bytes_ = 0;
  rife::Ring ring_;
  std::shared_ptr<SharedActivations> zone_;
  std::uint64_t zone_generation_ = 0;
  // Per address set (inputs, outputs, images left where they are), area, windows and pass: at most two passes
  // per slot once warm, and the first one.
  static constexpr std::size_t kMaxGraphs = 64;
  FusedGraphs graphs_;
};

}  // namespace kirari::gpu::cuda
