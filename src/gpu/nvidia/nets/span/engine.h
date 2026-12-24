// The native SPAN (nets/span/net.h) seen as a gpu::Engine: the CUDA backend loads it from a ".span8" package
// drawn from the ONNX, in FP16 (docs/engines.md). The kernels run on the backend's stream; their intermediate
// buffers live in the lane's activation area (SharedActivations), shared with the other networks. The body of
// the network is captured as a CUDA graph per input address (at most kMaxGraphs per whole or masked mode),
// the tail (to_pixel, fused DepthToSpace) launched directly with the output address: one cudaGraphLaunch and
// one launch per frame.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gpu/backend.h"
#include "gpu/graph_book.h"
#include "gpu/nvidia/nets/span/net.h"
#include "gpu/nvidia/nets/span/view.h"
#include "gpu/nvidia/sched/activations.h"

namespace kirari::gpu::cuda {

struct NativeReference;  // verdict/span_fp8_check.h

// The key of an Artifact of this engine: image_key.h, prefix kSpanKeyPrefix. The file of a package, whole.
// Refusal FileUnreadable.
std::expected<std::vector<std::byte>, Refusal> read_span_fp8_package(const std::filesystem::path& path);
// The extension of a package: ".span8".
bool is_span_fp8_package(const std::filesystem::path& path);

class SpanFp8Engine final : public Engine {
 public:
  // Reads the package, checks that it is the one of the key (crc), uploads the weights, passes a frame of
  // zeros through the kernels (a kernel that does not run on this device shows up here, at load time, not in
  // the middle of playback), then takes its work area in shared. Refusal: unreadable file or package, FP8
  // package (without the fp16 flag), package rewritten since the build (GraphInvalid), size or device the
  // kernels do not take, memory. With f16 sums, the resident Winograd is tried on every card that can hold
  // it, against the direct kernels, then its form with f16 sums around the blocks, against it. Without it,
  // vertical_winograd is: on the measurement card (tuned_card), the row pairs at 1080p of the eight-block C64
  // FP16 SPAN and of the official Performance C48 packages, including Sharp1 with its second direct 3×3. Each
  // is kept only if at least 2 % faster at load than the one in place (kernel_trial.h).
  static std::expected<std::unique_ptr<SpanFp8Engine>, Refusal> load(
      const std::filesystem::path& package, std::uint32_t crc, int height, int width,
      const std::shared_ptr<SharedActivations>& shared, bool vertical_winograd = false,
      bool sharp1_winograd = true);
  ~SpanFp8Engine() override;
  SpanFp8Engine(const SpanFp8Engine&) = delete;
  SpanFp8Engine& operator=(const SpanFp8Engine&) = delete;

  std::span<const std::string> input_names() const override { return inputs_; }
  std::span<const std::string> output_names() const override { return outputs_; }
  Shape input_shape() const { return input_; }
  Shape output_shape() const { return output_; }

  // Sets the addresses and launches the kernels on stream. arena: the area of stream's lane.
  std::expected<void, Refusal> enqueue(cudaStream_t stream, const std::shared_ptr<SharedActivations>& arena,
                                       std::span<const Tensor> inputs, std::span<const Tensor> outputs);
  // enqueue in two steps: enqueue_body checks the tensors, sets the area and launches the body; enqueue_tail
  // launches to_pixel, which writes outputs[0] and, if ring carries a surface, the ring slot. In between, the
  // caller can wait for the slot on stream. ring: the tail will write the ring; with the surface alone
  // (outputs empty), the requested tiles (next_span_tiles) are dropped and the frame is computed whole, with
  // the tensor they are kept and written into both.
  std::expected<void, Refusal> enqueue_body(cudaStream_t stream,
                                            const std::shared_ptr<SharedActivations>& arena,
                                            std::span<const Tensor> inputs, std::span<const Tensor> outputs,
                                            bool ring = false);

  // Moving tiles (gpu::Engine, nets/span/engine.cpp).
  kernels::SpanTileGrid span_tile_grid() const override;
  bool next_span_tiles(std::span<const std::uint8_t> core, int shift_x, int shift_y,
                       const Tensor* previous) override;
  // The previous output that the next call will read to shift or copy it: one more read to declare to the
  // lanes (LaneHazards), like its input; null without a tile request or in place.
  const Tensor* tile_read() const { return tile_job_ && tile_job_->reads ? &tile_job_->source : nullptr; }
  std::expected<void, Refusal> enqueue_tail(cudaStream_t stream, std::span<const Tensor> outputs,
                                            const SpanFp8Ring& ring);

  // The engine's word for the log (graphs or compact area), once; empty otherwise.
  std::string take_notice() {
    if (!runtime_notice_.empty()) return std::exchange(runtime_notice_, {});
    auto notice = full_graphs_.book.take_notice();
    return notice.empty() ? tiled_graphs_.book.take_notice() : notice;
  }
  const GraphCounters& graph_counters(bool tiled = false) const {
    return (tiled ? tiled_graphs_ : full_graphs_).book.counters();
  }
  // The PSNR of the card against the CPU computation at load time (span_fp8_check.h); empty for a frame too
  // small to judge.
  std::optional<double> native_check_db() const { return native_check_db_; }
  // The sums of the loaded package: f32 with acc32 (Quality level). For the log.
  SpanNativeSums sums() const { return sums_; }
  std::string_view winograd_notice() const { return winograd_notice_; }

 private:
  SpanFp8Engine() = default;
  // A Winograd net against the one in place: true if it takes its place.
  std::expected<bool, Refusal> try_winograd_net(const NativeReference& reference, SpanFp8Weights weights,
                                                void* workspace, SpanWinograd winograd);
  // The resident Winograd, on every card that can hold its weights and at every size, then its f16 sums
  // around the blocks: true if either takes the place of the direct kernels.
  std::expected<bool, Refusal> try_resident(const NativeReference& reference, const SpanFp8Weights& weights,
                                            void* workspace);
  std::expected<void, Refusal> try_direct_relu(SpanFp8Weights weights, void* workspace, int height,
                                               int width);
  std::expected<void, Refusal> validate_nets(const NativeReference& reference, const SpanFp8Weights& weights,
                                             void* workspace, bool vertical_winograd);
  std::expected<void, Refusal> place_for_load(const NativeReference& reference, const SpanFp8Weights& weights,
                                              const std::shared_ptr<SharedActivations>& shared,
                                              bool vertical_winograd, bool& allocation_refused);
  std::expected<void, Refusal> use_zone(const std::shared_ptr<SharedActivations>& zone);
  // The body on stream: replayed, captured or launched directly depending on the registry.
  std::expected<void, Refusal> body(cudaStream_t stream, const void* source, bool tiled);
  void drop_graphs();
  // Moving tiles: the request taken for this call, shift of the previous output and masks uploaded. True: the
  // body is launched masked. The masks keep their address for the life of the engine.
  std::expected<bool, Refusal> start_tiles(cudaStream_t stream, std::uintptr_t output);
  bool allocate_tiles();
  void end_tiles();
  void release_tiles();

  struct TileJob {
    std::vector<std::uint8_t> core;
    int shift_x = 0;  // input pixels
    int shift_y = 0;
    std::uintptr_t previous = 0;  // address of the previous output; 0: already in the output
    Tensor source;                // the tensor of the previous output, if reads
    bool reads = false;
  };
  static constexpr int kTileStages = 4;  // mask uploads in flight at most
  std::optional<TileJob> tile_job_;
  bool tiles_on_ = false;                // the current call computes by tiles (enqueue_body → enqueue_tail)
  std::uint32_t* tile_masks_ = nullptr;  // device: one mask per layer of the body, then the core
  std::vector<std::uint8_t> uploaded_core_;  // core whose masks are already queued on the device
  std::array<std::uint32_t*, kTileStages> tile_staging_{};  // host, pinned
  std::array<cudaEvent_t, kTileStages> tile_sent_{};
  int tile_stage_ = 0;

  static constexpr std::size_t kMaxGraphs = 4;
  static constexpr int kCaptureAttempts = 3;
  struct BodyGraphs {
    GraphBook<std::uintptr_t> book{kMaxGraphs, kCaptureAttempts};
    std::vector<cudaGraphExec_t> execs;  // stored by the registry index
  };
  // A refusal or another address in the masked path does not disturb the graphs of the whole frame.
  BodyGraphs full_graphs_, tiled_graphs_;
  std::optional<double> native_check_db_;
  enum class PerformanceFp16 : std::uint8_t { None, Standard, Sharp1 };
  PerformanceFp16 performance_fp16_ = PerformanceFp16::None;
  SpanNativeSums sums_ = SpanNativeSums::F16;
  std::string winograd_notice_;
  std::string runtime_notice_;

  std::unique_ptr<SpanFp8Net> net_;
  std::vector<std::string> inputs_{"input"};
  std::vector<std::string> outputs_{"output"};
  Shape input_;
  Shape output_;
  std::shared_ptr<SharedActivations> zone_;  // the area where the kernels are placed
  std::uint64_t generation_ = 0;
};

}  // namespace kirari::gpu::cuda
