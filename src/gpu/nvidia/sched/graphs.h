// What the fused engines (RIFE, DistilDRBA, TemporalFix, GMFSS) share: their CUDA graphs, a chain of native
// convolution blocks and glue kernels captured as a single graph per address set, the buffers of their test
// at load time and the tensors of their stages. The registry is GraphBook, the native SPAN's: same bounded
// captures, same eviction of stale address sets, same healing after a series of successful replays (a resume
// from sleep does not turn the graphs off for the whole session), same counters and same notice.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "gpu/backend.h"
#include "gpu/graph_book.h"

namespace kirari::gpu::cuda {

// An FP16 tensor n × c × h × w at the address handle + offset.
inline Tensor fused_tensor(std::uintptr_t handle, std::uint64_t offset, std::int64_t c, int h, int w,
                           std::int64_t n = 1) {
  return Tensor{.type = TensorType::F16, .shape = {.dims = {n, c, h, w}}, .handle = handle, .offset = offset};
}

// The addresses of tensors as one graph key word (64-bit FNV-1a); 0 for no tensor.
inline std::uintptr_t fused_key(std::span<const Tensor> tensors) {
  std::uint64_t h = tensors.empty() ? 0U : 14695981039346656037ULL;
  for (const Tensor& t : tensors)
    h = (h ^ static_cast<std::uint64_t>(t.handle + t.offset)) * 1099511628211ULL;
  return static_cast<std::uintptr_t>(h);
}

// The buffers and the stream of the test at load time, freed whatever happens.
struct FusedScratch {
  std::array<void*, 3> buffers{};
  cudaStream_t stream = nullptr;
  FusedScratch() = default;
  FusedScratch(const FusedScratch&) = delete;
  FusedScratch& operator=(const FusedScratch&) = delete;
  ~FusedScratch() {
    if (stream != nullptr) cudaStreamDestroy(stream);
    for (void* buffer : buffers) {
      if (buffer != nullptr) cudaFree(buffer);
    }
  }
};

class FusedGraphs {
 public:
  // The input and output addresses (0 for a free place), the activation area, its generation, and a variant
  // flag (DistilDRBA: time only).
  using Key = std::array<std::uintptr_t, 7>;
  static constexpr int kCaptureAttempts = 3;

  // who: the engine's name in refusals and in the log ("fused RIFE").
  FusedGraphs(std::size_t capacity, std::string who);
  ~FusedGraphs();  // destroys the graphs; the counters go to the module log
  FusedGraphs(const FusedGraphs&) = delete;
  FusedGraphs& operator=(const FusedGraphs&) = delete;

  // Forgets all graphs (area changed, end of the test at load time); the failure series restart from zero
  // (GraphBook::clear).
  void clear();
  // The chain queued on stream by run(): replayed by key's graph, captured on the second pass, or launched
  // directly (first pass, registry full, graphs off). A refused capture or replay is not a refusal: run()
  // does the work directly. A sticky error: context lost.
  template <typename Run>
  std::expected<void, Refusal> launch(cudaStream_t stream, const Key& key, Run&& run) {
    if (book_.skip()) return run();
    const GraphBook<Key>::Pick pick = book_.next(key);
    if (pick.step == GraphStep::Direct || pick.step == GraphStep::Overflow || pick.step == GraphStep::Warm)
      return run();  // Warm: the first launch makes its allocations outside the capture
    if (execs_.size() <= pick.index) execs_.resize(pick.index + 1, nullptr);
    if (pick.step == GraphStep::Capture) {
      destroy(pick.index);  // a slot taken over by another address set keeps the old graph
      cudaGraph_t captured = nullptr;
      std::expected<void, Refusal> queued;
      cudaError_t error = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
      if (error == cudaSuccess) {
        queued = run();
        error = cudaStreamEndCapture(stream, &captured);  // also ends an invalidated capture
      }
      const std::expected<bool, Refusal> ready = instantiate(pick.index, error, captured, queued);
      if (!ready) return std::unexpected(ready.error());
      if (!*ready) return run();  // capture refused: nothing ran, the direct launch does the work
    }
    const std::expected<bool, Refusal> replayed = replay(stream, pick.index);
    if (!replayed) return std::unexpected(replayed.error());
    if (*replayed) return {};
    return run();  // replay refused: direct launch, recapture on the next pass
  }

  // The word for the backend log (graphs off, registry full), once; empty otherwise.
  std::string take_notice() { return book_.take_notice(); }
  const GraphCounters& counters() const { return book_.counters(); }

 private:
  void destroy(std::size_t index);
  // The captured graph instantiated in execs_[index]: true; false if the capture is refused (counted by the
  // registry, which turns the graphs off after kCaptureAttempts refusals in a row); a refusal if the error is
  // sticky. captured is destroyed in every case.
  std::expected<bool, Refusal> instantiate(std::size_t index, cudaError_t error, cudaGraph_t captured,
                                           const std::expected<void, Refusal>& queued);
  // The graph of index replayed: true; false on a refusal without a sticky error (graph destroyed, counted);
  // a refusal if the error is sticky.
  std::expected<bool, Refusal> replay(cudaStream_t stream, std::size_t index);

  GraphBook<Key> book_;
  std::vector<cudaGraphExec_t> execs_;  // the graphs, stored by the registry index
  std::string who_;
};

}  // namespace kirari::gpu::cuda
