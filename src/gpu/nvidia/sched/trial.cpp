#include "gpu/nvidia/sched/trial.h"

#include <format>
#include <utility>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/sched/graphs.h"
#include "gpu/nvidia/verdict/fused_trial_refusal.h"

namespace kirari::gpu::cuda {

std::expected<void, Refusal> trial_on_zeros(std::string_view who, std::span<const std::size_t> bytes,
                                            const TrialPass& pass, const std::function<void()>& forget) {
  FusedScratch scratch;
  const auto failed = [who](cudaError_t error, std::string_view step) {
    return std::unexpected(trial_cuda_refusal(error, std::format("{}: trial at load ({})", who, step)));
  };
  if (bytes.size() > scratch.buffers.size())
    return refuse(RefusalCode::GraphInvalid, std::format("{}: too many buffers for the trial at load", who));
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    if (const cudaError_t e = device_malloc(&scratch.buffers[i], bytes[i]); e != cudaSuccess)
      return failed(e, "cudaMalloc");
    if (const cudaError_t e = cudaMemset(scratch.buffers[i], 0, bytes[i]); e != cudaSuccess)
      return failed(e, "cudaMemset");
  }
  if (const cudaError_t e = cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking);
      e != cudaSuccess)
    return failed(e, "cudaStreamCreate");
  // The trial writes into the lane's shared area, on a stream of its own: the work still in flight on the
  // lanes (SPAN, another engine) finishes first. The engine declares what it writes there at its enqueue:
  // another one that kept something there redoes it.
  if (auto ok = drain_trial_device(std::format("{}: end of the lanes before the trial", who)); !ok) return ok;
  std::expected<void, Refusal> tried;
  for (int i = 0; i < 3 && tried; ++i) {
    // In two statements: the arguments of a call are evaluated in any order, and the end that the drain
    // proves is this pass's.
    auto queued = pass(scratch.stream, std::span(scratch.buffers).first(bytes.size()));
    tried = fused_trial::finish_outcome(
        std::move(queued), drain_trial(scratch.stream, std::format("{}: end of the trial at load", who)));
  }
  forget();
  return tried;
}

}  // namespace kirari::gpu::cuda
