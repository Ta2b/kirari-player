// Complete GMFlow at the boundary of the "flow" engine of GMFSS's native pair.
#pragma once

#include <array>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <span>

#include "core/types.h"
#include "onnx/gmfss_pair_split.h"

namespace kirari::gpu::cuda {

struct GmflowPairOutput {
  std::array<void*, 2> half;                      // two [3][h][w] FP16 frames
  std::array<void*, onnx::kGmfssPairFlows> flow;  // level 1/2/3, then reverse direction, two FP16 planes
  void* metric = nullptr;                         // 14 FP16 planes at the size of the fusion
};

class GmflowPairFlowNet {
 public:
  virtual ~GmflowPairFlowNet() = default;
  // flow_height × flow_width: the size where GMFlow estimates the motion, multiples of 32 at most the fusion;
  // 0: the fusion.
  static std::expected<std::unique_ptr<GmflowPairFlowNet>, Refusal> create(std::span<const std::byte> pair,
                                                                           int height, int width,
                                                                           bool fast = false,
                                                                           int flow_height = 0,
                                                                           int flow_width = 0);
  // The host state of a call: A's features taken from the previous call, and the half of their buffer where
  // they are. What record queues depends on it only through it: a captured graph puts it in its key.
  struct State {
    bool reuse_left = false;
    bool swapped = false;
  };
  // Fast GMFlow (f16 sums at the quarter) runs: asked for, on the measurement card, and not refused.
  virtual bool fast() const = 0;
  // follows: A is exactly the same source as B of the last call.
  virtual State state(cudaStream_t stream, bool follows) const = 0;
  // The two full frames [2][3][2h][2w] FP16, in state s, without touching the state.
  virtual cudaError_t record(cudaStream_t stream, const void* frames, const GmflowPairOutput& out,
                             State s) const = 0;
  // The state after a call in state s, queued or replayed by a graph: ok, the work was queued.
  virtual void commit(cudaStream_t stream, State s, bool ok) const = 0;
  // A whole call. One instance per lane.
  cudaError_t run(cudaStream_t stream, const void* frames, const GmflowPairOutput& out,
                  bool follows = false) const {
    const State s = state(stream, follows);
    const cudaError_t e = record(stream, frames, out, s);
    commit(stream, s, e == cudaSuccess);
    return e;
  }
};

}  // namespace kirari::gpu::cuda
