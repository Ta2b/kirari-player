// The order of the window attention (nets/gmflow/window_attention.cuh), for the kernel and for the host: what
// a warp does in a pass, and the tiles that each turn needs.
//
// tests/unit/gpu/gmflow_windows_test.cpp replays it.
#pragma once

#include "gpu/nvidia/nets/gmflow/windows.h"

#ifdef __CUDACC__
#define KIRARI_ORDER_FN __device__ __forceinline__
#else
#define KIRARI_ORDER_FN inline
#endif

namespace kirari::gpu::cuda::gmflow {

struct Seat {
  int query = -1;  // the tile of its queries; −1: none
  int stream = 0;  // the region they are in
  int steps = 0;   // those with keys for them
  int all = 0;     // the steps of the pass
};
KIRARI_ORDER_FN Seat seat(const Job& job, int warp) {
  const int s = warp >= job.split ? 1 : 0;
  if (warp >= job.count) return {-1, s, 0, job.steps};
  // Without an index known at run time, which would put the job in the memory of the kernel.
  const int query = s == 0 ? job.query[0] + warp : job.query[1] + warp - job.split;
  return {query, s, job.lengths >> (16 * s) & 0xffff, job.steps};
}

// The tiles of the turns of a block, one turn after the other. A pass of n steps takes n + 1 of them: the
// turn u needs the keys of the step u and the values of the step u - 1. jobs(i): the job i of the launch.
template <typename Jobs>
class Course {
 public:
  KIRARI_ORDER_FN Course(const Jobs& jobs, int first, int last) : jobs_(jobs), next_(first), last_(last) {
    enter();
  }
  // Of a region; −1: none.
  KIRARI_ORDER_FN int keys(int stream) const { return tile(stream, turn_); }
  KIRARI_ORDER_FN int values(int stream) const { return tile(stream, turn_ - 1); }
  KIRARI_ORDER_FN void advance() {
    if (++turn_ > steps_) enter();
  }

 private:
  KIRARI_ORDER_FN int tile(int stream, int step) const {
    return static_cast<unsigned>(step) < static_cast<unsigned>(length_[stream]) ? tile_[stream] + step : -1;
  }
  KIRARI_ORDER_FN void enter() {
    turn_ = 0;
    if (next_ == last_) {
      length_[0] = length_[1] = 0;
      steps_ = 0x7fffffff;
      return;
    }
    const Job job = jobs_(next_++);
    steps_ = job.steps;
    tile_[0] = job.keys[0];
    tile_[1] = job.keys[1];
    length_[0] = job.lengths & 0xffff;
    length_[1] = job.lengths >> 16;
  }

  Jobs jobs_;
  int next_, last_;  // the next pass, the end of the block
  int turn_ = 0, steps_ = 0;
  int tile_[kStreams] = {}, length_[kStreams] = {};
};

}  // namespace kirari::gpu::cuda::gmflow

#undef KIRARI_ORDER_FN
