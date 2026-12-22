// The order in which a warp of the window attention works (nets/gmflow/window_attention.cuh), for the kernel
// and for the host.
//
// A pass compares its queries with a tile of keys after the other, and gathers the values of each. The
// softmax of a tile goes between the products of the next one, so that the tensor cores do not wait for it:
// the products of the tile i + 1 come before the sum over the values of the tile i.
//
// The tiles turn in the meantime, in two places for the keys and two for the values, by the parity of the
// step. All the warps take the same turns (kernels/turns.cuh); a turn asks for one tile at most, in the place
// of another:
// - what is asked at a turn is read once two more have begun: the first one waits for the copies, and the
//   second one for the warps where they were not over yet;
// - what is replaced at a turn was read before the end of the turn before.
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

// --- What a warp does in a pass ---

struct Seat {
  int query = -1;  // the tile of its queries; −1: none
  int stream = 0;  // the region they are in
  int steps = 0;   // those with keys for them
  int last = 0;    // the keys of the last of these steps that are not padding
  int all = 0;     // the steps of the pass
};
KIRARI_ORDER_FN Seat seat(const Job& job, int warp) {
  const int s = warp >= job.split ? 1 : 0;
  if (warp >= job.count) return {-1, s, 0, 0, job.steps};
  // Without an index known at run time, which would put the job in the memory of the kernel.
  const int query = s == 0 ? job.query[0] + warp : job.query[1] + warp - job.split;
  return {query, s, job.lengths >> (16 * s) & 0xffff, job.last >> (8 * s) & 255, job.steps};
}

// --- The order ---

enum class Tiles { kKeys, kValues };

// The steps of a pass, from its first one on: until `own`, there are keys for this warp; until `end`, for the
// other region of the pass.
struct Span {
  int own, end;
};

// The step i goes between the products of a warp that still has keys, or after those that it had.
template <typename Warp>
KIRARI_ORDER_FN void attend_step(Warp& w, int i, bool second, int own) {
  const Step soon = w.step_at(second ? i + 1 : i), later = w.step_at(i + 2);
  const auto middle = [&] {
    if (second) w.turn(Tiles::kKeys, i + 1, soon);
  };
  const auto compared = [&] {
    w.turn(Tiles::kValues, i, second ? Step{} : soon);
    w.fetch_values(i - 1);
  };
  const auto gathered = [&] {
    w.turn(Tiles::kKeys, i + 2, later);
    w.fetch_keys(i + 1);
  };
  if (i < own) {
    w.compare_and_weigh(i, middle, compared);
  } else {
    middle();
    if (i == own) w.weigh();
    compared();
  }
  if (i <= own)
    w.gather(i - 1, gathered);
  else
    gathered();
  if (i < own) w.keep();
}

// The steps of a block, from `first` on, once the tiles of the first two are there.
template <typename Warp>
KIRARI_ORDER_FN void attend_in_order(Warp& w, int first) {
  const auto idle = [&] { w.turn(Tiles::kKeys, 0, Step{}); };
  w.fetch_keys(first);
  for (;;) {
    const Span pass = w.span(first);
    const int own = pass.own, end = pass.end;
    const auto compared = [&] {
      idle();
      w.fetch_keys(first + 1);
    };
    if (first < own)
      w.compare(first, compared);
    else
      compared();
    w.clear();
    for (int i = first + 1; i < end; ++i) attend_step(w, i, i == first + 1, own);

    const bool single = end == first + 1;
    const Step soon = w.step_at(single ? end + 1 : end), later = w.step_at(end + 1);
    if (own == end) w.weigh();
    w.turn(single ? Tiles::kKeys : Tiles::kValues, single ? end + 1 : end, soon);
    w.fetch_values(end - 1);
    if (own == end)
      w.gather(end - 1, idle);
    else
      idle();
    if (!w.finish(end, [&] { w.turn(Tiles::kValues, end + 1, later); })) return;
    first = end;
    w.fetch_keys(first);
  }
}

}  // namespace kirari::gpu::cuda::gmflow

#undef KIRARI_ORDER_FN
