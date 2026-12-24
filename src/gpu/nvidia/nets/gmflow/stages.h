// The order in which the kernel of the MLP takes its weights (nets/gmflow/dense.cuh), for the host and the
// kernel. The hidden layer goes by slices of 64 channels. While a slice goes through the GELU, the products
// of the next one are made: the first product of a slice comes before the second one of the slice before.
//
// tests/unit/gpu/gmflow_windows_test.cpp replays it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <numeric>
#include <vector>

#include "gpu/nvidia/nets/gmflow/shares.h"

#ifdef __CUDACC__
#define KIRARI_STAGES_HD __host__ __device__
#else
#define KIRARI_STAGES_HD
#endif

namespace kirari::gpu::cuda::gmflow {

inline constexpr int kSlice = 64;       // hidden channels
inline constexpr int kGroup = 128;      // tokens of a block
inline constexpr int kFirstStages = 4;  // of a slice for [x, message] · W1, 64 inputs each
inline constexpr int kLastStages = 2;   // of a slice for GELU · W2, 32 hidden channels each
inline constexpr int kStages = kFirstStages + kLastStages;

// 8 KB of weights: 64 inputs by 64 hidden channels, or 32 by the 128 outputs.
struct Stage {
  bool second;
  int slice, index;
};

// In memory, W1 for the slice s is followed by W2 for the slice s - 1.
KIRARI_STAGES_HD constexpr Stage stored_at(int place) {
  const int slice = place / kStages, index = place % kStages;
  if (index < kFirstStages) return {false, slice, index};
  return {true, slice - 1, index - kFirstStages};
}

// The slices [from, to) of a pass take three runs of stages that follow one another there: W1 for the first
// slice, then W1 for each of the next ones with W2 for the one before it, then W2 for the last slice.
struct Run {
  int place, stages;
};
inline constexpr int kRuns = 3;
KIRARI_STAGES_HD constexpr Run run(const Part& part, int i) {
  if (i == 0) return {part.from * kStages, kFirstStages};
  if (i == 1) return {(part.from + 1) * kStages, (part.to - part.from - 1) * kStages};
  return {part.to * kStages + kFirstStages, kLastStages};
}

// The passes over images of so many tokens, row by row, shared between the SMs. They go from the last rows of
// the images to the first ones, all the SMs side by side, as the waves of the attentions go the other way
// (nets/gmflow/windows.h): what the last wave has left in the L2 is read first, and what the first wave of
// the next block starts from is written last.
inline Shares share_tokens(int images, int tokens, int slices, const Costs& c, int sms) {
  const auto at = [](int i) { return static_cast<std::size_t>(i); };
  const int passes = (images * tokens + kGroup - 1) / kGroup;
  Shares s = share(std::vector<int>(at(passes), slices), c, sms);
  std::vector<int> upwards(at(passes)), of(at(passes));
  std::iota(upwards.begin(), upwards.end(), 0);
  std::ranges::stable_sort(upwards, std::ranges::greater{}, [&](int pass) { return pass * kGroup % tokens; });
  for (int turn = 0, next = 0; next < passes; ++turn)
    for (const Block& b : s.blocks) {
      if (b.first + turn >= b.last || (turn == 0 && b.gives != 0)) continue;  // another SM ends this pass
      of[at(s.parts[at(b.first + turn)].pass)] = upwards[at(next++)];
    }
  for (Part& part : s.parts) part.pass = of[at(part.pass)];
  return s;
}

}  // namespace kirari::gpu::cuda::gmflow

#undef KIRARI_STAGES_HD
