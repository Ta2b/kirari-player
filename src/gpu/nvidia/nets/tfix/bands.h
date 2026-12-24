// How much of a TemporalFix window the launches on CUDA do at once (docs/temporalfix.md), without CUDA, so
// that the L2 still has what one leaves to the next.
//
// The blocks take the supports by turns. The end of the window goes over the image by bands of columns, as
// high as the image, for the six supports together: in a band the confidence's input, its head and the blend
// follow each other.
//
// The L2 sends what is written back to the memory once its results take about half of it
// (docs/cuda-kernels.md, "What the L2 keeps"): a band has as many columns as stay below. On a card whose L2
// holds too little to keep its multiprocessors busy, the whole image and all the supports go at once, through
// the memory.
//
// tests/unit/gpu/tfix_bands_test.cpp replays the bands on the host.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda::tfix {

// The supports of a turn. points: of the image of the separable layers; bytes: of what the first layer and
// two of those leave for a support.
inline int supports_at_once(std::int64_t points, std::int64_t bytes, int sms, std::int64_t cache) {
  constexpr int kAll = kernels::kTfixSupports;
  // Of the L2: what a turn may leave, more than half as each launch throws away what the ones before have
  // finished with; past the second one, taking the supports one by one keeps nothing.
  constexpr double kHeld = .7, kLost = 1.5;
  constexpr int kLeastPoints = 700;  // for each multiprocessor
  const auto of_cache = [&](int supports) {
    return static_cast<double>(supports * bytes) / static_cast<double>(cache);
  };
  int supports = kAll;
  while (supports > 1 && (kAll % supports != 0 || of_cache(supports) > kHeld)) --supports;
  const bool busy = supports * points >= std::int64_t{kLeastPoints} * sms;
  return busy && of_cache(supports) < kLost ? supports : kAll;
}

// The columns that a strip writes, in the head and in the blend, and those that the head's layers read
// around.
inline constexpr int kHeadStrip = 26, kBlendStrip = 30, kHeadAround = 3;
// Bytes per point and support of the planes between the input and the head (Planes, confidence.h).
inline constexpr int kPlanes = 36;

struct Band {
  int first = 0, strips = 0;  // of the head
  // Of the planes: columns of the image, with one of zeros on each side of it, −1 and the one after the last.
  int left = -1, columns = 0;
  int blend_first = 0, blend_strips = 0;  // the strips of the blend whose confidences are there
};

// height × width: of the planes, half of the network's; cache: the L2, in bytes.
inline std::vector<Band> bands_of(int height, int width, int sms, std::int64_t cache) {
  constexpr double kWritten = .42;    // of the L2: what the results of a band may take
  constexpr int kLeastRows = 8 * 16;  // of strips, for each multiprocessor
  const int strips = (width + kHeadStrip - 1) / kHeadStrip;
  const std::int64_t rows = std::int64_t{kernels::kTfixSupports} * height;
  const double columns = kWritten * static_cast<double>(cache) / static_cast<double>(rows * kPlanes);
  auto at_once = static_cast<int>(std::min((columns - 2. * kHeadAround) / kHeadStrip, double{1 << 20}));
  if (at_once * rows < std::int64_t{kLeastRows} * sms) at_once = strips;
  const int count = (strips + at_once - 1) / at_once;
  std::vector<Band> bands;
  for (int b = 0, blended = 0; b < count; ++b) {
    const int first = strips * b / count, end = strips * (b + 1) / count;
    const int left = std::max(first * kHeadStrip - kHeadAround, -1),
              right = std::min(end * kHeadStrip + kHeadAround, width + 1);
    // A strip of the blend reads a column on each side of its own.
    const int done =
        end == strips ? (width + kBlendStrip - 1) / kBlendStrip : (end * kHeadStrip - 1) / kBlendStrip;
    bands.push_back({.first = first,
                     .strips = end - first,
                     .left = left,
                     .columns = right - left,
                     .blend_first = blended,
                     .blend_strips = done - blended});
    blended = done;
  }
  return bands;
}

}  // namespace kirari::gpu::cuda::tfix
