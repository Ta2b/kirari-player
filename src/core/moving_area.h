// The area that moves between two frames: from the deviation of each 16 × 16 block that the held-drawing
// measurement already reads, the blocks that change and the box that holds them. The player uses it to
// measure what a pass of tiled SPAN or of RIFE on the box alone would save, before coding it in the engines
// (dynamic shapes, crop, paste back); nothing depends on it per frame yet.
#pragma once

#include <cstdint>
#include <span>

namespace kirari::core {

struct MovingArea {
  std::uint32_t blocks = 0;  // blocks whose deviation exceeds the threshold
  std::uint32_t total = 0;   // blocks of the image
  // The box of the changing blocks, in blocks, [x0, x1) × [y0, y1); empty if blocks is zero.
  std::uint32_t x0 = 0;
  std::uint32_t y0 = 0;
  std::uint32_t x1 = 0;
  std::uint32_t y1 = 0;

  // Share of the blocks that change: what a tiled SPAN would still compute, from 0 to 1.
  double block_share() const {
    return total == 0 ? 0.0 : static_cast<double>(blocks) / static_cast<double>(total);
  }
  // Share of the image in the box: what a RIFE on the box would still compute, from 0 to 1.
  double box_share() const {
    return total == 0
               ? 0.0
               : static_cast<double>(x1 - x0) * static_cast<double>(y1 - y0) / static_cast<double>(total);
  }
};

// deviation: the deviation of each block, row by row, blocks_x per row (in 1/256 of an 8-bit level, like
// PairScores::worst_block); a block changes if its deviation exceeds limit (same unit).
MovingArea moving_area(std::span<const std::uint32_t> deviation, std::uint32_t blocks_x, std::uint32_t limit);

// The total of a playback, for its log: the average share still computed by each track, and the pairs where
// the box holds less than half the image (where RIFE on the box would win).
struct MovingTally {
  std::uint64_t pairs = 0;
  std::uint64_t small_boxes = 0;
  double box_sum = 0.0;
  double block_sum = 0.0;
  void add(const MovingArea& m) {
    if (m.total == 0) return;
    ++pairs;
    box_sum += m.box_share();
    block_sum += m.block_share();
    if (m.box_share() < 0.5) ++small_boxes;
  }
};

// The held-drawing threshold (kernels::kHeldThreshold, in hundredths of a level) in deviation units: a held
// block does not move.
constexpr std::uint32_t moving_limit(std::uint32_t held_threshold) {
  return held_threshold * 256U / 100U;
}

}  // namespace kirari::core
