// tiles_replay trial (--composed-anchor): SPAN tiles decided on the pixels, without NVOF.
//
// The player judged a tile unchanged on the scene map: NVOF vectors and their accumulated drift, within the
// kStillDrift budget (0.025 working pixel). It now follows the summed variant below
// (chain/run/upscale_tiles.h), with one difference: a block's sum only restarts from zero once every output
// that sees it has been recomputed, not only its own tiles. On the PC's excerpts (flux-carte run), the mean
// of the vectors of a map tile is 0.12 working pixel at the median on shots with a held camera (0.55 at the
// 90th percentile): NVOF's noise is five times the budget, and the drift exceeds it from the first pair on 90
// % of the tiles.
//
// The trial takes the whole-frame reuse rule (chain/run/upscale_reuse.h) tile by tile. The anchor is no
// longer a frame but the composed image R of what produced the output: each recomputed tile copies its pixels
// of the frame into it. On every frame, the difference of each block of 16 working pixels between the frame
// and R (the pair measurement, kernels/spec/detect.h):
// - no block beyond the threshold (0.70 level, kHeldThreshold): the whole output is reused, like the
//   whole-frame reuse (at most SpanReuse::kMaxInRow in a row);
// - otherwise, the tiles of a block beyond the threshold (or too old) are recomputed, dilated by the reach
//   like SpanTiles::plan, the whole frame if the region exceeds SpanTiles::kMaxShare;
// - a cut or a fade of the map, or kFullEvery frames: the whole frame.
// Lossless in the whole-frame reuse's sense: a tile's output is only reused if the input that produced it has
// not moved in any block beyond the threshold, sliding included (a slide of 0.025 pixel on the worst textured
// block already makes 0.85 level), and a flat area that slides costs nothing.
//
// Variant without a composed image (summed): the difference of each block to what produced the output is
// bounded by the sum of the differences of the neighbouring pairs since its tile was last computed (a block's
// mean difference is a norm: triangle inequality). More cautious (grain adds up instead of staying at its
// level), it only asks the player for the pair measurement (PairScores::blocks), without a buffer or masked
// copy.
//
// Bounded variant (anchored): the same bound D, tightened by the difference to the last computed frame A (the
// measurement against the whole-frame reuse's anchor, per block): D(frame) = min(D(previous) + pair, D(A) +
// difference to A), D(A) zero on the tiles computed in A. Right after a whole frame, this is the whole-frame
// reuse rule; grain no longer adds up. For the player: the pair measurement and the one against the anchor,
// per block, on every frame.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "kernels/image.h"
#include "kernels/spec/scene_flow.h"
#include "kernels/spec/span_tiles.h"

namespace kirari::bench {

// The difference of each block of side pixels between two lumas, in 1/256 of a level, and the worst one.
struct BlockGap {
  std::vector<std::uint32_t> deviation;
  int cols = 0;
  std::uint32_t worst = 0;
};
BlockGap block_gap(const kernels::Plane<std::uint8_t>& a, const kernels::Plane<std::uint8_t>& b, int side);

// What judges the difference of a block to the input that produced its output (at the top of the file).
enum class Bound : std::uint8_t { Composed, Summed, Anchored };

class AnchorTiles {
 public:
  // grid: the engine's grid; divisor: working pixels per luma pixel; side: side of a measurement block, luma
  // pixels; spread_px: the debanding radius; threshold: a block's threshold, hundredths of a level
  // (kernels::is_held).
  AnchorTiles(const kernels::SpanTileGrid& grid, int divisor, int side, int spread_px,
              std::uint32_t threshold, Bound bound, const kernels::Plane<std::uint8_t>& first);
  // The incoming frame, and the pair's map (previous, frame): 'R' whole reuse, 'T' by tiles, 'C' whole.
  char next(const kernels::Plane<std::uint8_t>& frame, const kernels::SceneMotion& scene);
  // The tiles the last frame computed (grid.count() bytes, non-zero: computed).
  const std::vector<std::uint8_t>& last_core() const { return core_; }
  // "Composed anchor (trial, …): …" for the end of the replay.
  std::string summary() const;

 private:
  char full(const kernels::Plane<std::uint8_t>& frame, std::uint64_t& reason);
  std::vector<std::uint8_t> raw_of(const BlockGap& gap) const;
  // The difference of each block to what produced the output: to R, or its bound by the pairs.
  BlockGap gap_of(const kernels::Plane<std::uint8_t>& frame);
  // Tile i has just been computed: R takes its pixels, its blocks restart from zero.
  void computed(std::size_t i, const kernels::Plane<std::uint8_t>& frame);

  kernels::SpanTileGrid grid_;
  int divisor_ = 1;
  int side_ = 16;
  int spread_px_ = 0;
  std::uint32_t threshold_ = 0;
  Bound bound_ = Bound::Composed;
  kernels::Plane<std::uint8_t> composed_;  // R
  kernels::Plane<std::uint8_t> previous_;  // the previous frame
  kernels::Plane<std::uint8_t> anchor_;    // A, the last computed frame
  std::vector<std::uint32_t> sums_;        // D, per block
  std::vector<std::uint32_t> frozen_;      // D(A)
  std::vector<int> age_;
  int since_full_ = 0;
  int in_row_ = 0;
  std::vector<std::uint8_t> core_;
  // Bilan.
  std::uint64_t seen_ = 0;
  std::uint64_t reused_ = 0;
  std::uint64_t tiled_ = 0;
  std::uint64_t tiles_core_ = 0;
  std::uint64_t tiles_wide_ = 0;
  std::uint64_t too_wide_ = 0;
  std::uint64_t cut_ = 0;
  std::uint64_t refresh_ = 0;
  std::uint64_t limit_ = 0;
};

}  // namespace kirari::bench
