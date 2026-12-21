// Moving tiles: when the frame is not taken over whole (upscale_reuse.h), only the tiles that changed go
// through SPAN again; the rest takes over the previous frame's output.
//
// Off in playback: whole reuse only takes over an identical input (SpanReuse::kThreshold, zero), and the
// tiles' bound below cannot prove a tile identical (each pair adds 1/256 of a level for the measurement's
// truncation), so at that threshold no tile would ever be taken over. Their 0.70-level rule gave up a
// precision never measured; they run only under --span-tiles-check (SpanReuseSetup::check), which compares
// one tiled frame in 24 with a full computation, and in the replay bench, to measure that loss.
//
// The rule is that of batch A, tile by tile: a tile's output is taken over as long as no block of its input
// deviates by more than kernels::kHeldThreshold (0.70 level) from the input that produced it. The gap is read
// from the pair measurement (gpu::PairScores::blocks, the mean gap of each 16 × 16 block between the previous
// frame and the frame): per block, the sum of the pairs' gaps since every output that sees it was recomputed
// bounds from above its gap to the input that produced each of them (a block's mean gap is a norm: triangle
// inequality; each pair counts 1/256 of a level more, the measurement's truncation). A slide on a sharp edge
// shows (0.025 pixel already makes 0.85 level), a sliding flat area costs nothing; grain adds up (the bound
// is conservative). The sum is tightened by the gap to batch A's anchor (the last computed frame), block by
// block: gap to the anchor plus the block's bound at the anchor. Right after a whole frame, this is batch A's
// rule; in a series of reuses, the grain the anchor sees at the same level does not add up.
//
// Why not the scene map (NVOF): on the PC clips replayed on the CPU (tools/bench/quality/tiles_replay,
// docs/engines.md), the mean of a tile's vectors is 0.12 working pixel at the median on a held-camera shot,
// five times the slide a taken-over output tolerates (about 34 levels per pixel at the worst block,
// tools/bench/quality/tiles_pan.py): no frame went through tiles there. A sub-pixel pan is not taken
// over (the network does not commute with resampling), and a pan by a whole number of steps was seen on no
// clip: the previous output is not shifted (TilePlan::shift_x and shift_y stay zero).
//
// Exactness (kernels/spec/span_tiles.h): the engine computes all its layers on the core dilated by its
// receptive field; the core's output is that of a full computation, like any output whose field fits in the
// computed region (it is written too). The core is what changed dilated by kCoreReachPx (the measured reach
// of an input on the output, below the network's theoretical reach), plus the deband radius when the input is
// debanded. Guards:
// - per block, the sum of the pairs' gaps since the last computation of every output that sees it, at batch
//     A's threshold;
//   - per tile, at most kMaxAge frames taken over in a row (like batch A's limit);
// - the whole frame is recomputed at least every kFullEvery frames, when the region exceeds kMaxShare (a cut
//     or a fade goes there), at every damaged frame, jump or epoch change, without a block measurement or
//     when its geometry changes, and when SPAN's input changes recipe (deband, downscale filter);
// - after a frame by tiles, the output mixes tiles from different frames; batch A's whole reuse does not
//     depend on it (batch A loses no series): each tile ages there and each block receives its gap there, and
//     the next computed frame recomputes what passed the threshold or kMaxAge, or is computed whole if
//     kFullEvery is due. Check on the CPU with the real SPAN (docs/engines.md): these reuses stay at the
//     worst block of the frames by tiles.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "kernels/spec/detect.h"
#include "kernels/spec/span_tiles.h"

namespace kirari::app::play {

// --- Facts and plan of a frame ---

// Why the previous frame's output is not taken over by tiles; None: it is. Each whole frame counts under one
// reason in the summary (SpanTiles::summary).
enum class TileStale : std::uint8_t {
  None,
  Chain,        // the chain does not lend itself to it: export, YUV output, TemporalFix, Smooth
  Graded,       // the grade before the warp rewrote it in place, without a pre-grade copy
  Overwritten,  // it is no longer the previous source's output: a frame created over it, a skipped source
  Restart,      // start of playback, jump, damaged frame or anchor, no previous output
};
inline constexpr std::size_t kTileStaleCount = 5;

// The gap of each block of the pair measurement (previous, frame), gpu::PairScores::blocks.
struct PairBlocks {
  std::span<const std::uint32_t> deviation;  // 1/256 of a level, row by row; empty: not read back
  std::uint32_t cols = 0;
  float side_px = 0.0F;  // side of a block in working pixels (16 if the measurement is at the working size)
};

// What the stage knows about the frame when it is not taken over whole.
struct TileFacts {
  TileStale stale = TileStale::Restart;  // None: same epoch, healthy frame, previous output present and up to
                                         // date
  // What a source pixel touches in SPAN's input, beyond itself: the deband radius, working pixels; 0 without
  // deband.
  int spread_px = 0;
  // The recipe of SPAN's input (deband, downscale filter): another one than that of the last computed frame
  // changes all pixels a little, without the pair measurement saying so; the frame is whole.
  std::uint64_t input_key = 0;
  PairBlocks blocks;  // the pair measurement; empty: the whole frame
  PairBlocks gap;     // the gap from the anchor (the last computed frame) to the frame, per block; empty:
                      // unknown
};

// What the frame will do.
struct TilePlan {
  bool tiled = false;  // false: the whole frame
  int shift_x = 0;     // shift of the previous output (gpu::Engine::next_span_tiles): always zero here
  int shift_y = 0;
  std::vector<std::uint8_t> core;  // grid.count() bytes, nonzero: to recompute
};

// --- The state of the tiles ---

class SpanTiles {
 public:
  static constexpr int kMaxAge = 24;        // frames taken over in a row at most, per tile
  static constexpr int kFullEvery = 120;    // one whole frame at least every 120 (5 s at 24 fps)
  static constexpr double kMaxShare = 0.7;  // beyond that, the dilated region costs as much as the whole
                                            // frame
  // A block's gap to the input that produced its output, at most: the held-drawing threshold (batch A).
  static constexpr std::uint32_t kThreshold = kernels::kHeldThreshold;

  // The reach of a changed input on the output, in working pixels: beyond it, less than 0.003 level (SPAN
  // Balanced b8f64 on the CPU, 32-pixel square changed from 20 to 70 levels; nothing for b5f48). The
  // network's reach (26 half-resolution pixels, four rows of tiles) stays that of the computed region, which
  // the engine dilates itself.
  static constexpr int kCoreReachPx = 32;

  // False: never any tiles. The player leaves it true; the replay bench (tools/bench/quality/tiles_replay)
  // turns it off to measure whole reuse alone.
  bool enabled = true;

  // The engine's grid (gpu::Engine::span_tile_grid); unusable: never any tiles. Resets the state.
  void set_grid(const kernels::SpanTileGrid& grid);
  const kernels::SpanTileGrid& grid() const { return grid_; }
  bool active() const { return enabled && grid_.usable(); }
  // The frame is computed: whole or by tiles. Updates the tile state as if the plan were followed.
  TilePlan plan(const TileFacts& facts);
  // The frame takes over the previous output whole (batch A): each tile ages and each block receives the
  // pair's gap, tightened by the gap to the anchor (gap); without a measurement, the state no longer follows
  // (the next computed frame is whole).
  void held(const PairBlocks& blocks, const PairBlocks& gap);
  // The engine refused the tiles (next_span_tiles false): the frame is whole.
  void refused();
  // --span-tiles-check: true for one frame by tiles out of kCheckEvery (the last planned), then the gap
  // measured between its output and a full computation (worst 16 × 16 block in 1/256 of a level, mean gap in
  // levels).
  static constexpr std::uint64_t kCheckEvery = 24;
  bool check_due() const { return tiled_ > 0 && tiled_ % kCheckEvery == 1; }
  void checked(std::uint32_t worst_block, double mean_levels);
  // "tiled SPAN: …" for the final log, even without any frame by tiles: how many were, and each reason
  // for the whole frames (for a region too wide, what filled it); requested on an engine without a grid, why.
  // Empty without SPAN (set_grid never called) or when off (enabled).
  std::string summary() const;

 private:
  // Why a tile must be recomputed, the first reason in this order (summary of a region too wide).
  enum class Cause : std::uint8_t { None, Block, Age };
  static constexpr std::size_t kCauseCount = 3;
  // What a frame by tiles added to the summary, returned if the engine refuses it.
  struct Counted {
    std::uint64_t core = 0;
    std::uint64_t wide = 0;
  };
  // The whole frame: the state restarts from it, at the given measurement geometry.
  TilePlan full(const PairBlocks& blocks);
  // The frame is computed whole: the counter of its reason in the summary; null: by tiles if the region
  // allows it.
  std::uint64_t* whole_reason(const TileFacts& facts, bool new_recipe);
  // The measurement has the geometry of the sums (same number of blocks, same side).
  bool fits(const PairBlocks& blocks) const;
  // Block b's bound with the frame's pair, tightened by the gap to the anchor when it is measured.
  std::uint32_t bound(std::size_t b, const PairBlocks& blocks, const PairBlocks& gap) const;
  // All sums zero (the output is that of a full computation, first frame included): the measurement geometry
  // replaces them, exactly. False without a measurement or with a nonzero sum.
  bool adopt(const PairBlocks& blocks);

  struct TileBounds {
    int first_col, last_col, first_row, last_row;
  };
  void set_geometry(const PairBlocks& blocks);
  // The grid tiles under block b of the measurement, returned by calling visit.
  template <class Visit>
  void tiles_under(std::size_t b, Visit&& visit) const;
  // The output's reach, in tiles (columns, rows): kCoreReachPx (at most the network's), plus spread_px.
  std::pair<int, int> reach(int spread_px) const;

  kernels::SpanTileGrid grid_;
  bool span_ = false;                 // set_grid called: the stage has a SPAN
  std::vector<int> age_;              // per tile, frames taken over since its last computation
  std::vector<TileBounds> coverage_;  // tiles covered by each measurement block
  std::vector<std::uint32_t> sums_;   // per block, the sum of the pairs' gaps (at the top of the file)
  std::vector<std::uint32_t> base_;   // per block, its bound at the anchor (the last computed frame)
  std::uint32_t block_cols_ = 0;      // the measurement geometry of the sums
  float block_px_ = 0.0F;
  int since_full_ = 0;
  bool known_ = false;           // the tile state follows the previous output
  bool unmeasured_ = false;      // it no longer follows for lack of a measurement (held without blocks): in
                                 // the summary
  std::uint64_t input_key_ = 0;  // the input recipe of the last computed frame
  Counted last_;                 // the last frame by tiles, for refused()
  // Summary.
  std::uint64_t planned_ = 0;
  std::uint64_t tiled_ = 0;
  std::uint64_t tiles_done_ = 0;  // core tiles, summed over the frames by tiles
  std::uint64_t tiles_wide_ = 0;  // tiles of the dilated region
  std::uint64_t tiles_seen_ = 0;  // grid tiles, over the same frames
  // The whole frames, each under a single reason.
  std::array<std::uint64_t, kTileStaleCount> stale_{};    // by TileStale (None never), and the unknown state
  std::uint64_t recipe_ = 0;                              // SPAN's input changed recipe
  std::uint64_t no_measure_ = 0;                          // without a block measurement, or of another
                                                          // geometry
  std::uint64_t refresh_ = 0;                             // kFullEvery
  std::uint64_t too_wide_ = 0;                            // the region exceeded kMaxShare
  std::array<std::uint64_t, kCauseCount> wide_causes_{};  // its tiles at fault, by Cause
  std::uint64_t wide_region_ = 0;                         // its tiles of the dilated region
  std::uint64_t wide_seen_ = 0;                           // its grid tiles
  std::uint64_t refused_ = 0;                             // the engine refused the plan
  std::uint64_t checks_ = 0;
  std::uint32_t check_worst_ = 0;  // 1/256 of a level
  double check_mean_ = 0.0;        // levels, the largest
};

}  // namespace kirari::app::play
