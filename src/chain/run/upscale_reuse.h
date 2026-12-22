// SPAN reuse on held drawings (batch A, docs/engines.md): the arriving frame takes over SPAN's output of the
// anchor, the last source really upscaled, instead of a new pass.
//
// The idea comes from libaji (the-database/animejanai-inference, `src/core/held.{h,cpp}`, rule 2, and
// the-database/mpv@5b3f31d): an anchor, an anchor → frame measurement and a limit of consecutive reuses.
// Nothing is copied from it; the rule below is ours, on our measurements (kernels/spec/detect.h):
//
// - the first reuse of a series reads the pair (previous, frame): the previous one is the anchor. Without
//   interpolation too (alone): the pair is then measured ahead, as under RIFE (look_ahead), and not at the
//   arrival of the frame, where the readback would wait for the previous SPAN;
// - the following ones read the gap between the anchor and the frame, on the frames of the pair measurement
//   (RIFE's downscaled copy when it exists; the working frame otherwise): a slow fade or a motion that starts
//   accumulates against the anchor and passes the threshold of each block, where neighboring pairs, each
//   under the threshold, would let the image freeze. That is what allows going from 2 to kMaxInRow
//   consecutive reuses. No criterion on the mean gap: a fade changes all blocks equally, so the worst block
//   stops it just as early; the mean gap mostly measures the grain of a BD (Spy×Family 13: two in a row at
//   most);
// - without a measurement against the anchor (backend without scores_now, refused allocation), the pair
//   alone: two in a row (kPairOnlyInRow);
// - a frame damaged at decoding (DecodedFrame::corrupt) is neither reused nor an anchor.
//
// The threshold is SpanReuse::kThreshold, zero: only an input identical to the anchor's (no 16 × 16 block
// off by 1/256 of a level, the measurement's step) takes over its output. The held-drawing threshold of
// interpolation (kernels::kHeldThreshold, 0.70 level) let a slide on a sharp edge through (0.025 pixel makes
// 0.85 level) for a loss never measured; the precise path stays until a measurement says otherwise
// (docs/engines.md, "SPAN reuse on held drawings").
//
// The decision returns a kind (ReuseKind) and not a boolean. When the frame is not reused whole, the moving
// tiles (upscale_tiles.h) can recompute only the changed tiles, read from the block gaps of the pair
// measurement: kind Tiles, and the plan in SpanReuse::tile_plan. After a tiled frame, whole reuse follows the
// same rule, against the anchor (the tiled frame): the output mixes tiles from different frames there, which
// the next computed frame catches up (SpanTiles::held).
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "chain/run/upscale_tiles.h"
#include "gpu/backend.h"
#include "kernels/spec/detect.h"

namespace kirari::app::play {

// The gap between the anchor and the arriving frame (gpu::PairScores on the frames of the pair measurement).
struct AnchorGap {
  std::uint32_t worst_block = 0;  // worst 16 × 16 block, in 1/256 of an 8-bit level (kernels::is_held)
  // The gap of each block (gpu::PairScores::blocks), in the geometry of the pair measurement; empty if the
  // backend does not read it back.
  std::vector<std::uint32_t> blocks;
  std::uint32_t blocks_x = 0;
  float side_px = 0.0F;
  PairBlocks view() const { return PairBlocks{.deviation = blocks, .cols = blocks_x, .side_px = side_px}; }
};

// What the stage knows about the arriving frame.
struct ReuseFacts {
  bool same_epoch = false;          // neither start nor jump
  bool corrupt = false;             // damaged at decoding
  bool has_output = false;          // SPAN's output of the anchor is still there
  bool pair_held = false;           // the pair (previous, frame) held; true if only the anchor is measured
  std::optional<AnchorGap> anchor;  // anchor → frame measurement; absent at the start of a series measured by
                                    // pair
  // Moving tiles (upscale_tiles.h). tiles_stale: what prevents the stage from following them for this frame
  // (None: previous output up to date, no TemporalFix, no in-place grade without a copy, no export, no
  // Smooth).
  TileStale tiles_stale = TileStale::Chain;
  int spread_px = 0;            // TileFacts::spread_px
  std::uint64_t input_key = 0;  // TileFacts::input_key
  PairBlocks blocks;            // TileFacts::blocks
};

// What the stage sets at startup (UpscaleSetup::span_reuse).
struct SpanReuseSetup {
  bool tiles = false;  // the moving tiles: off in playback (upscale_tiles.h), on under --span-tiles-check
  bool check = false;  // --span-tiles-check: one tiled frame in 24 compared with a full computation
};

enum class ReuseKind : std::uint8_t {
  Compute,  // SPAN runs, the image becomes the anchor
  Whole,    // the whole frame takes over the anchor's output
  Tiles,    // SPAN only recomputes the tiles of tile_plan; the frame becomes the anchor, like Compute
};

class SpanReuse {
 public:
  static constexpr int kMaxInRow = 24;      // like libaji: at least one refresh per second
  static constexpr int kPairOnlyInRow = 2;  // without a measurement against the anchor
  // The worst block allowed against the anchor, in hundredths of a level (kernels::is_held): an identical
  // input only.
  static constexpr std::uint32_t kThreshold = 0;
  // Does a measured pair (previous, frame) let the frame take over the previous output? The same threshold.
  static bool pair_identical(std::uint32_t worst_block) { return kernels::is_held(worst_block, kThreshold); }

  // False: SPAN on every frame. The player leaves it true; the replay bench
  // (tools/bench/quality/tiles_replay) turns it off to compare.
  bool enabled = true;
  bool alone = false;  // SPAN without interpolation: the stage measures the pair for reuse, ahead
  // Does the stage measure each pair, at ×1 included? With SPAN alone, and for the tiles (the block gaps).
  bool measures_pairs() const { return alone || tiles.active(); }
  // Is the measurement against the anchor used? Not at the start of a series whose pair is measured (the
  // anchor is the previous one).
  bool wants_anchor(bool pair_measured) const { return enabled && (in_row_ > 0 || !pair_measured); }
  int in_row() const { return in_row_; }
  ReuseKind decide(const ReuseFacts& facts);
  // A reuse imposed by the stage (copy of a blended hold, Smooth): counted as a reuse.
  void force();
  // The worst block of a measured pair of the same epoch, for the summary: under the threshold, just above
  // (grain), or far (a drawing that changes).
  void note_pair(std::uint32_t worst_block);
  // The final log: "SPAN reused: r of n frames (p %) …"; empty if nothing was decided.
  std::string summary() const;

  // The anchor's frame as the pair measures it, copied at the start of a series; null as long as none has
  // been used. It is only valid for the series where it was copied (anchor_kept): an imposed series (force)
  // or a computed frame makes it stale.
  std::unique_ptr<gpu::TensorBuffer> anchor;
  bool anchor_measure = true;                   // false after a refusal (backend without scores_now,
                                                // allocation)
  void anchor_kept() { anchor_ready_ = true; }  // the stage just copied the series anchor
  bool anchor_ready() const { return anchor_ready_; }

  // The moving tiles, and the plan of the arriving frame (tiled false outside ReuseKind::Tiles): to give to
  // the engine (gpu::Engine::next_span_tiles) just before the SPAN of this frame, then to forget.
  SpanTiles tiles;
  TilePlan tile_plan;
  bool check = false;                               // --span-tiles-check
  std::unique_ptr<gpu::TensorBuffer> check_output;  // the check's full computation, at the output size
  // Before the warp, the grade rewrites SPAN's buffer in place: SPAN's output as is is copied just before
  // (upscale_span.cpp, keep_ungraded), from which the next one is computed by tiles. ungraded_of: the
  // spanned_ buffer it is a copy of; null if it was rewritten since, or if nothing was copied.
  std::unique_ptr<gpu::TensorBuffer> ungraded;
  std::optional<std::uint32_t> ungraded_of;
  bool ungraded_ok = true;  // false after a refusal of space or copy: no more tiles under the grade
  // The source whose SPAN buffer of the frame (before the warp) really holds the output: set by the stage at
  // each SPAN done or reused. A skipped source does not have it: its next one is not computed by tiles.
  std::optional<SourceId> spanned;
  // The previous source (the stage holds it with its identifier id) is that of spanned.
  template <class Previous>
  bool spanned_is(const std::optional<Previous>& previous) const {
    return previous.has_value() && spanned == previous->id;
  }

 private:
  void take();
  int in_row_ = 0;
  bool anchor_bad_ = false;    // the anchor is a damaged frame
  bool anchor_ready_ = false;  // anchor holds the anchor of the current series
  std::uint64_t seen_ = 0;
  std::uint64_t reused_ = 0;
  std::uint64_t longest_ = 0;
  std::uint64_t stopped_limit_ = 0;
  std::uint64_t stopped_anchor_ = 0;  // pair held, but the gap to the anchor passes the threshold
  std::uint64_t corrupt_ = 0;
  // The pairs measured by worst block: up to 0.7, 1, 1.5, 2, 3 and 5 levels, then beyond (note_pair).
  std::array<std::uint64_t, 7> pairs_{};
};

}  // namespace kirari::app::play
