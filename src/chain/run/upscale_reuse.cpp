// The SPAN reuse rule (upscale_reuse.h).
#include "chain/run/upscale_reuse.h"

#include <algorithm>
#include <format>
#include <utility>

#include "kernels/spec/detect.h"

namespace kirari::app::play {

ReuseKind SpanReuse::decide(const ReuseFacts& facts) {
  ++seen_;
  if (facts.corrupt) ++corrupt_;
  tile_plan = TilePlan{};
  // The gap from the anchor (the last computed frame) to the frame: its measurement, or the pair at the start
  // of a series (the previous one is the anchor).
  const PairBlocks gap = facts.anchor ? facts.anchor->view() : in_row_ == 0 ? facts.blocks : PairBlocks{};
  const auto compute = [&] {
    in_row_ = 0;
    anchor_ready_ = false;
    const bool behind_bad = std::exchange(anchor_bad_, facts.corrupt);  // the new anchor, damaged or not
    if (!tiles.active()) return ReuseKind::Compute;
    const bool restart = !facts.same_epoch || facts.corrupt || behind_bad || !facts.has_output;
    // The tiles follow each computed frame, even a whole one: their state starts over from there.
    tile_plan = tiles.plan(TileFacts{
        .stale = facts.tiles_stale != TileStale::Chain && restart ? TileStale::Restart : facts.tiles_stale,
        .spread_px = facts.spread_px,
        .input_key = facts.input_key,
        .blocks = facts.blocks,
        .gap = gap});
    return tile_plan.tiled ? ReuseKind::Tiles : ReuseKind::Compute;
  };
  if (!enabled || !facts.same_epoch || facts.corrupt || anchor_bad_ || !facts.has_output || !facts.pair_held)
    return compute();
  if (in_row_ >= kMaxInRow) {
    ++stopped_limit_;
    return compute();
  }
  if (facts.anchor) {
    if (!kernels::is_held(facts.anchor->worst_block, kThreshold)) {
      if (in_row_ > 0) ++stopped_anchor_;  // at 0, the measurement is the pair's
      return compute();
    }
  } else if (in_row_ >= kPairOnlyInRow) {  // the pair alone: two in a row at most
    ++stopped_limit_;
    return compute();
  }
  // After a tiled frame too, whole reuse follows the batch A rule alone: tiles add to its series without
  // stopping any of them (SpanTiles::held).
  take();
  tiles.held(facts.blocks, gap);
  return ReuseKind::Whole;
}

void SpanReuse::force() {
  ++seen_;
  anchor_ready_ = false;  // the imposed series takes a over without copying its image
  tile_plan = TilePlan{};
  tiles.held(PairBlocks{}, PairBlocks{});
  take();
}

void SpanReuse::note_pair(std::uint32_t worst_block) {
  // The bounds in hundredths of a level, like kernels::kHeldThreshold.
  static constexpr std::array<std::uint32_t, 6> kBounds{70, 100, 150, 200, 300, 500};
  std::size_t bucket = 0;
  while (bucket < kBounds.size() && !kernels::is_held(worst_block, kBounds[bucket])) ++bucket;
  ++pairs_[bucket];
}

void SpanReuse::take() {
  ++in_row_;
  ++reused_;
  longest_ = std::max<std::uint64_t>(longest_, static_cast<std::uint64_t>(in_row_));
}

std::string SpanReuse::summary() const {
  if (seen_ == 0 && reused_ == 0) return {};
  const double share = seen_ > 0 ? 100.0 * static_cast<double>(reused_) / static_cast<double>(seen_) : 0.0;
  std::string line = std::format(
      "SPAN reused: {} of {} frames ({:.1f} %), longest run {}, stops at the limit {}, at the anchor "
      "{}, damaged frames {}{}",
      reused_, seen_, share, longest_, stopped_limit_, stopped_anchor_, corrupt_,
      anchor_measure ? "" : " (no measurement against the anchor: two in a row at most)");
  if (std::ranges::any_of(pairs_, [](std::uint64_t n) { return n > 0; }))
    line += std::format(
        "; pairs by worst block (levels): up to 0.7 {}, 1 {}, 1.5 {}, 2 {}, 3 {}, 5 {}, beyond {}", pairs_[0],
        pairs_[1], pairs_[2], pairs_[3], pairs_[4], pairs_[5], pairs_[6]);
  return line;
}

}  // namespace kirari::app::play
