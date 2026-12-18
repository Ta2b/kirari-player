// The moving tiles: the rule and its guards are in upscale_tiles.h; here, the state per tile and per block,
// the plan of each computed frame and the summary in the log.
#include "chain/run/upscale_tiles.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <utility>

namespace kirari::app::play {

// --- Helpers ---

namespace {

// The sum of a block and of a pair's gap, saturated. The measurement truncates the gap to 1/256 of a level
// (pair_diff): one more bounds it from above, even for a slow drift that each pair would read as zero.
std::uint32_t add_pair(std::uint32_t sum, std::uint32_t deviation) {
  const std::uint64_t total = std::uint64_t{sum} + std::uint64_t{deviation} + 1U;
  return static_cast<std::uint32_t>(
      std::min<std::uint64_t>(total, std::numeric_limits<std::uint32_t>::max()));
}

// The measurement has a geometry: blocks, a side, whole rows.
bool measured(const PairBlocks& blocks) {
  return blocks.cols > 0 && blocks.side_px > 0.0F && !blocks.deviation.empty() &&
         blocks.deviation.size() % blocks.cols == 0;
}

// The tiles whose whole neighborhood (cols, rows) is in mask: the erosion, complement of the dilation of the
// complement; outside the grid counts as inside.
std::vector<std::uint8_t> eroded(const std::vector<std::uint8_t>& mask, const kernels::SpanTileGrid& g,
                                 int cols, int rows) {
  std::vector<std::uint8_t> out(mask.size());
  for (std::size_t i = 0; i < mask.size(); ++i) out[i] = mask[i] != 0 ? 0 : 1;
  out = kernels::dilate_span_tiles(out, g.cols, g.rows, cols, rows);
  for (std::uint8_t& v : out) v = v != 0 ? 0 : 1;
  return out;
}

}  // namespace

// --- Grid and measurement geometry ---

void SpanTiles::set_grid(const kernels::SpanTileGrid& grid) {
  grid_ = grid;
  span_ = true;
  age_.assign(grid.usable() ? static_cast<std::size_t>(grid.count()) : 0U, 0);
  coverage_.clear();
  sums_.clear();
  base_.clear();
  block_cols_ = 0;
  block_px_ = 0.0F;
  since_full_ = 0;
  known_ = false;
  unmeasured_ = false;
}

void SpanTiles::set_geometry(const PairBlocks& blocks) {
  block_cols_ = blocks.cols;
  block_px_ = blocks.side_px;
  sums_.assign(blocks.deviation.size(), 0U);
  coverage_.resize(sums_.size());
  for (std::size_t block = 0; block < coverage_.size(); ++block) {
    const auto col = static_cast<float>(block % block_cols_);
    const std::size_t row_index = block / block_cols_;
    const auto row = static_cast<float>(row_index);
    // The rectangle is rounded outward, like the block covering the tiles.
    const int x0 = static_cast<int>(std::floor(col * block_px_));
    const int y0 = static_cast<int>(std::floor(row * block_px_));
    const int x1 = static_cast<int>(std::ceil((col + 1.F) * block_px_));
    const int y1 = static_cast<int>(std::ceil((row + 1.F) * block_px_));
    coverage_[block] =
        TileBounds{.first_col = std::max(0, x0 / grid_.tile_w),
                   .last_col = x1 > 0 ? std::min(grid_.cols - 1, (x1 - 1) / grid_.tile_w) : -1,
                   .first_row = std::max(0, y0 / grid_.tile_h),
                   .last_row = y1 > 0 ? std::min(grid_.rows - 1, (y1 - 1) / grid_.tile_h) : -1};
  }
}

template <class Visit>
void SpanTiles::tiles_under(std::size_t b, Visit&& visit) const {
  const TileBounds& bounds = coverage_[b];
  for (int r = bounds.first_row; r <= bounds.last_row; ++r)
    for (int c = bounds.first_col; c <= bounds.last_col; ++c)
      visit(static_cast<std::size_t>(r) * static_cast<std::size_t>(grid_.cols) + static_cast<std::size_t>(c));
}

// --- State of tiles and blocks ---

TilePlan SpanTiles::full(const PairBlocks& blocks) {
  std::ranges::fill(age_, 0);
  // After a whole frame, each sum is zero at any geometry: that of the measurement, or without a measurement
  // the previous one (a pair not read back only costs its frame).
  if (measured(blocks) && !fits(blocks))
    set_geometry(blocks);
  else
    std::ranges::fill(sums_, 0U);
  base_.assign(sums_.size(), 0U);
  since_full_ = 0;
  known_ = true;
  unmeasured_ = false;
  return TilePlan{};
}

bool SpanTiles::fits(const PairBlocks& blocks) const {
  return measured(blocks) && blocks.cols == block_cols_ && blocks.side_px == block_px_ &&
         blocks.deviation.size() == sums_.size();
}

bool SpanTiles::adopt(const PairBlocks& blocks) {
  if (!measured(blocks) || !std::ranges::all_of(sums_, [](std::uint32_t s) { return s == 0; })) return false;
  set_geometry(blocks);
  base_.assign(sums_.size(), 0U);
  return true;
}

std::uint32_t SpanTiles::bound(std::size_t b, const PairBlocks& blocks, const PairBlocks& gap) const {
  const std::uint32_t summed = add_pair(sums_[b], blocks.deviation[b]);
  if (!fits(gap) || base_.size() != sums_.size()) return summed;
  return std::min(summed, add_pair(base_[b], gap.deviation[b]));
}

std::uint64_t* SpanTiles::whole_reason(const TileFacts& facts, bool new_recipe) {
  if (facts.stale != TileStale::None) return &stale_[static_cast<std::size_t>(facts.stale)];
  if (!known_) return unmeasured_ ? &no_measure_ : &stale_[static_cast<std::size_t>(TileStale::Restart)];
  if (new_recipe) return &recipe_;
  if (!fits(facts.blocks) && !adopt(facts.blocks)) return &no_measure_;
  if (since_full_ >= kFullEvery) return &refresh_;
  return nullptr;
}

void SpanTiles::held(const PairBlocks& blocks, const PairBlocks& gap) {
  if (!active() || !known_) return;
  ++since_full_;
  for (int& age : age_) ++age;
  if (!fits(blocks) && !adopt(blocks)) {
    known_ = false;  // an unmeasured gap: the next computed frame is whole, "without measurement"
    unmeasured_ = true;
    return;
  }
  for (std::size_t b = 0; b < sums_.size(); ++b) sums_[b] = bound(b, blocks, gap);
}

std::pair<int, int> SpanTiles::reach(int spread_px) const {
  const auto along = [spread_px](int network, int tile) {
    return std::min(network, kernels::span_reach_tiles(kCoreReachPx, tile)) +
           kernels::span_reach_tiles(spread_px, tile);
  };
  return {along(grid_.reach_cols, grid_.tile_w), along(grid_.reach_rows, grid_.tile_h)};
}

// --- Plan of a frame ---

TilePlan SpanTiles::plan(const TileFacts& facts) {
  if (!active()) return TilePlan{};
  ++planned_;
  ++since_full_;
  const bool new_recipe = known_ && facts.input_key != input_key_;
  input_key_ = facts.input_key;
  if (std::uint64_t* reason = whole_reason(facts, new_recipe); reason != nullptr) {
    ++*reason;
    return full(facts.blocks);
  }
  // Each block receives the pair's gap; to recompute: the tiles under a block beyond the threshold, and those
  // that have aged too much.
  std::vector<Cause> why(age_.size(), Cause::None);
  for (std::size_t i = 0; i < age_.size(); ++i)
    if (age_[i] + 1 > kMaxAge) why[i] = Cause::Age;
  for (std::size_t b = 0; b < sums_.size(); ++b) {
    sums_[b] = bound(b, facts.blocks, facts.gap);
    if (kernels::is_held(sums_[b], kThreshold)) continue;
    tiles_under(b, [&why](std::size_t i) {
      if (why[i] == Cause::None) why[i] = Cause::Block;
    });
  }
  std::vector<std::uint8_t> raw(age_.size(), 0);
  std::array<std::uint64_t, kCauseCount> causes{};
  for (std::size_t i = 0; i < raw.size(); ++i) {
    raw[i] = why[i] != Cause::None ? 1 : 0;
    ++causes[static_cast<std::size_t>(why[i])];
  }
  // The region adds the network's halo to the halo of the changes. The two rectangular dilations compose by
  // adding their reaches on each axis.
  const auto [reach_cols, reach_rows] = reach(facts.spread_px);
  const std::vector<std::uint8_t> wide = kernels::dilate_span_tiles(
      raw, grid_.cols, grid_.rows, reach_cols + grid_.reach_cols, reach_rows + grid_.reach_rows);
  const int wide_count = kernels::count_span_tiles(wide);
  if (static_cast<double>(wide_count) > kMaxShare * static_cast<double>(age_.size())) {
    ++too_wide_;
    for (std::size_t k = 0; k < kCauseCount; ++k) wide_causes_[k] += causes[k];
    wide_region_ += static_cast<std::uint64_t>(wide_count);
    wide_seen_ += age_.size();
    return full(facts.blocks);
  }
  // Any output whose network field fits in the computed region is exact: it is written too, without computing
  // anything more (the engine does not dilate beyond wide), and restarts from this frame.
  auto core = eroded(wide, grid_, grid_.reach_cols, grid_.reach_rows);
  for (std::size_t i = 0; i < age_.size(); ++i) age_[i] = core[i] != 0 ? 0 : age_[i] + 1;
  // A block restarts from zero when every output that sees it is recomputed: its tiles and everything within
  // their reach. Recomputing only its tiles is not enough: a neighbor taken over saw its previous input.
  const std::vector<std::uint8_t> renewed = eroded(core, grid_, reach_cols, reach_rows);
  for (std::size_t b = 0; b < sums_.size(); ++b) {
    bool all = true;
    tiles_under(b, [&all, &renewed](std::size_t i) { all = all && renewed[i] != 0; });
    if (all) sums_[b] = 0;
  }
  base_ = sums_;
  // The widened core contains the initial core and its halo stays in wide. The halo therefore gives wide
  // back.
  last_ = Counted{.core = static_cast<std::uint64_t>(kernels::count_span_tiles(core)),
                  .wide = static_cast<std::uint64_t>(wide_count)};
  ++tiled_;
  tiles_done_ += last_.core;
  tiles_wide_ += last_.wide;
  tiles_seen_ += age_.size();
  return TilePlan{.tiled = true, .core = std::move(core)};
}

void SpanTiles::refused() {
  ++refused_;
  // The frame is computed whole: it no longer counts among those by tiles.
  if (tiled_ > 0) {
    --tiled_;
    tiles_done_ -= last_.core;
    tiles_wide_ -= last_.wide;
    tiles_seen_ -= age_.size();
  }
  last_ = Counted{};
  // The measurement geometry stays: the state restarts from this whole frame.
  std::ranges::fill(age_, 0);
  std::ranges::fill(sums_, 0U);
  base_.assign(sums_.size(), 0U);
  since_full_ = 0;
  known_ = true;
  unmeasured_ = false;
}

// --- Check and summary ---

void SpanTiles::checked(std::uint32_t worst_block, double mean_levels) {
  ++checks_;
  check_worst_ = std::max(check_worst_, worst_block);
  check_mean_ = std::max(check_mean_, mean_levels);
}

namespace {

double share(std::uint64_t part, std::uint64_t whole) {
  return whole > 0 ? 100.0 * static_cast<double>(part) / static_cast<double>(whole) : 0.0;
}

}  // namespace

std::string SpanTiles::summary() const {
  if (!span_ || !enabled) return {};
  if (!grid_.usable()) return "SPAN par tuiles : aucune, ce moteur ne calcule que l'image entière";
  std::string line = std::format("SPAN par tuiles : {} images sur {} calculées ({:.1f} %)", tiled_, planned_,
                                 share(tiled_, planned_));
  if (tiled_ > 0)
    line += std::format(", {:.1f} % des tuiles recalculées ({:.1f} % avec le halo)",
                        share(tiles_done_, tiles_seen_), share(tiles_wide_, tiles_seen_));
  std::string wide;
  if (too_wide_ > 0) {
    const std::uint64_t raw = wide_causes_[1] + wide_causes_[2];
    wide = std::format(
        "région trop large ({:.1f} % des tuiles en cause, {:.1f} % de région, blocs {:.0f} %, "
        "âge {:.0f} %)",
        share(raw, wide_seen_), share(wide_region_, wide_seen_), share(wide_causes_[1], raw),
        share(wide_causes_[2], raw));
  }
  const auto stale = [this](TileStale why) { return stale_[static_cast<std::size_t>(why)]; };
  const std::array<std::pair<std::uint64_t, const char*>, 9> reasons{{
      {no_measure_, "sans mesure des blocs"},
      {too_wide_, wide.c_str()},
      {refused_, "refus du moteur"},
      {stale(TileStale::Graded), "sortie d'avant gradée ou plaquée sur place"},
      {stale(TileStale::Overwritten), "sortie d'avant écrasée (image créée, source sautée)"},
      {stale(TileStale::Chain), "chaîne sans tuiles (export, YUV, TemporalFix, Smooth)"},
      {stale(TileStale::Restart), "début, saut ou image abîmée"},
      {recipe_, "entrée de SPAN changée"},
      {refresh_, "rafraîchissement"},
  }};
  std::string whole;
  for (const auto& [count, why] : reasons) {
    if (count == 0) continue;
    whole += std::format("{}{} {}", whole.empty() ? "" : ", ", count, why);
  }
  line += " ; images entières : " + (whole.empty() ? std::string("aucune") : whole);
  if (checks_ > 0)
    line += std::format(
        " ; contrôle sur {} images contre un calcul complet : pire bloc {:.2f} niveau, écart moyen {:.3f} "
        "niveau au plus",
        checks_, static_cast<double>(check_worst_) / 256.0, check_mean_);
  return line;
}

}  // namespace kirari::app::play
