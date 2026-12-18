// Moving tiles (upscale_tiles.h, kernels/spec/span_tiles.h): the engine's dilation and masks, then the
// decision on the pair's block differences (a changing block and what sees it, debanding, slow drift
// everywhere, a local glow that adds up, a recompute's neighbour that keeps its sum, exact outputs of the
// region written too, input recipe, without a measurement, measurement on the reduced copy, first frame, age
// limit, refusal, summary), then within reuse (Tiles kind, whole reuse following the single reuse rule,
// difference to the anchor that does not add up grain, imposed reuse, tiles cut).
#include "chain/run/upscale_tiles.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "chain/run/upscale_reuse.h"
#include "kernels/spec/span_tiles.h"

namespace kirari::app::play {
namespace {

// A 1024 × 512 working image: engine tiles of 64 × 16 (16 × 32), a halo of one column and four lines
// (eight-block SPAN: a reach of 26 half-resolution pixels); measurement in blocks of 16 (64 × 32).
constexpr kernels::SpanTileGrid kGrid{.tile_w = 64,
                                      .tile_h = 16,
                                      .cols = 16,
                                      .rows = 32,
                                      .reach_cols = kernels::span_reach_tiles(26, 32),
                                      .reach_rows = kernels::span_reach_tiles(26, 8),
                                      .shift_step = 2,
                                      .scale = 2};

// The difference of each block of a pair, in 1/256 of a level; nothing moves at first.
struct Blocks {
  std::vector<std::uint32_t> deviation = std::vector<std::uint32_t>(64 * 32, 0);
  float side_px = 16.0F;

  std::uint32_t& at(int c, int r) { return deviation[static_cast<std::size_t>(r * 64 + c)]; }
  PairBlocks pair() const { return PairBlocks{.deviation = deviation, .cols = 64, .side_px = side_px}; }
  TileFacts facts() const { return TileFacts{.stale = TileStale::None, .blocks = pair()}; }
};

std::uint8_t core_at(const TilePlan& p, int c, int r) {
  return p.core[static_cast<std::size_t>(r * kGrid.cols + c)];
}

// The plan of a frame that must go through tiles, and its number of recomputed tiles.
int tiled_core(SpanTiles& t, const TileFacts& facts, TilePlan* out = nullptr) {
  TilePlan p = t.plan(facts);
  REQUIRE(p.tiled);
  CHECK(p.shift_x == 0);
  CHECK(p.shift_y == 0);
  const int count = kernels::count_span_tiles(p.core);
  if (out != nullptr) *out = std::move(p);
  return count;
}

}  // namespace

TEST_CASE("Tuiles qui bougent : masques du moteur", "[app][tiles]") {
  // The reach in tiles and the dilation: a tile in the middle gives 3 × 9 tiles, one in the corner 2 × 5.
  REQUIRE(kGrid.reach_cols == 1);
  REQUIRE(kGrid.reach_rows == 4);
  std::vector<std::uint8_t> one(8 * 16, 0);
  one[static_cast<std::size_t>(8 * 8 + 4)] = 1;
  CHECK(kernels::count_span_tiles(kernels::dilate_span_tiles(one, 8, 16, 1, 4)) == 27);
  std::vector<std::uint8_t> corner(8 * 16, 0);
  corner[0] = 1;
  CHECK(kernels::count_span_tiles(kernels::dilate_span_tiles(corner, 8, 16, 1, 4)) == 10);
  std::vector<std::uint32_t> words(kernels::kSpanTileMaskWords, 0xFFFFFFFFU);
  kernels::pack_span_tiles(one, words);
  CHECK(words[2] == (1U << 4U));  // tile 68: word 2, bit 4
  CHECK(words[0] == 0U);

  // The most significant bit stays in the same column on the next line.
  std::vector<std::uint8_t> edge(2 * 64, 0);
  edge[63] = 255;
  const auto near = kernels::dilate_span_tiles(edge, 64, 2, 1, 1);
  CHECK(kernels::count_span_tiles(near) == 4);
  CHECK(near[64] == 0);
  CHECK(near[126] == 1);
  CHECK(near[127] == 1);
  const auto full = kernels::dilate_span_tiles(edge, 64, 2, 64, 0);
  CHECK(kernels::count_span_tiles(full) == 64);
  CHECK(full[0] == 1);
  CHECK(full[64] == 0);
}

TEST_CASE("Tuiles qui bougent : décision sur l'écart des blocs", "[app][tiles]") {
  SpanTiles t;
  t.set_grid(kGrid);
  REQUIRE(t.active());
  Blocks blocks;

  // The first frame is computed whole (the state does not follow anything yet); nothing moves afterwards: by
  // tiles, none to recompute.
  CHECK_FALSE(t.plan(blocks.facts()).tiled);
  CHECK(tiled_core(t, blocks.facts()) == 0);

  // A moving mouth (15 levels) in block (10, 13), pixels 160 to 176 and 208 to 224: the engine's tile (2,
  // 13), and every output that sees it, one column and two lines away (kCoreReachPx, 32 pixels): 3 × 5 tiles.
  // The computed region keeps the network's reach (one more column and four more lines): the edge column,
  // whose whole field fits in it, is written too. 4 × 5 tiles.
  blocks.at(10, 13) = 15 * 256;
  TilePlan p;
  CHECK(tiled_core(t, blocks.facts(), &p) == 20);
  CHECK(core_at(p, 2, 13) == 1);
  CHECK(core_at(p, 1, 11) == 1);
  CHECK(core_at(p, 3, 15) == 1);
  CHECK(core_at(p, 0, 13) == 1);
  CHECK(core_at(p, 4, 13) == 0);
  CHECK(core_at(p, 2, 16) == 0);
  // Debanded, the input sees the source up to 16 more pixels: one more column and one more line.
  TileFacts debanded = blocks.facts();
  debanded.spread_px = 16;
  CHECK(tiled_core(t, debanded) == 5 * 7);
  // The block stops: its tiles and everything that sees them have just been recomputed, it starts again from
  // zero.
  blocks.at(10, 13) = 0;
  CHECK(tiled_core(t, blocks.facts()) == 0);

  // A sound but not fresh frame (seek, damaged frame behind): whole.
  TileFacts restart = blocks.facts();
  restart.stale = TileStale::Restart;
  CHECK_FALSE(t.plan(restart).tiled);

  // Slow drift everywhere (clouds, very slow fade): 0.30 level per pair, below the threshold; at the third,
  // the sum passes 0.70 level everywhere: the region exceeds kMaxShare, the frame is whole.
  for (std::uint32_t& d : blocks.deviation) d = 77;
  CHECK(tiled_core(t, blocks.facts()) == 0);
  CHECK(tiled_core(t, blocks.facts()) == 0);
  CHECK_FALSE(t.plan(blocks.facts()).tiled);
  for (std::uint32_t& d : blocks.deviation) d = 0;

  // Local glow: 0.5 level per pair on one block, below the threshold; at the second, the sum passes it.
  blocks.at(10, 13) = 128;
  CHECK(tiled_core(t, blocks.facts()) == 0);
  CHECK(tiled_core(t, blocks.facts(), &p) == 20);
  CHECK(core_at(p, 2, 13) == 1);
  blocks.at(10, 13) = 0;

  // A neighbour in another's core keeps its sum: block (10, 15), on tile (2, 15), receives 0.4 level per
  // pair. The first time, the mouth of block (10, 13) recomputes its tile, but not tile (2, 17), which sees
  // it two lines away and keeps its output from its previous input. The second time, the sum passes the
  // threshold: everything that sees the block is recomputed, up to tile (2, 17).
  blocks.at(10, 13) = 15 * 256;
  blocks.at(10, 15) = 102;
  CHECK(tiled_core(t, blocks.facts(), &p) == 20);
  CHECK(core_at(p, 2, 15) == 1);
  CHECK(core_at(p, 2, 17) == 0);
  blocks.at(10, 13) = 0;
  CHECK(tiled_core(t, blocks.facts(), &p) == 20);
  CHECK(core_at(p, 2, 17) == 1);
  CHECK(core_at(p, 2, 12) == 0);
  blocks.at(10, 15) = 0;

  // Two mouths six lines apart: their cores leave one line between them, which the computed region already
  // covers with its whole field: it is written too. 4 × 11 tiles instead of 2 × 4 × 5.
  blocks.at(10, 10) = 15 * 256;
  blocks.at(10, 16) = 15 * 256;
  CHECK(tiled_core(t, blocks.facts(), &p) == 44);
  CHECK(core_at(p, 2, 13) == 1);
  CHECK(core_at(p, 0, 13) == 1);
  CHECK(core_at(p, 4, 13) == 0);
  CHECK(core_at(p, 2, 7) == 0);
  blocks.at(10, 10) = 0;
  blocks.at(10, 16) = 0;
  CHECK(tiled_core(t, blocks.facts()) == 0);

  // Another input recipe (debanding turned on during playback): whole, then by tiles; going back to the first
  // too.
  TileFacts other = blocks.facts();
  other.input_key = 7;
  CHECK_FALSE(t.plan(other).tiled);
  CHECK(t.plan(other).tiled);
  CHECK_FALSE(t.plan(blocks.facts()).tiled);

  // A pair without a measurement: whole; the next one, measured at the same geometry, by tiles, with a bit of
  // grain (a non-zero sum).
  CHECK_FALSE(t.plan(TileFacts{.stale = TileStale::None}).tiled);
  blocks.at(0, 0) = 50;
  CHECK(tiled_core(t, blocks.facts()) == 0);
  blocks.at(0, 0) = 0;

  // The measurement on RIFE's reduced copy (720p of a 1080p working size): a block covers 24 pixels. Another
  // geometry under a non-zero sum: whole, then the same block at 240 to 264 and 312 to 336, on tiles (3, 19)
  // to (4, 20).
  Blocks small;
  small.side_px = 24.0F;
  CHECK_FALSE(t.plan(small.facts()).tiled);
  small.at(10, 13) = 15 * 256;
  CHECK(tiled_core(t, small.facts(), &p) == 4 * 6);
  CHECK(core_at(p, 2, 13) == 0);
  CHECK(core_at(p, 4, 20) == 1);
  CHECK(core_at(p, 3, 19) == 1);
}

TEST_CASE("Tuiles qui bougent : limite d'âge, refus et bilan", "[app][tiles]") {
  Blocks blocks;
  // The first frame has no pair: without a measurement, whole; the next one takes the measurement's geometry
  // (all sums are zero) and goes through tiles.
  SpanTiles first;
  first.set_grid(kGrid);
  CHECK_FALSE(first.plan(TileFacts{.stale = TileStale::None}).tiled);
  CHECK(first.plan(blocks.facts()).tiled);

  // Age limit: a still frame is reused at most kMaxAge times per tile, then everything is recomputed.
  SpanTiles t;
  t.set_grid(kGrid);
  CHECK_FALSE(t.plan(blocks.facts()).tiled);
  int tiled = 0;
  for (int i = 0; i < SpanTiles::kMaxAge + 1; ++i) tiled += t.plan(blocks.facts()).tiled ? 1 : 0;
  CHECK(tiled == SpanTiles::kMaxAge);
  CHECK(
      t.summary().contains("1 région trop large (100.0 % des tuiles en cause, 100.0 % de région, blocs 0 %, "
                           "âge 100 %)"));
  // Whole reuse of an output made by tiles also ages each tile, without stopping for them (the reuse rule
  // alone): the next computed frame recomputes what has passed kMaxAge. After the frame by tiles, the tiles
  // outside the core have one frame of age: kMaxAge - 2 reuses leave them at the edge, the next one
  // (computed, nothing due) brings them there, and the one after owes them all.
  SpanTiles aged;
  aged.set_grid(kGrid);
  CHECK_FALSE(aged.plan(blocks.facts()).tiled);
  blocks.at(10, 13) = 15 * 256;
  CHECK(tiled_core(aged, blocks.facts()) == 20);
  blocks.at(10, 13) = 0;
  for (int i = 0; i < SpanTiles::kMaxAge - 2; ++i) aged.held(blocks.pair(), PairBlocks{});
  CHECK(tiled_core(aged, blocks.facts()) == 0);
  CHECK_FALSE(aged.plan(blocks.facts()).tiled);
  CHECK(aged.summary().contains("1 région trop large"));

  // An engine refusal: the frame becomes whole again, and no longer counts among those by tiles. The summary
  // line still comes out, with the reason for each whole frame.
  SpanTiles once;
  once.set_grid(kGrid);
  CHECK_FALSE(once.plan(blocks.facts()).tiled);
  CHECK(once.plan(blocks.facts()).tiled);
  once.refused();
  TileFacts graded = blocks.facts();
  graded.stale = TileStale::Graded;
  CHECK_FALSE(once.plan(graded).tiled);
  CHECK_FALSE(once.plan(TileFacts{.stale = TileStale::None}).tiled);
  CHECK(once.summary() ==
        "SPAN par tuiles : 0 images sur 4 calculées (0.0 %) ; images entières : 1 sans mesure des blocs, 1 "
        "refus du moteur, 1 sortie d'avant gradée ou plaquée sur place, 1 début, saut ou image abîmée");
  // Nothing computed: the line says so too.
  SpanTiles idle;
  idle.set_grid(kGrid);
  CHECK(idle.summary() == "SPAN par tuiles : 0 images sur 0 calculées (0.0 %) ; images entières : aucune");
  // An engine without tiles (TensorRT): never active, and the final line says so; without SPAN, no line.
  SpanTiles none;
  none.set_grid(kernels::SpanTileGrid{});
  CHECK_FALSE(none.active());
  CHECK(none.summary() == "SPAN par tuiles : aucune, ce moteur ne calcule que l'image entière");
  CHECK(SpanTiles{}.summary().empty());
}

// A changed band moving down the frame, each tile recomputed before kMaxAge, and the region never too wide:
// only the kFullEvery rule makes a frame whole. --span-tiles-check checks the first frame by tiles, then one
// in kCheckEvery.
TEST_CASE("Tuiles qui bougent : une image entière toutes les kFullEvery, le contrôle une sur kCheckEvery",
          "[app][tiles]") {
  Blocks blocks;
  SpanTiles t;
  t.set_grid(kGrid);
  const auto band = [&blocks](int i) {
    std::ranges::fill(blocks.deviation, 0U);
    for (int r = (i % 4) * 8; r < (i % 4 + 1) * 8; ++r)
      for (int c = 0; c < 64; ++c) blocks.at(c, r) = 15 * 256;
    return blocks.facts();
  };
  CHECK_FALSE(t.plan(band(0)).tiled);  // the first: whole, the state starts from it
  int tiled = 0;
  std::vector<int> checks;
  for (int i = 1; i < SpanTiles::kFullEvery; ++i) {
    tiled += t.plan(band(i)).tiled ? 1 : 0;
    if (t.check_due()) checks.push_back(i);
  }
  CHECK(tiled == SpanTiles::kFullEvery - 1);
  CHECK(checks == std::vector<int>{1, 25, 49, 73, 97});
  CHECK_FALSE(t.plan(band(SpanTiles::kFullEvery)).tiled);
  CHECK(t.plan(band(SpanTiles::kFullEvery + 1)).tiled);  // the count starts again from the whole frame
  t.checked(3 * 256, 0.004);
  t.checked(256, 0.002);
  const std::string summary = t.summary();
  CHECK(summary.contains("images entières : 1 début, saut ou image abîmée, 1 rafraîchissement ;"));
  CHECK(
      summary.contains("contrôle sur 2 images contre un calcul complet : pire bloc 3.00 niveau, écart moyen "
                       "0.004 niveau au plus"));
}

TEST_CASE("Tuiles qui bougent : dans la reprise du lot A", "[app][tiles]") {
  Blocks blocks;
  SpanReuse r;
  r.tiles.set_grid(kGrid);
  ReuseFacts facts{.same_epoch = true,
                   .has_output = true,
                   .pair_held = false,
                   .tiles_stale = TileStale::None,
                   .blocks = blocks.pair()};
  CHECK(r.decide(facts) == ReuseKind::Compute);  // the first follows the state
  // A frame that is not held but readable by tiles returns Tiles and the plan.
  blocks.at(10, 13) = 15 * 256;
  CHECK(r.decide(facts) == ReuseKind::Tiles);
  CHECK(r.tile_plan.tiled);
  CHECK(r.tile_plan.core[static_cast<std::size_t>(13 * kGrid.cols + 2)] == 1);
  blocks.at(10, 13) = 0;

  // The output now mixes tiles from different frames. Whole reuse follows the reuse rule alone: a held pair
  // (0.5 level on one block) is reused, then a held anchor (0.6 level) too, even if that block is at 1 level
  // since its tiles were computed. The computed frame that follows (the anchor no longer holds) recomputes
  // that block, by tiles.
  blocks.at(40, 20) = 128;
  facts.pair_held = true;
  CHECK(r.decide(facts) == ReuseKind::Whole);
  facts.anchor = AnchorGap{.worst_block = 150};
  CHECK(r.decide(facts) == ReuseKind::Whole);
  facts.anchor = AnchorGap{.worst_block = 300};
  CHECK(r.decide(facts) == ReuseKind::Tiles);
  CHECK(r.tile_plan.core[static_cast<std::size_t>(20 * kGrid.cols + 10)] == 1);
  CHECK(r.summary().contains(", à l'ancre 1,"));

  // The difference to the anchor, block by block, does not add up like pairs: grain (0.5 level per pair on
  // this block, which has just been recomputed) that the anchor sees at the same level does not make it
  // recompute.
  facts.anchor.reset();
  CHECK(r.decide(facts) == ReuseKind::Whole);
  AnchorGap grain{.worst_block = 128, .blocks = blocks.deviation, .blocks_x = 64, .side_px = 16.0F};
  facts.anchor = grain;
  CHECK(r.decide(facts) == ReuseKind::Whole);
  CHECK(r.decide(facts) == ReuseKind::Whole);
  facts.anchor = AnchorGap{.worst_block = 300, .blocks = blocks.deviation, .blocks_x = 64, .side_px = 16.0F};
  CHECK(r.decide(facts) == ReuseKind::Tiles);
  CHECK(r.tile_plan.core[static_cast<std::size_t>(20 * kGrid.cols + 10)] == 0);
  blocks.at(40, 20) = 0;
  facts.anchor.reset();

  // An imposed reuse (copy of a blended hold, Smooth) does not give the block differences: the state no
  // longer follows, the next computed frame is whole.
  r.force();
  facts.pair_held = false;
  blocks.at(10, 13) = 15 * 256;
  CHECK(r.decide(facts) == ReuseKind::Compute);
  CHECK(r.decide(facts) == ReuseKind::Tiles);

  // A previous output overwritten: whole. A seek wins over the previous output in the summary; a chain
  // without tiles, over the seek.
  facts.tiles_stale = TileStale::Overwritten;
  CHECK(r.decide(facts) == ReuseKind::Compute);
  CHECK_FALSE(r.tile_plan.tiled);
  facts.tiles_stale = TileStale::Graded;
  facts.same_epoch = false;
  CHECK(r.decide(facts) == ReuseKind::Compute);
  facts.tiles_stale = TileStale::Chain;
  CHECK(r.decide(facts) == ReuseKind::Compute);
  const std::string line = r.tiles.summary();
  CHECK(line.contains("images entières : 1 sans mesure des blocs, "));  // the imposed reuse
  CHECK(
      line.contains("1 sortie d'avant écrasée (image créée, source sautée), 1 chaîne sans tuiles (export, "
                    "YUV, TemporalFix, Smooth), 2 début, saut ou image abîmée"));

  // Tiles off (the replay rig): each frame is computed whole, and the final log says nothing about tiles.
  SpanReuse off;
  off.tiles.enabled = false;
  off.tiles.set_grid(kGrid);
  facts.same_epoch = true;
  facts.tiles_stale = TileStale::None;
  CHECK(off.decide(facts) == ReuseKind::Compute);
  CHECK(off.decide(facts) == ReuseKind::Compute);
  CHECK(off.tiles.summary().empty());
}

}  // namespace kirari::app::play
