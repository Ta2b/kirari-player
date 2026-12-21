// Frozen copy, kept only as tiles_replay's oracle: the scene map (NVOF) it describes is retired from the
// player. The files it cites (app/play/scene_map.cpp, gpu/nvidia/scene_*.cu, carte_lecteur.py,
// nvof_mesures.py, carte_rejeu) no longer exist outside git history; the product's code is not here.
//
// Contract of the scene map: NVIDIA's hardware optical flow (NVOF, TensorRT backend) between two working
// frames, reduced per tile on the GPU, then read on the host into a map of decisions (SceneMotion). NVOF's
// flow is imprecise on anime's fast motions (11 to 45 pixels of error beyond 45 pixels of motion): the map
// only says "it moves or not", "it matches or not" and the overall motion, never a per-pixel vector.
//
// Flow image. The working image (the chain's RGB, 1 × 3 × H × W) is reduced by an integer divisor d =
// scene_flow_divisor(H), so that the flow does not exceed kSceneFlowMaxHeight lines (at 1080p, NVOF does
// worse than at 720p: its search range is exceeded). Each flow pixel, (x, y), is the mean of the d × d
// working box [d x, d x + d) × [d y, d y + d) of the luma Y = kr R + (1 − kr − kb) G + kb B (BT.709), then
// code = round(255 × clamp(Y, 0, 1)). The RGB keeps the scale of the source's range: a limited source gives
// codes from 16 to 235, with no consequence for the flow. Flow width and height: W / d and H / d, truncated;
// the map refuses below kSceneFlowMinSide.
//
// Flow. NVOF, kSceneFlowGrid grid: one vector (S10.5, flow pixels) per 4 × 4 block, from a to b (a(p) ≈ b(p +
// v)), and an 8-bit cost per vector (higher, less safe; Ampere and later).
//
// Tiles. kSceneTileCells × kSceneTileCells vectors, i.e. 16 × 16 flow pixels and 16 d × 16 d working pixels
// (32 at 1080p). For each tile, over its vectors inside the image (cells, sum_x, sum_y, sum_xx, sum_yy, cost,
// unmatched: cost ≥ kSceneCostHigh) and over its flow pixels inside the image (pixels; texture: Σ |a(x+1, y)
// − a(x, y)| + |a(x, y+1) − a(x, y)|, each term counted only if the neighbour is inside the image; diff: Σ |b
// − a|; signed_diff: Σ (b − a)). Everything is summed as integers (vectors in S10.5, codes), then returned as
// float: sum_x and sum_y ÷ 32, sum_xx and sum_yy ÷ 1024; the result therefore does not depend on the
// reduction order. Reference: ref::scene_tile_sums; port: gpu/nvidia/scene_flow_kernels.cu.
//
// Map (ref::scene_motion_of, player code): see SceneMotion below and kernels/ref/scene_flow.cpp.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

inline constexpr int kSceneFlowMaxHeight = 720;
inline constexpr int kSceneFlowMinSide = 32;
inline constexpr int kSceneFlowGrid = 4;
inline constexpr int kSceneTileCells = 4;
inline constexpr int kSceneTileFlowPixels = kSceneFlowGrid * kSceneTileCells;
// A vector's cost from which it is "unmatched". Out of 255, but NVOF almost never gives more than 32 (scene
// map gate bench, 960 × 540 flow, medium preset: 99th percentile 20, 99.9th 30, 0.07 % above 32): at 160, no
// vector was, and neither effects nor cuts could be seen. In between.
inline constexpr std::uint8_t kSceneCostHigh = 24;

constexpr int scene_flow_divisor(int work_height) {
  return std::max(1, (work_height + kSceneFlowMaxHeight - 1) / kSceneFlowMaxHeight);
}
constexpr int scene_flow_cells(int flow_side) {
  return (flow_side + kSceneFlowGrid - 1) / kSceneFlowGrid;
}
constexpr int scene_flow_tiles(int flow_side) {
  return (scene_flow_cells(flow_side) + kSceneTileCells - 1) / kSceneTileCells;
}

// A tile's sums, written by the GPU in this order (11 floats, without padding).
struct SceneTileSums {
  float cells = 0.0F;
  float sum_x = 0.0F;  // flow pixels
  float sum_y = 0.0F;
  float sum_xx = 0.0F;
  float sum_yy = 0.0F;
  float cost = 0.0F;
  float unmatched = 0.0F;
  float pixels = 0.0F;
  float texture = 0.0F;  // codes
  float diff = 0.0F;
  float signed_diff = 0.0F;
};
static_assert(sizeof(SceneTileSums) == 11 * sizeof(float));

// What the backend reads back from a pair: the grid of tiles, row by row.
struct SceneFlowTiles {
  int divisor = 1;     // work → flow
  int flow_width = 0;  // flow image
  int flow_height = 0;
  int cols = 0;
  int rows = 0;
  std::vector<SceneTileSums> tiles;  // cols × rows
};

// A disagreement grid on the same tiles as the scene map. In each direction (anchored in a then in b), number
// of visible cells, unclosed ones and unclosed ones with a luma difference under the flow. Only a measurement
// of disagreement: an ambiguous texture can produce some too.
struct SceneRoundtripTile {
  std::uint8_t visible_a = 0;
  std::uint8_t open_a = 0;
  std::uint8_t photo_a = 0;
  std::uint8_t visible_b = 0;
  std::uint8_t open_b = 0;
  std::uint8_t photo_b = 0;
};
static_assert(sizeof(SceneRoundtripTile) == 6);

struct SceneRoundtripTiles {
  std::uint64_t ticket = 0;  // the forward flow's ticket, never the camera's
  int flow_width = 0;
  int flow_height = 0;
  int divisor = 1;
  std::vector<SceneRoundtripTile> tiles;

  bool matches(std::uint64_t pair, int width, int height, int factor) const {
    return ticket == pair && width >= kSceneFlowMinSide && height >= kSceneFlowMinSide && factor > 0 &&
           flow_width == width && flow_height == height && divisor == factor &&
           tiles.size() == static_cast<std::size_t>(scene_flow_tiles(width)) *
                               static_cast<std::size_t>(scene_flow_tiles(height));
  }
};

// A tile's class. Uncertain: the flow cannot decide (a flat area that changes or whose vector contradicts the
// camera, unmatched vectors without an effect, motion without a fitted camera). A flat area that follows the
// camera and barely changes is background: nothing visible moves in it. With a refined camera, the difference
// after the camera measured on the image separates the background from the drawing and the effect
// (kMovingShare). A light that changes in place is an effect (kLightAgree).
enum class SceneClass : std::uint8_t { Uncertain, Background, Drawing, Effect };

struct SceneTile {
  SceneClass kind = SceneClass::Uncertain;
  float confidence = 0.0F;  // [0, 1]
  float dx = 0.0F;          // mean displacement of the tile, from a to b, working pixels
  float dy = 0.0F;
  float change = 0.0F;  // mean difference |b − a| of the flow luma, 8-bit codes (grain included)
  // Mean slide (b − a) of the flow luma, 8-bit codes, raw: grain cancels out in it, a fade or a local glow
  // shows (the moving tiles add it up, chain/run/upscale_tiles.h).
  float shift = 0.0F;
  // The tile changed, grain aside: a mean vector of at least kStillMotion, scattered vectors, a quarter of
  // unmatched vectors, a mean difference of at least kChangeDiff, or (refined camera) pixels moving after the
  // camera (kMovingShare). Raw, not smoothed.
  bool changed = false;
};

// The map of a pair (a, b) of working frames.
struct SceneMotion {
  // Camera motion, affine, in working pixels: the point (x, y) of a is at (c0 + c1 x + c2 y, c3 + c4 x + c5
  // y) in b. Identity if camera_fit is false.
  std::array<double, 6> camera{0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  bool camera_fit = false;
  bool camera_refined = false;  // refined by Lucas-Kanade on the lumas (spec/scene_camera.h)
  // Difference of the background to the model, working pixels. Measured on the image (median of the offsets
  // remaining on residual_tiles background tiles, spec/scene_camera.h) when the camera is refined and the
  // image allows it; otherwise (residual_tiles 0), mean difference of the NVOF vectors of the tiles kept by
  // the fit.
  double residual = 0.0;
  int residual_tiles = 0;
  int tile_px = 0;  // side of a tile, working pixels
  int cols = 0;
  int rows = 0;
  std::vector<SceneTile> tiles;                  // cols × rows, smoothed over time (ref::SceneHistory)
  std::optional<SceneRoundtripTiles> roundtrip;  // read back in time for this pair only, outside cuts and
                                                 // fades
  // A measured tile where sharp edges remain after this pair's refined camera, in a's frame of reference.
  std::vector<std::uint8_t> roundtrip_photo_edge_a;
  double unmatched = 0.0;  // share of unmatched vectors
  // Nothing moves apart from the camera: at most kDrawingHeldShare of the tiles as drawing or effect (raw
  // classes); without a fitted camera, at most that share of changed tiles. False on a cut or a fade.
  bool drawing_held = false;
  bool background_held = false;  // the camera does not move
  // Likely cut: a jump in brightness on a single pair (kCutJump), or most vectors unmatched outside a fade;
  // or a cut reported by the player (SceneMap::cut). A pair that straddles a cut says nothing of either shot:
  // all its tiles are uncertain, without a camera.
  bool cut_likely = false;
  bool fade = false;  // brightness sliding everywhere in the same direction, by less than kCutJump (fade)

  const SceneTile& at(int col, int row) const {
    return tiles[static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                 static_cast<std::size_t>(col)];
  }
};

// The map's thresholds (ref::scene_motion_of), tuned by the scene map gate (right class on 95 % of the safe
// tiles of the flow bench's excerpts, tools/bench/quality/carte_lecteur.py). First pass: no camera on 4 pans
// out of 6, for lack of candidate tiles. It took 6 codes per pixel (roughly a whole sharp stroke per tile)
// over 15 % of the image (306 tiles at 960 × 540); those dark scenes of a bench episode only have 2 to 355
// above 3 codes, and 32 to 461 above 2 (mean luma 31 to 49). The flow bench still fits its camera there
// (residual 0.13 to 0.36 px) on any block where the luma varies by one code. Hence the fit from 1.5 codes
// over 3 % of the image (62 tiles), the flat area below 3.
namespace scene {
inline constexpr float kTextureFloor = 3.0F;  // mean texture per pixel, codes: below it, flat area
inline constexpr float kFitTexture = 1.5F;    // and texture of a tile that can fit the camera
inline constexpr float kMatchedFloor = 0.5F;  // share of safe vectors of a matching tile
inline constexpr float kFitMatched = 0.75F;   // and of a tile that fits the camera, of a background flat area
inline constexpr float kSpreadMax = 1.5F;     // standard deviation of the vectors of a consistent tile, flow
                                              // pixels
inline constexpr float kStillDiff = 3.0F;     // mean difference |b − a| of a tile that does not change, codes
inline constexpr float kChangeDiff = 6.0F;    // mean difference of a tile that changes without a clear flow
inline constexpr float kChangeUnmatched = 0.25F;  // unmatched share of a tile that changes
inline constexpr float kEffectDiff = 12.0F;       // and of an unmatched tile that changes (effect)
inline constexpr float kBackgroundFloor = 1.5F;   // difference to the model of a background tile, flow pixels
inline constexpr float kBackgroundShare = 0.1F;   // plus this share of the camera motion
inline constexpr float kStillMotion = 0.5F;       // zero motion, flow pixels (without a fitted camera)
inline constexpr int kFitMinTiles = 16;           // tiles kept at least to fit the camera
inline constexpr float kFitMinShare = 0.03F;      // and this share of the image's tiles
// The flow bench's fit (camera() of tools/bench/quality/nvof_mesures.py), in pixels at 720p (× flow height /
// 720): start on the median translation, kFitRounds rounds, and in each round, rejection of the tiles beyond
// kFitMad times the median deviation of those within kFitNear, threshold bounded between kFitBoundLow and
// kFitBoundHigh. A tile's weight: 1 / (1 + mean cost / median mean cost), × its texture.
inline constexpr int kFitRounds = 8;
inline constexpr float kFitMad = 3.0F * 1.4826F;
inline constexpr float kFitNear = 2.0F;
inline constexpr float kFitBoundLow = 0.75F;
inline constexpr float kFitBoundHigh = 2.0F;
inline constexpr float kCutUnmatched = 0.6F;  // share of unmatched vectors of a cut
inline constexpr float kFadeShift = 4.0F;     // mean brightness slide of a fade, codes
// Beyond this mean slide on a single pair, it is no longer a fade but a cut (the three cuts of the ten
// excerpts of the scene map gate, towards a brighter or darker shot: 61 to 89 codes; taken for fades, they
// kept the previous shot). A white flash also passes for a cut: the map starts over.
inline constexpr float kCutJump = 32.0F;
inline constexpr float kFadeAgree = 0.8F;          // share of the tiles sliding in the same direction
inline constexpr float kDrawingHeldShare = 0.01F;  // share of moving tiles at most for a held drawing
inline constexpr double kHeldCamera = 0.25;        // zero translation, working pixels
inline constexpr double kHeldLinear = 0.002;       // linear part equal to identity
inline constexpr float kContradicted = 0.4F;       // confidence factor of a contradicted class (never safe)
// An effect is only seen by changing: on a tile that does not change (ref::SceneHistory), it holds at most
// kEffectIdlePairs pairs, the doubled frames of an animation on threes, then the tile goes back to its raw
// class. Held without limit, the close-up at 2:28 kept its false effects 70 pairs on a still image.
inline constexpr int kEffectIdlePairs = 2;
// The separation by the image. Second pass of the scene map gate: camera fitted on 95 to 100 % of the pairs,
// but drawing rare (0 to 2 % of the tiles on 5 excerpts out of 8) and effect almost absent; on dialogue,
// characters ended up as background. A mouth or eyes that change do not move NVOF's mean vector, which stays
// the camera's, and an unmatched share hardly exists (cost above kSceneCostHigh on 0.5 % of the vectors).
// Hence the image: when the camera is refined, each tile has its difference after the camera
// (spec/scene_camera.h). It moves apart from the camera if at least kMovingShare of its pixels move, or if
// Lucas-Kanade realigns it by at least kShiftMoving pixels at 720p in a resolved direction: an effect if its
// vectors are costly (mean cost of at least kEffectCost), at least kEffectShare of its pixels move and no
// sharp edge moves in it (neither in it nor in its neighbours, kLightSharp), a drawing otherwise. It does not
// move: background, flat areas included (nothing visible moves in them), whatever its vectors say. Without
// the sharp edge, a close-up animated on threes (a bench episode at 2:28, a character's hair and face) turned
// into an effect on 230 to 430 tiles per drawing: a moving stroke costs NVOF as much as a glow. An unmatched
// tile that changes (kEffectDiff) is an effect likewise, a drawing if a sharp edge moves in it (it uncovers
// or covers the background).
inline constexpr float kMovingShare = 0.1F;
inline constexpr float kShiftMoving = 1.0F;  // pixels at 720p
inline constexpr float kEffectShare = 0.3F;
inline constexpr float kEffectCost =
    12.0F;  // out of 255; 27 % of the vectors cost more than 8, 2.2 % more than 16
// Light effects. Stills of a bench episode (16:20 and 16:43, a glow and an aura): no tile as an effect, and
// the HDR highlights depend on it (app/play/effect_book.cpp). A glow costs NVOF little (nothing sharp to
// match) and, in place, does not move its vector. What sets it apart:
// - from a moving drawing: its changing pixels almost all go the same way in brightness (the agreement
//   |brightened − darkened| / moving reaches kLightAgree), whereas a drawing darkens on one side what it
//   brightens on the other;
// - from a sliding gradient (also one-way on a tile): no realignment explains it, at least kLightKept of the
//   difference remains after Lucas-Kanade's (SceneTileCheck::settled);
// - from a mouth that opens, an eye that blinks, an object that appears (in place and one-way): it changes
//   smoothly; neither its tile nor its eight neighbours have more than kLightSharp of their moving pixels on
//   a sharp edge (scene::kSharpEdge, spec/scene_camera.h; the core of a big mouth changes without an edge,
//   the tiles of its edge give it away);
// - from a bright object entering a dark tile: it drags its vectors, a light's follow the camera.
// A tile is therefore a light (an effect, with the agreement as confidence) if at least kMovingShare of its
// pixels move after the camera and all of that holds. It needs the difference after the camera (a refinement
// request: almost every pair where the camera is fitted); without it, nothing separates a glow from a mouth.
// Never on a fade (the slide is everywhere). Set without measurement, to be revisited on excerpts with
// effects (carte_lecteur.py).
inline constexpr float kLightAgree = 0.6F;  // 80 % of the moving pixels in the same direction
// A gradient sliding by 4 flow pixels keeps half of its difference (the first realignment step goes to
// kCheckClip); a glow on a strong texture (the test's case), 57 to 83 %, on a dark background, almost all of
// it.
inline constexpr float kLightKept = 0.5F;
inline constexpr float kLightSharp = 0.25F;
}  // namespace scene

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
