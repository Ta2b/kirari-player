// Frozen copy, kept only as tiles_replay's oracle: the scene map (NVOF) it describes is retired from the
// player. The files it cites (app/play/scene_map.cpp, gpu/nvidia/scene_*.cu, carte_lecteur.py,
// nvof_mesures.py, carte_rejeu) no longer exist outside git history; the product's code is not here.
//
// Reference of the scene map (kernels/spec/scene_flow.h). scene_luma and scene_tile_sums set the contract of
// the CUDA port (gpu/nvidia/scene_flow_kernels.cu) and only serve the tests; scene_motion_of is player code,
// like frame_stats_of: it draws the map from the kernel's sums, with the class history the player keeps from
// one pair to the next.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "kernels/image.h"
#include "kernels/spec/scene_camera.h"
#include "kernels/spec/scene_flow.h"

namespace kirari::kernels::ref {

// The flow's 8-bit luma: W / d × H / d codes. DimensionOutOfRange if the flow image is below
// kSceneFlowMinSide.
Result<Plane<std::uint8_t>> scene_luma(const RgbImage& rgb, int divisor);

// An NVOF vector, in S10.5 (1/32 of a flow pixel), and its cost.
struct FlowVector {
  std::int16_t x = 0;
  std::int16_t y = 0;
};
// The per-tile sums. flow and cost: scene_flow_cells(width) × scene_flow_cells(height); a and b of the same
// size. DimensionOutOfRange otherwise.
Result<SceneFlowTiles> scene_tile_sums(const Plane<std::uint8_t>& a, const Plane<std::uint8_t>& b,
                                       const Plane<FlowVector>& flow, const Plane<std::uint8_t>& cost,
                                       int divisor);

// The classes of the previous pairs, per tile: the held class and the last one seen. A tile only changes
// class once seen two pairs in a row (otherwise every client flickers); in between, the held class stays,
// below the clients' safe confidence (scene::kContradicted). A pair where the tile does not change under a
// held camera does not count: a held drawing (a doubled frame of an animation on twos or threes) keeps its
// class, an effect at most scene::kEffectIdlePairs pairs (idle counts them). Empty, or from another grid: the
// pair starts from its own classes.
struct SceneHistory {
  int cols = 0;
  int rows = 0;
  std::vector<SceneClass> held;
  std::vector<SceneClass> seen;
  std::vector<std::uint8_t> idle;  // pairs in a row where the tile did not count
  void clear() {
    cols = 0;
    rows = 0;
    held.clear();
    seen.clear();
    idle.clear();
  }
};

// A pair's camera, fitted on the tiles' mean vectors (the flow bench's method: start on the median
// translation, kFitRounds rounds of least squares weighted by the cost, rejection beyond 3 median deviations
// bounded between kFitBoundLow and kFitBoundHigh pixels at 720p), then, if the backend can, refined by
// Lucas-Kanade on the lumas (spec/scene_camera.h, ref::scene_camera_apply).
struct SceneCamera {
  bool fit = false;
  std::array<double, 6> model{};  // displacement in reduced coordinates (spec/scene_camera.h), flow pixels
  double residual = 0.0;          // weighted mean difference of the vectors of the tiles kept to the model,
                                  // in flow units
  std::vector<std::uint8_t> background;  // cols × rows, 1: tile kept by the fit
  int background_pixels = 0;             // their flow pixels
  bool refined = false;                  // refined by Lucas-Kanade (at least one step)
  double check = -1.0;  // difference measured on the image, flow pixels; negative: not measured
  int check_tiles = 0;  // tiles of this measurement
  // Per tile, cols × rows: the difference after the camera measured on the image (spec/scene_camera.h), from
  // which scene_motion_of separates the drawing from the background. Empty without a refinement read back.
  std::vector<SceneTileCheck> checks;
};

// The camera of the NVOF vectors, before the refinement; not fitted on a likely cut.
SceneCamera scene_camera_of(const SceneFlowTiles& tiles);

// A pair's map, with its camera (scene_camera_of, refined or not). history is updated; it is cleared on a
// likely cut, whose tiles are all uncertain (spec/scene_flow.h, cut_likely).
SceneMotion scene_motion_of(const SceneFlowTiles& tiles, SceneHistory& history, const SceneCamera& camera);
// Without refinement: scene_motion_of(tiles, history, scene_camera_of(tiles)).
SceneMotion scene_motion_of(const SceneFlowTiles& tiles, SceneHistory& history);
// A pair that straddles a cut links nothing: its classes would say nothing of either shot (243 "effects" on
// the cut at 16:17 of a reference episode, which the flash mask put on the next shot). All its tiles become
// uncertain and changed, without a camera, cut_likely true. scene_motion_of does it on a likely cut; the
// player, on a cut it measured (SceneMap::cut).
void mark_cut(SceneMotion& motion);

}  // namespace kirari::kernels::ref
