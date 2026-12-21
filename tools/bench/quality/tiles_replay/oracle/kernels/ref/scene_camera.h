// Frozen copy, kept only as tiles_replay's oracle: the scene map (NVOF) it describes is retired from the
// player. The files it cites (app/play/scene_map.cpp, gpu/nvidia/scene_*.cu, carte_lecteur.py,
// nvof_mesures.py, carte_rejeu) no longer exist outside git history; the product's code is not here.
//
// Reference of the scene map's camera refinement (kernels/spec/scene_camera.h), and what the player draws
// from it. scene_camera_refine sets the contract of the CUDA port (gpu/nvidia/scene_camera_kernels.cu) and
// serves the tests and the bench (carte_rejeu); scene_camera_request and scene_camera_apply are player code
// (app/play/scene_map.cpp), like scene_motion_of.
#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "kernels/image.h"
#include "kernels/ref/scene_flow.h"
#include "kernels/spec/scene_camera.h"

namespace kirari::kernels::ref {

// The refinement of a pair, on its flow lumas (W × H, of the same size): SizeMismatch if the background tiles
// are not scene_flow_tiles(W) × scene_flow_tiles(H).
Result<SceneCameraRefined> scene_camera_refine(const Plane<std::uint8_t>& a, const Plane<std::uint8_t>& b,
                                               const SceneCameraRequest& request);

// The refinement request of a camera: nothing if it is not fitted, or if its background has fewer than
// scene::kRefineMinPixels pixels.
std::optional<SceneCameraRequest> scene_camera_request(const SceneCamera& camera);

// The refined camera: its model (if at least one step was made), the check of each tile (checks), and the
// difference measured on the image, the median of the offsets that remain on the background tiles resolved in
// both directions (scene::kCheckMinTiles at least), otherwise on those resolved in one direction (an edge:
// only the cross difference can be measured, and it is the only visible one). A tile counts if at least
// scene::kCheckCover of its pixels were counted.
void scene_camera_apply(SceneCamera& camera, const SceneCameraRefined& refined);

// A pair's camera in working pixels, as scene_motion_of sets it (SceneMotion::camera, camera_refined,
// residual, residual_tiles): identity if it is not fitted. The flow image is flow_width × flow_height;
// divisor goes from working to flow units (SceneFlowTiles).
struct SceneCameraWork {
  std::array<double, 6> camera{0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  bool fit = false;
  bool refined = false;
  double residual = 0.0;
  int residual_tiles = 0;
};
SceneCameraWork scene_camera_work(const SceneCamera& camera, int flow_width, int flow_height, int divisor);

// The largest difference between two models (reduced coordinates, flow pixels) at the four corners of the
// flow image, in flow pixels.
double scene_camera_gap(const std::array<double, 6>& a, const std::array<double, 6>& b, int flow_width,
                        int flow_height);

}  // namespace kirari::kernels::ref
