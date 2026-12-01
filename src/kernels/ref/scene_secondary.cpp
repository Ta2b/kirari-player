// Preuve CPU d'un transport rigide secondaire. L'appel en production reste réservé à un essai explicite.
#include "kernels/ref/scene_secondary.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/ref/scene_camera.h"
#include "kernels/ref/scene_fit.h"
namespace kirari::kernels::ref {
namespace {
bool grid_ok(const SceneFlowTiles& t) {
  return t.flow_width >= kSceneFlowMinSide && t.flow_height >= kSceneFlowMinSide && t.divisor > 0 &&
         t.cols == scene_flow_tiles(t.flow_width) && t.rows == scene_flow_tiles(t.flow_height) &&
         t.tiles.size() == static_cast<std::size_t>(t.cols) * static_cast<std::size_t>(t.rows);
}
int minimum(const SceneFlowTiles& t) {
  return std::max(scene::kFitMinTiles,
                  static_cast<int>(std::ceil(scene::kFitMinShare * static_cast<double>(t.tiles.size()))));
}
std::array<double, 2> centre(const SceneFlowTiles& t, std::size_t i) {
  const int col = static_cast<int>(i) % t.cols, row = static_cast<int>(i) / t.cols;
  return {.5 * (col * 16 + std::min(t.flow_width, (col + 1) * 16)),
          .5 * (row * 16 + std::min(t.flow_height, (row + 1) * 16))};
}
std::array<double, 2> shift(const std::array<double, 6>& model, const SceneFlowTiles& t, std::size_t i) {
  const auto p = centre(t, i);
  const double scale = .5 * std::max(t.flow_width, t.flow_height);
  const double x = (p[0] - .5 * t.flow_width) / scale, y = (p[1] - .5 * t.flow_height) / scale;
  return {model[0] + model[1] * x + model[2] * y, model[3] + model[4] * x + model[5] * y};
}
bool measured(const SceneTileCheck& c) {
  return c.pixels >= scene::kCheckCover * 256.F && c.l1 >= scene::kCheckFloor * c.pixels;
}
bool textured(const SceneTileSums& t) {
  return t.pixels > 0 && t.texture >= scene::kFitTexture * t.pixels;
}
bool still(const SceneTileCheck& c, double unit) {
  return measured(c) && c.moving < scene::kMovingShare && std::hypot(c.sx, c.sy) < scene::kShiftMoving * unit;
}
bool same_shape(const SceneFlowTiles& t, const SceneSecondaryHistory& h) {
  return t.flow_width == h.flow_width && t.flow_height == h.flow_height && t.divisor == h.divisor &&
         h.camera.decor.size() == t.tiles.size();
}
// L'ancien masque est en a de la paire précédente ; la nouvelle tuile est dans b de celle-ci.
// Retour inverse au centre de la tuile. Les frontières sont ensuite protégées/érodées par les calques.
bool previously_seen(const SceneFlowTiles& t, std::size_t i, const SceneSecondaryHistory& h) {
  const auto p = centre(t, i);
  const auto& c = h.camera.model;
  const double scale = .5 * std::max(t.flow_width, t.flow_height);
  const double a = 1 + c[1] / scale, b = c[2] / scale, d = c[4] / scale, e = 1 + c[5] / scale;
  const double ox = c[0] - (c[1] * t.flow_width + c[2] * t.flow_height) * .5 / scale;
  const double oy = c[3] - (c[4] * t.flow_width + c[5] * t.flow_height) * .5 / scale;
  const double det = a * e - b * d;
  if (!std::isfinite(det) || std::abs(det) < 1e-9) return false;
  const double x = (e * (p[0] - ox) - b * (p[1] - oy)) / det, y = (-d * (p[0] - ox) + a * (p[1] - oy)) / det;
  if (x < 0 || y < 0 || x >= t.flow_width || y >= t.flow_height) return false;
  const auto index = static_cast<std::size_t>(static_cast<int>(y) / 16 * t.cols + static_cast<int>(x) / 16);
  return index < h.camera.decor.size() && h.camera.decor[index] != 0;
}
}  // namespace
std::optional<SceneSecondaryCandidate> scene_secondary_request(const SceneFlowTiles& tiles,
                                                               const SceneCamera& primary,
                                                               const SceneMotion& global,
                                                               SceneSecondaryHistory& history) {
  if (!grid_ok(tiles) || global.cut_likely || global.fade || !primary.fit || !primary.refined ||
      global.cols != tiles.cols || global.rows != tiles.rows || primary.checks.size() != tiles.tiles.size()) {
    history.clear();
    return {};
  }
  if (!same_shape(tiles, history)) history.clear();
  const auto make = [&](const SceneCamera& camera, bool tracked) -> std::optional<SceneSecondaryCandidate> {
    const auto request = scene_camera_request(camera);
    if (!request) return {};
    return SceneSecondaryCandidate{.request = *request,
                                   .flow_width = tiles.flow_width,
                                   .flow_height = tiles.flow_height,
                                   .divisor = tiles.divisor,
                                   .tracked = tracked};
  };
  if (history.camera.refined) return make(history.camera, true);
  SceneFlowTiles observed = tiles;
  const double unit = tiles.flow_height / 720.;
  for (std::size_t i = 0; i < observed.tiles.size(); ++i) {
    auto& tile = observed.tiles[i];
    const auto& check = primary.checks[i];
    if (!textured(tile) || !measured(check) || check.settled >= scene::kLightKept * check.error ||
        std::hypot(check.sx, check.sy) <= scene::kShiftMoving * unit) {
      tile = {};
      continue;
    }
    const auto prediction = shift(primary.model, tiles, i);
    const float x = static_cast<float>(prediction[0]) + check.sx,
                y = static_cast<float>(prediction[1]) + check.sy;
    // Observations de l'image : ne pas réutiliser la dispersion/coût des alias NVOF comme preuve.
    tile.unmatched = 0;
    tile.cost = 0;
    tile.sum_x = tile.cells * x;
    tile.sum_y = tile.cells * y;
    tile.sum_xx = tile.cells * x * x;
    tile.sum_yy = tile.cells * y * y;
  }
  return make(scene_camera_of(observed), false);
}
std::optional<SceneDecorPlane> scene_secondary_verify(const SceneFlowTiles& tiles,
                                                      const SceneSecondaryCandidate& candidate,
                                                      const SceneCameraRefined& refined,
                                                      SceneSecondaryHistory& history) {
  if (!grid_ok(tiles) || candidate.flow_width != tiles.flow_width ||
      candidate.flow_height != tiles.flow_height || candidate.divisor != tiles.divisor ||
      candidate.request.decor.size() != tiles.tiles.size() || refined.tiles.size() != tiles.tiles.size() ||
      refined.steps <= 0 || !std::ranges::all_of(refined.model, [](double x) { return std::isfinite(x); })) {
    history.clear();
    return {};
  }
  SceneCamera camera;
  camera.fit = true;
  camera.model = candidate.request.model;
  camera.decor = candidate.request.decor;
  for (std::size_t i = 0; i < tiles.tiles.size(); ++i)
    if (camera.decor[i]) camera.decor_pixels += static_cast<int>(tiles.tiles[i].pixels);
  scene_camera_apply(camera, refined);
  const double unit = tiles.flow_height / 720.;
  const bool continuous = same_shape(tiles, history) && history.camera.refined &&
                          scene_camera_gap(history.camera.model, camera.model, tiles.flow_width,
                                           tiles.flow_height) <= scene::kFitBoundLow * unit;
  std::vector<std::uint8_t> visible(tiles.tiles.size(), 0), stable(tiles.tiles.size(), 0);
  std::vector<double> residuals;
  int count = 0, stable_count = 0;
  for (std::size_t i = 0; i < visible.size(); ++i) {
    if (!textured(tiles.tiles[i]) || !still(camera.checks[i], unit)) continue;
    visible[i] = 1;
    ++count;
    if (continuous && previously_seen(tiles, i, history)) {
      stable[i] = 1;
      ++stable_count;
      residuals.push_back(std::hypot(camera.checks[i].sx, camera.checks[i].sy));
    }
  }
  if (count < minimum(tiles)) {
    history.clear();
    return {};
  }
  camera.decor = std::move(visible);
  camera.decor_pixels = 0;
  for (std::size_t i = 0; i < camera.decor.size(); ++i)
    if (camera.decor[i]) camera.decor_pixels += static_cast<int>(tiles.tiles[i].pixels);
  const SceneCameraWork work = scene_camera_work(camera, tiles.flow_width, tiles.flow_height, tiles.divisor);
  camera.checks.clear();
  history = {.camera = std::move(camera),
             .flow_width = tiles.flow_width,
             .flow_height = tiles.flow_height,
             .divisor = tiles.divisor};
  if (stable_count < minimum(tiles)) return {};
  return SceneDecorPlane{
      .camera = work.camera,
      .residual = static_cast<float>(scene_fit::median_of(std::move(residuals)) * tiles.divisor),
      .decor = std::move(stable)};
}
}  // namespace kirari::kernels::ref
