// Reference of the scene map (kernels/ref/scene_flow.h).
#include "kernels/ref/scene_flow.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <utility>
#include <vector>

#include "kernels/ref/check.h"
#include "kernels/ref/scene_camera.h"
#include "kernels/ref/scene_fit.h"
#include "kernels/spec/color.h"

namespace kirari::kernels::ref {
namespace {

using scene_fit::Displacement;
using scene_fit::TileView;

constexpr float kVectorUnit = 32.0F;  // S10.5

std::size_t at(int x, int y, int width) {
  return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
}

TileView view_of(const SceneTileSums& t, int col, int row, int flow_width, int flow_height) {
  TileView v;
  if (t.cells <= 0.0F || t.pixels <= 0.0F) return v;
  const float x0 = static_cast<float>(col * kSceneTileFlowPixels);
  const float y0 = static_cast<float>(row * kSceneTileFlowPixels);
  const float x1 = std::min(x0 + static_cast<float>(kSceneTileFlowPixels), static_cast<float>(flow_width));
  const float y1 = std::min(y0 + static_cast<float>(kSceneTileFlowPixels), static_cast<float>(flow_height));
  v.cx = 0.5F * (x0 + x1);
  v.cy = 0.5F * (y0 + y1);
  v.mx = t.sum_x / t.cells;
  v.my = t.sum_y / t.cells;
  const float var =
      std::max(0.0F, t.sum_xx / t.cells - v.mx * v.mx) + std::max(0.0F, t.sum_yy / t.cells - v.my * v.my);
  v.spread = std::sqrt(var);
  v.matched = 1.0F - t.unmatched / t.cells;
  v.texture = t.texture / t.pixels;
  v.change = t.diff / t.pixels;
  v.shift = t.signed_diff / t.pixels;
  v.cost = t.cost / t.cells;
  v.valid = true;
  return v;
}

// The fit's frame of reference (spec/scene_camera.h, scene_camera_frame): centre and half side.
struct Frame {
  double cx = 0.0;
  double cy = 0.0;
  double scale = 1.0;
};
Frame frame_of(const SceneFlowTiles& tiles) {
  return {.cx = 0.5 * tiles.flow_width,
          .cy = 0.5 * tiles.flow_height,
          .scale = std::max(1.0, 0.5 * std::max(tiles.flow_width, tiles.flow_height))};
}

struct Classified {
  SceneClass kind = SceneClass::Uncertain;
  float confidence = 0.0F;
};

// What the image says of a tile after the camera (SceneCamera::checks, spec/scene_camera.h): nothing without
// a measurement (no refinement read back, tile too little covered).
struct Seen {
  bool measured = false;
  bool moving = false;  // at least kMovingShare of moving pixels, or a realignment of at least kShiftMoving
  float share = 0.0F;   // share of moving pixels
  // |brightened − darkened| / moving: 1 if all go the same way (a light).
  float agree = 0.0F;
  float sharp = 1.0F;  // share of the moving ones that change by a sharp edge
  float kept = 1.0F;   // share of the difference that remains after the tile's realignment
};

// unit: flow pixels per pixel at 720p.
Seen seen_of(const SceneCamera& camera, std::size_t i, double unit) {
  constexpr float kArea = static_cast<float>(kSceneTileFlowPixels * kSceneTileFlowPixels);
  if (i >= camera.checks.size()) return {};
  const SceneTileCheck& t = camera.checks[i];
  if (t.pixels < scene::kCheckCover * kArea) return {};
  const bool resolved = t.l1 >= scene::kCheckFloor * t.pixels;
  const bool shifted = resolved && std::hypot(t.sx, t.sy) >= scene::kShiftMoving * unit;
  const float darker = std::max(0.0F, t.moving - t.brighter);
  return {.measured = true,
          .moving = t.moving >= scene::kMovingShare || shifted,
          .share = t.moving,
          .agree = t.moving > 0.0F ? std::abs(t.brighter - darker) / t.moving : 0.0F,
          .sharp = t.moving > 0.0F ? t.sharp / t.moving : 1.0F,
          .kept = t.error > 0.0F ? t.settled / t.error : 1.0F};
}

// The tile's mean vector follows the camera: within kBackgroundFloor flow pixels, plus kBackgroundShare of
// the camera's motion; without a fitted camera, it is zero (kStillMotion).
bool follows_camera(const TileView& v, const SceneCamera& camera, const Frame& f) {
  if (!camera.fit) return std::hypot(v.mx, v.my) < scene::kStillMotion;
  const double x = (v.cx - f.cx) / f.scale;
  const double y = (v.cy - f.cy) / f.scale;
  const Displacement model{.c = camera.model};
  const double cam_x = model.dx(x, y);
  const double cam_y = model.dy(x, y);
  const double off = std::hypot(v.mx - cam_x, v.my - cam_y);
  return off < std::max(static_cast<double>(scene::kBackgroundFloor),
                        scene::kBackgroundShare * std::hypot(cam_x, cam_y));
}

// The tiles that change by a sharp edge (at least kMovingShare of moving pixels, more than kLightSharp of
// them on a sharp edge), and those touching one (neighbours included, diagonally too): the core of a big
// mouth or of an object that appears changes without an edge, its edge tiles give it away.
std::vector<std::uint8_t> near_sharp(const std::vector<Seen>& seen, int cols, int rows) {
  std::vector<std::uint8_t> sharp(seen.size(), 0U);
  for (std::size_t i = 0; i < seen.size(); ++i)
    sharp[i] = seen[i].share >= scene::kMovingShare && seen[i].sharp > scene::kLightSharp ? 1U : 0U;
  std::vector<std::uint8_t> near(seen.size(), 0U);
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      for (int j = std::max(0, row - 1); j <= std::min(rows - 1, row + 1); ++j) {
        for (int i = std::max(0, col - 1); i <= std::min(cols - 1, col + 1); ++i)
          if (sharp[at(i, j, cols)] != 0U) near[at(col, row, cols)] = 1U;
      }
    }
  }
  return near;
}

// A light that changes in place (spec/scene_flow.h, kLightAgree): returns the agreement of the changing
// pixels, 0 otherwise (or without a measurement after the camera); its neighbours are seen separately
// (near_sharp).
float light_of(const TileView& v, const SceneCamera& camera, const Seen& seen, const Frame& f) {
  if (!v.valid || !seen.measured || seen.share < scene::kMovingShare || seen.agree < scene::kLightAgree ||
      seen.kept < scene::kLightKept)
    return 0.0F;
  return follows_camera(v, camera, f) ? seen.agree : 0.0F;
}

// The class the image gives to a matching tile (the separation by the image, spec/scene_flow.h). Its
// confidence: its share of safe vectors, and for the background, the lower the more pixels move; for the
// drawing, the higher (half at the threshold, full at twice it). Near a sharp edge (edge): never an effect.
Classified by_image(const TileView& v, const Seen& seen, bool edge) {
  if (!seen.moving) {
    return {.kind = SceneClass::Background,
            .confidence = v.matched * (1.0F - 0.5F * std::min(1.0F, seen.share / scene::kMovingShare))};
  }
  if (!edge && seen.share >= scene::kEffectShare && v.cost >= scene::kEffectCost)
    return {.kind = SceneClass::Effect,
            .confidence = std::min(1.0F, seen.share / (2.0F * scene::kEffectShare))};
  return {.kind = SceneClass::Drawing,
          .confidence = v.matched * std::clamp(seen.share / (2.0F * scene::kMovingShare), 0.5F, 1.0F)};
}

// An unmatched tile that changes: an effect, a drawing if a sharp edge moves in it (edge).
Classified unmatched(const TileView& v, bool edge) {
  if (v.change < scene::kEffectDiff) return {};
  return {.kind = edge ? SceneClass::Drawing : SceneClass::Effect,
          .confidence = std::clamp(1.0F - v.matched, 0.0F, 1.0F)};
}

Classified classify(const TileView& v, const SceneCamera& camera, const Seen& seen, const Frame& f,
                    bool edge) {
  if (!v.valid) return {};
  if (v.matched < scene::kMatchedFloor) return unmatched(v, edge);
  if (seen.measured) return by_image(v, seen, edge);
  const float weight = v.matched * scene_fit::texture_weight(v);
  const Classified unsure{.kind = SceneClass::Uncertain, .confidence = weight};
  // A flat area: NVOF sees nothing in it (its vector comes from the neighbouring edges), but nothing visible
  // moves in it as long as it barely changes. It becomes background if it matches and does not contradict the
  // camera: fully safe below a kStillDiff difference |b − a|, not at all at kChangeDiff. A vector that
  // contradicts the camera does not prove a drawing there.
  const bool flat = v.texture < scene::kTextureFloor;
  if (flat &&
      (v.matched < scene::kFitMatched || v.change >= scene::kChangeDiff || v.spread > scene::kSpreadMax))
    return unsure;
  const float still =
      std::clamp((scene::kChangeDiff - v.change) / (scene::kChangeDiff - scene::kStillDiff), 0.0F, 1.0F);
  const Classified background{.kind = SceneClass::Background,
                              .confidence = flat ? v.matched * still : weight};
  if (v.spread > scene::kSpreadMax) return {.kind = SceneClass::Drawing, .confidence = 0.5F * weight};
  if (follows_camera(v, camera, f)) return background;
  return flat || !camera.fit ? unsure : Classified{.kind = SceneClass::Drawing, .confidence = weight};
}

// A tile's raw class: a light (light_of) is an effect, except on a fade (the slide is everywhere) or near a
// sharp edge (edge, near_sharp); otherwise classify.
Classified raw_class(const TileView& v, const SceneCamera& camera, const Seen& seen, const Frame& f,
                     bool fade, bool edge) {
  const float light = fade || edge ? 0.0F : light_of(v, camera, seen, f);
  if (light > 0.0F) return {.kind = SceneClass::Effect, .confidence = light};
  return classify(v, camera, seen, f, edge);
}

// A tile's smoothing (SceneHistory). The first pair starts from its raw class. A pair without evidence (idle:
// the tile does not change under a held camera, where a held drawing looks like the background, like the
// doubled frames of an animation on twos or threes) keeps the held class and does not count; an effect, at
// most scene::kEffectIdlePairs pairs. Otherwise, a new class only holds once seen two pairs in a row; until
// then, the held class is no longer safe.
Classified smoothed(SceneHistory& history, std::size_t i, const Classified& raw, bool fresh, bool idle) {
  if (!fresh && idle) {
    if (history.idle[i] < UINT8_MAX) ++history.idle[i];
    if (history.held[i] == SceneClass::Effect && history.idle[i] > scene::kEffectIdlePairs)
      history.held[i] = raw.kind;
    return {.kind = history.held[i], .confidence = raw.confidence};
  }
  history.idle[i] = 0;
  Classified kept = raw;
  if (!fresh && raw.kind != history.held[i] && raw.kind != history.seen[i])
    kept = {.kind = history.held[i], .confidence = scene::kContradicted * raw.confidence};
  history.held[i] = kept.kind;
  history.seen[i] = raw.kind;
  return kept;
}

// The tile moves apart from the camera: a drawing, an effect; without a fitted camera, any tile that changes
// (its motion cannot be attributed to the camera: it is no evidence of a held drawing).
bool moves_off_camera(SceneClass kind, bool changed, bool camera_fit) {
  return kind == SceneClass::Drawing || kind == SceneClass::Effect || (!camera_fit && changed);
}

bool tile_changed(const TileView& v) {
  if (!v.valid) return false;
  return std::hypot(v.mx, v.my) >= scene::kStillMotion || v.spread > scene::kSpreadMax ||
         1.0F - v.matched >= scene::kChangeUnmatched || v.change >= scene::kChangeDiff;
}

// The mean brightness slide (b − a) and the mean difference |b − a| of the tiles read, in codes.
struct Glide {
  double shift = 0.0;
  double change = 0.0;
  int count = 0;
};
Glide glide_of(const std::vector<TileView>& views) {
  Glide g;
  for (const TileView& v : views) {
    if (!v.valid) continue;
    g.shift += v.shift;
    g.change += v.change;
    ++g.count;
  }
  if (g.count > 0) {
    g.shift /= g.count;
    g.change /= g.count;
  }
  return g;
}

// A fade: the brightness slides everywhere in the same direction, and the mean difference is barely more than
// that slide. Beyond kCutJump on a single pair, it is a cut (read_tiles).
bool is_fade(const std::vector<TileView>& views, const Glide& g) {
  if (g.count == 0) return false;
  const double shift = g.shift;
  if (std::abs(shift) < scene::kFadeShift || g.change > 1.5 * std::abs(shift) + scene::kStillDiff)
    return false;
  int agree = 0;
  for (const TileView& v : views) {
    if (v.valid && v.shift * shift > 0.0 && std::abs(v.shift) >= 0.5F * scene::kFadeShift) ++agree;
  }
  return static_cast<float>(agree) >= scene::kFadeAgree * static_cast<float>(g.count);
}

// The centred and reduced model (flow pixels) as a working camera: x' = x + d(x).
bool grid_ok(const SceneFlowTiles& tiles) {
  const std::size_t count = static_cast<std::size_t>(tiles.cols) * static_cast<std::size_t>(tiles.rows);
  return count > 0 && tiles.tiles.size() == count;
}

// The tiles read, the unmatched share, the fade and the likely cut.
struct TileRead {
  std::vector<TileView> views;
  double unmatched = 0.0;
  bool fade = false;
  bool cut = false;
};
TileRead read_tiles(const SceneFlowTiles& tiles) {
  TileRead out;
  out.views.resize(tiles.tiles.size());
  double cells = 0.0;
  double unmatched = 0.0;
  for (int row = 0; row < tiles.rows; ++row) {
    for (int col = 0; col < tiles.cols; ++col) {
      const SceneTileSums& t = tiles.tiles[at(col, row, tiles.cols)];
      out.views[at(col, row, tiles.cols)] = view_of(t, col, row, tiles.flow_width, tiles.flow_height);
      cells += t.cells;
      unmatched += t.unmatched;
    }
  }
  out.unmatched = cells > 0.0 ? unmatched / cells : 0.0;
  const Glide glide = glide_of(out.views);
  const bool jump = glide.count > 0 && std::abs(glide.shift) >= scene::kCutJump;
  out.fade = !jump && is_fade(out.views, glide);
  out.cut = jump || (!out.fade && out.unmatched >= scene::kCutUnmatched);
  return out;
}

// A likely cut: the tiles read, then mark_cut; the next shot starts from its own classes.
SceneMotion cut_motion(SceneMotion out, const TileRead& read, int divisor, SceneHistory& history) {
  history.clear();
  out.unmatched = read.unmatched;
  out.tiles.resize(read.views.size());
  const auto scale = static_cast<float>(divisor);
  for (std::size_t i = 0; i < read.views.size(); ++i) {
    const TileView& v = read.views[i];
    out.tiles[i] = SceneTile{.dx = v.mx * scale, .dy = v.my * scale, .change = v.change, .shift = v.shift};
  }
  mark_cut(out);
  return out;
}

}  // namespace

Result<Plane<std::uint8_t>> scene_luma(const RgbImage& rgb, int divisor) {
  if (auto ok = check_rgb(rgb, "scene_luma"); !ok) return std::unexpected(ok.error());
  if (divisor < 1)
    return fail(ErrorCode::ParameterOutOfRange, std::format("scene_luma: divisor {}", divisor));
  const int width = rgb.width() / divisor;
  const int height = rgb.height() / divisor;
  if (width < kSceneFlowMinSide || height < kSceneFlowMinSide) {
    return fail(ErrorCode::DimensionOutOfRange,
                std::format("scene_luma: flow {}x{} too small", width, height));
  }
  const Coefficients k = coefficients(Matrix::Bt709);
  const float kg = 1.0F - k.kr - k.kb;
  const float area = 1.0F / static_cast<float>(divisor * divisor);
  Plane<std::uint8_t> out(width, height);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float sum = 0.0F;
      for (int j = 0; j < divisor; ++j) {
        for (int i = 0; i < divisor; ++i) {
          const Rgb c = rgb.at(x * divisor + i, y * divisor + j);
          sum += k.kr * c.r + kg * c.g + k.kb * c.b;
        }
      }
      const float luma = std::clamp(sum * area, 0.0F, 1.0F);
      out.at(x, y) = static_cast<std::uint8_t>(static_cast<int>(std::floor(255.0F * luma + 0.5F)));
    }
  }
  return out;
}

Result<SceneFlowTiles> scene_tile_sums(const Plane<std::uint8_t>& a, const Plane<std::uint8_t>& b,
                                       const Plane<FlowVector>& flow, const Plane<std::uint8_t>& cost,
                                       int divisor) {
  if (auto ok = check_plane(a, "scene_tile_sums: a"); !ok) return std::unexpected(ok.error());
  if (auto ok = check_same_size(a, b, "scene_tile_sums: a and b"); !ok) return std::unexpected(ok.error());
  const int cells_x = scene_flow_cells(a.width);
  const int cells_y = scene_flow_cells(a.height);
  if (flow.width != cells_x || flow.height != cells_y || cost.width != cells_x || cost.height != cells_y ||
      flow.data.size() != flow.area() || cost.data.size() != cost.area()) {
    return fail(ErrorCode::SizeMismatch,
                std::format("scene_tile_sums: flow {}x{} and cost {}x{} for {}x{} vectors", flow.width,
                            flow.height, cost.width, cost.height, cells_x, cells_y));
  }
  SceneFlowTiles out{.divisor = divisor,
                     .flow_width = a.width,
                     .flow_height = a.height,
                     .cols = scene_flow_tiles(a.width),
                     .rows = scene_flow_tiles(a.height),
                     .tiles = {}};
  out.tiles.resize(static_cast<std::size_t>(out.cols) * static_cast<std::size_t>(out.rows));
  for (int row = 0; row < out.rows; ++row) {
    for (int col = 0; col < out.cols; ++col) {
      // Integer sums, like the kernel: the result does not depend on the order.
      std::int64_t cells = 0;
      std::int64_t sx = 0;
      std::int64_t sy = 0;
      std::int64_t sxx = 0;
      std::int64_t syy = 0;
      std::int64_t sc = 0;
      std::int64_t bad = 0;
      for (int j = row * kSceneTileCells; j < std::min((row + 1) * kSceneTileCells, cells_y); ++j) {
        for (int i = col * kSceneTileCells; i < std::min((col + 1) * kSceneTileCells, cells_x); ++i) {
          const FlowVector v = flow.at(i, j);
          const std::uint8_t c = cost.at(i, j);
          ++cells;
          sx += v.x;
          sy += v.y;
          sxx += std::int64_t{v.x} * v.x;
          syy += std::int64_t{v.y} * v.y;
          sc += c;
          bad += c >= kSceneCostHigh ? 1 : 0;
        }
      }
      std::int64_t pixels = 0;
      std::int64_t texture = 0;
      std::int64_t diff = 0;
      std::int64_t signed_diff = 0;
      const int y1 = std::min((row + 1) * kSceneTileFlowPixels, a.height);
      const int x1 = std::min((col + 1) * kSceneTileFlowPixels, a.width);
      for (int y = row * kSceneTileFlowPixels; y < y1; ++y) {
        for (int x = col * kSceneTileFlowPixels; x < x1; ++x) {
          const int va = a.data[at(x, y, a.width)];
          const int vb = b.data[at(x, y, b.width)];
          ++pixels;
          if (x + 1 < a.width) texture += std::abs(int{a.data[at(x + 1, y, a.width)]} - va);
          if (y + 1 < a.height) texture += std::abs(int{a.data[at(x, y + 1, a.width)]} - va);
          diff += std::abs(vb - va);
          signed_diff += vb - va;
        }
      }
      out.tiles[at(col, row, out.cols)] =
          SceneTileSums{.cells = static_cast<float>(cells),
                        .sum_x = static_cast<float>(sx) / kVectorUnit,
                        .sum_y = static_cast<float>(sy) / kVectorUnit,
                        .sum_xx = static_cast<float>(sxx) / (kVectorUnit * kVectorUnit),
                        .sum_yy = static_cast<float>(syy) / (kVectorUnit * kVectorUnit),
                        .cost = static_cast<float>(sc),
                        .unmatched = static_cast<float>(bad),
                        .pixels = static_cast<float>(pixels),
                        .texture = static_cast<float>(texture),
                        .diff = static_cast<float>(diff),
                        .signed_diff = static_cast<float>(signed_diff)};
    }
  }
  return out;
}

SceneCamera scene_camera_of(const SceneFlowTiles& tiles) {
  SceneCamera out;
  if (!grid_ok(tiles)) return out;
  const TileRead read = read_tiles(tiles);
  if (read.cut) return out;
  const Frame f = frame_of(tiles);
  // The flow bench's thresholds are in pixels at 720p: × flow height / 720.
  const scene_fit::CameraFit fit =
      scene_fit::fit_camera(read.views, f.cx, f.cy, f.scale, tiles.flow_height / 720.0);
  if (!fit.fit) return out;
  out.fit = true;
  out.model = fit.model.c;
  out.residual = fit.residual;
  out.background = fit.background;
  for (std::size_t i = 0; i < out.background.size(); ++i) {
    if (out.background[i]) out.background_pixels += static_cast<int>(tiles.tiles[i].pixels);
  }
  return out;
}

SceneMotion scene_motion_of(const SceneFlowTiles& tiles, SceneHistory& history, const SceneCamera& camera) {
  SceneMotion out;
  out.cols = tiles.cols;
  out.rows = tiles.rows;
  out.tile_px = kSceneTileFlowPixels * tiles.divisor;
  if (!grid_ok(tiles)) {
    history.clear();
    out.cols = 0;
    out.rows = 0;
    return out;
  }
  const std::size_t count = tiles.tiles.size();
  const TileRead read = read_tiles(tiles);
  if (read.cut) return cut_motion(std::move(out), read, tiles.divisor, history);
  const std::vector<TileView>& views = read.views;
  out.unmatched = read.unmatched;
  out.fade = read.fade;

  const Frame f = frame_of(tiles);
  const SceneCamera none;
  const SceneCamera& used = camera.fit ? camera : none;
  const SceneCameraWork work = scene_camera_work(used, tiles.flow_width, tiles.flow_height, tiles.divisor);
  out.camera_fit = work.fit;
  out.camera = work.camera;
  out.camera_refined = work.refined;
  out.residual = work.residual;
  out.residual_tiles = work.residual_tiles;
  if (used.fit) {
    const auto& c = out.camera;
    out.background_held = std::hypot(c[0], c[3]) < scene::kHeldCamera &&
                          std::abs(c[1] - 1.0) < scene::kHeldLinear && std::abs(c[2]) < scene::kHeldLinear &&
                          std::abs(c[4]) < scene::kHeldLinear && std::abs(c[5] - 1.0) < scene::kHeldLinear;
  }
  const bool camera_moves = used.fit && !out.background_held;

  const bool same_grid =
      history.cols == tiles.cols && history.rows == tiles.rows && history.held.size() == count;
  if (!same_grid) {
    history.cols = tiles.cols;
    history.rows = tiles.rows;
    history.held.assign(count, SceneClass::Uncertain);
    history.seen.assign(count, SceneClass::Uncertain);
    history.idle.assign(count, 0U);
  }
  out.tiles.resize(count);
  std::size_t moving = 0;  // tiles moving apart from the camera (moves_off_camera)
  const auto divisor = static_cast<float>(tiles.divisor);
  const double unit = tiles.flow_height / 720.0;
  std::vector<Seen> seens(count);
  for (std::size_t i = 0; i < count; ++i) seens[i] = seen_of(used, i, unit);
  const std::vector<std::uint8_t> sharp = near_sharp(seens, tiles.cols, tiles.rows);
  for (std::size_t i = 0; i < count; ++i) {
    const TileView& v = views[i];
    const Seen& seen = seens[i];
    const Classified raw = raw_class(v, used, seen, f, out.fade, sharp[i] != 0U);
    const bool changed = tile_changed(v) || seen.moving;  // a light moves (kMovingShare)
    if (moves_off_camera(raw.kind, changed, used.fit)) ++moving;
    const Classified kept = smoothed(history, i, raw, !same_grid, !changed && !camera_moves);
    out.tiles[i] = SceneTile{.kind = kept.kind,
                             .confidence = kept.confidence,
                             .dx = v.mx * divisor,
                             .dy = v.my * divisor,
                             .change = v.change,
                             .shift = v.shift,
                             .changed = changed};
  }
  out.drawing_held =
      !out.fade && static_cast<float>(moving) <= scene::kDrawingHeldShare * static_cast<float>(count);
  return out;
}

SceneMotion scene_motion_of(const SceneFlowTiles& tiles, SceneHistory& history) {
  return scene_motion_of(tiles, history, scene_camera_of(tiles));
}

void mark_cut(SceneMotion& motion) {
  const SceneMotion still;
  motion.camera = still.camera;
  motion.camera_fit = false;
  motion.camera_refined = false;
  motion.residual = 0.0;
  motion.residual_tiles = 0;
  motion.drawing_held = false;
  motion.background_held = false;
  motion.fade = false;
  motion.cut_likely = true;
  motion.roundtrip.reset();
  motion.roundtrip_photo_edge_a.clear();
  for (SceneTile& tile : motion.tiles) {
    tile.kind = SceneClass::Uncertain;
    tile.confidence = 0.0F;
    tile.changed = true;
  }
}

}  // namespace kirari::kernels::ref
