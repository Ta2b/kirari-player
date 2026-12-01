// Essai CPU hors lecteur : un mouvement rigide secondaire n'est pas une preuve sémantique de décor.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "kernels/ref/scene_camera.h"
#include "kernels/ref/scene_fit.h"
#include "kernels/ref/scene_flow.h"
using namespace kirari::kernels;
namespace {
using ref::scene_fit::median_of;
bool load(const std::string& name, void* p, std::size_t n) {
  std::ifstream f(name, std::ios::binary);
  f.read(static_cast<char*>(p), static_cast<std::streamsize>(n));
  return f.gcount() == static_cast<std::streamsize>(n);
}
std::array<double, 2> displacement(const ref::SceneCamera& c, int col, int row, int w, int h) {
  const double scale = .5 * std::max(w, h), x = (std::min(w, col * 16 + 8) - .5 * w) / scale,
               y = (std::min(h, row * 16 + 8) - .5 * h) / scale;
  return {c.model[0] + c.model[1] * x + c.model[2] * y, c.model[3] + c.model[4] * x + c.model[5] * y};
}
bool candidate(const SceneTileSums& t) {
  if (t.cells <= 0 || t.pixels <= 0) return false;
  const float x = t.sum_x / t.cells, y = t.sum_y / t.cells;
  const float variance =
      std::max(0.F, t.sum_xx / t.cells - x * x) + std::max(0.F, t.sum_yy / t.cells - y * y);
  return 1.F - t.unmatched / t.cells >= scene::kFitMatched && t.texture / t.pixels >= scene::kFitTexture &&
         std::sqrt(variance) <= scene::kSpreadMax;
}
bool still(const SceneTileCheck& c, double unit) {
  return c.pixels >= scene::kCheckCover * 256 && c.moving < scene::kMovingShare &&
         (c.l1 < scene::kCheckFloor * c.pixels || std::hypot(c.sx, c.sy) < scene::kShiftMoving * unit);
}
void refine(ref::SceneCamera& c, const Plane<std::uint8_t>& a, const Plane<std::uint8_t>& b) {
  const auto req = ref::scene_camera_request(c);
  if (!req) return;
  const auto out = ref::scene_camera_refine(a, b, *req);
  if (out) ref::scene_camera_apply(c, *out);
}
struct Roi {
  int x0, y0, x1, y1;
};
constexpr std::array<Roi, 3> rois{{{40, 425, 360, 500}, {40, 135, 340, 295}, {390, 50, 650, 520}}};
struct Previous {
  std::array<double, 6> model{};
  std::vector<std::uint8_t> mask;
  bool fit = false;
};
Previous previous;
bool from_checks = false;
bool tracking = false;
void run(const SceneFlowTiles& t, const Plane<std::uint8_t>& a, const Plane<std::uint8_t>& b, int pair) {
  auto main = ref::scene_camera_of(t);
  refine(main, a, b);
  const double unit = t.flow_height / 720.;
  SceneFlowTiles observations = t;
  if (from_checks) {
    for (std::size_t i = 0; i < observations.tiles.size(); ++i) {
      auto& tile = observations.tiles[i];
      if (i >= main.checks.size()) {
        tile = {};
        continue;
      }
      const auto& check = main.checks[i];
      if (tile.pixels <= 0 || tile.texture < scene::kFitTexture * tile.pixels ||
          check.pixels < scene::kCheckCover * 256 || check.l1 < scene::kCheckFloor * check.pixels ||
          check.settled >= scene::kLightKept * check.error) {
        tile = {};
        continue;
      }
      const auto prediction = displacement(main, static_cast<int>(i) % t.cols, static_cast<int>(i) / t.cols,
                                           t.flow_width, t.flow_height);
      const float x = static_cast<float>(prediction[0]) + check.sx;
      const float y = static_cast<float>(prediction[1]) + check.sy;
      tile.unmatched = 0;  // Ces observations viennent de l'image, pas d'un vecteur NVOF certifié.
      tile.cost = 0;
      tile.sum_x = tile.cells * x;
      tile.sum_y = tile.cells * y;
      tile.sum_xx = tile.cells * x * x;
      tile.sum_yy = tile.cells * y * y;
    }
  }
  // Seuil de rejet identique à scene_fit : MAD des proches, borné par les constantes existantes.
  std::vector<double> residual(t.tiles.size(), 0), near;
  for (std::size_t i = 0; i < t.tiles.size(); ++i) {
    const auto& s = observations.tiles[i];
    if (!candidate(s) || !main.fit) continue;
    auto d = displacement(main, static_cast<int>(i) % t.cols, static_cast<int>(i) / t.cols, t.flow_width,
                          t.flow_height);
    residual[i] = std::hypot(s.sum_x / s.cells - d[0], s.sum_y / s.cells - d[1]);
    if (residual[i] < scene::kFitNear * unit) near.push_back(residual[i]);
  }
  const double bound = from_checks    ? scene::kShiftMoving * unit
                       : near.empty() ? scene::kFitBoundHigh * unit
                                      : std::clamp(scene::kFitMad * median_of(near),
                                                   scene::kFitBoundLow * unit, scene::kFitBoundHigh * unit);
  SceneFlowTiles outliers = observations;
  int outside = 0;
  for (std::size_t i = 0; i < t.tiles.size(); ++i) {
    if (!candidate(observations.tiles[i]) || residual[i] <= bound)
      outliers.tiles[i] = {};
    else
      ++outside;
  }
  auto secondary = ref::scene_camera_of(outliers);
  refine(secondary, a, b);
  bool tracked = false;
  if (tracking && from_checks && previous.fit && main.fit) {
    ref::SceneCamera carried;
    carried.fit = true;
    carried.model = previous.model;
    carried.decor = previous.mask;
    for (std::size_t i = 0; i < carried.decor.size(); ++i)
      if (carried.decor[i]) carried.decor_pixels += static_cast<int>(t.tiles[i].pixels);
    refine(carried, a, b);
    const double old_gap = secondary.refined ? ref::scene_camera_gap(previous.model, secondary.model,
                                                                     t.flow_width, t.flow_height)
                                             : 999;
    if (carried.refined && old_gap > scene::kFitBoundLow * unit &&
        ref::scene_camera_gap(previous.model, carried.model, t.flow_width, t.flow_height) <=
            scene::kFitBoundHigh * unit) {
      secondary = std::move(carried);
      tracked = true;
    }
  }
  std::vector<std::uint8_t> mask(t.tiles.size(), 0);
  int support = 0, left = 0, right = 0, stable = 0;
  std::vector<double> errors, shifts;
  const double gap = previous.fit && secondary.fit
                         ? ref::scene_camera_gap(previous.model, secondary.model, t.flow_width, t.flow_height)
                         : 999;
  if (secondary.refined) {
    for (std::size_t i = 0; i < t.tiles.size(); ++i) {
      if (i >= secondary.checks.size() || !still(secondary.checks[i], unit)) continue;
      if (tracking && from_checks) {
        if (t.tiles[i].pixels <= 0 || t.tiles[i].texture < scene::kFitTexture * t.tiles[i].pixels ||
            secondary.checks[i].l1 < scene::kCheckFloor * secondary.checks[i].pixels)
          continue;
      } else if (!candidate(observations.tiles[i]))
        continue;
      const auto& s = observations.tiles[i];
      auto d = displacement(secondary, static_cast<int>(i) % t.cols, static_cast<int>(i) / t.cols,
                            t.flow_width, t.flow_height);
      if (!tracking && std::hypot(s.sum_x / s.cells - d[0], s.sum_y / s.cells - d[1]) > bound) continue;
      mask[i] = 1;
      ++support;
      left += i % t.cols == 0;
      right += i % t.cols == static_cast<std::size_t>(t.cols - 1);
      if (gap <= scene::kFitBoundLow * unit && i < previous.mask.size() && previous.mask[i]) ++stable;
      errors.push_back(secondary.checks[i].error);
      shifts.push_back(std::hypot(secondary.checks[i].sx, secondary.checks[i].sy));
    }
  }
  int min_col = t.cols, max_col = -1, min_row = t.rows, max_row = -1;
  for (std::size_t i = 0; i < mask.size(); ++i)
    if (mask[i]) {
      min_col = std::min(min_col, static_cast<int>(i) % t.cols);
      max_col = std::max(max_col, static_cast<int>(i) % t.cols);
      min_row = std::min(min_row, static_cast<int>(i) / t.cols);
      max_row = std::max(max_row, static_cast<int>(i) / t.cols);
    }
  const int span_x = max_col >= min_col ? 16 * (max_col - min_col + 1) : 0;
  const int span_y = max_row >= min_row ? 16 * (max_row - min_row + 1) : 0;
  std::cout << pair << '\t' << main.fit << '\t' << main.refined << '\t' << main.check << '\t' << bound << '\t'
            << outside << '\t' << secondary.fit << '\t' << secondary.refined << '\t' << secondary.check
            << '\t' << support << '\t' << stable << '\t' << left << '\t' << right << '\t' << gap << '\t'
            << median_of(errors) << '\t' << median_of(shifts) << '\t' << tracked << '\t' << span_x << '\t'
            << span_y;
  for (const auto roi : rois) {
    int n = 0, primary = 0, second = 0, both = 0;
    std::vector<double> sx, dy, err, mv;
    for (int row = 0; row < t.rows; ++row)
      for (int col = 0; col < t.cols; ++col) {
        const int x = col * 16 + 8, y = row * 16 + 8;
        if (x < roi.x0 || x >= roi.x1 || y < roi.y0 || y >= roi.y1) continue;
        const auto i = static_cast<std::size_t>(row * t.cols + col);
        ++n;
        const bool p = i < main.checks.size() && still(main.checks[i], unit);
        primary += p;
        second += mask[i];
        both += p || mask[i];
        if (secondary.refined && i < secondary.checks.size()) {
          const auto& c = secondary.checks[i];
          sx.push_back(c.sx);
          dy.push_back(c.sy);
          err.push_back(c.error);
          mv.push_back(c.moving);
        }
      }
    std::cout << '\t' << n << '\t' << primary << '\t' << second << '\t' << both << '\t' << median_of(sx)
              << '\t' << median_of(dy) << '\t' << median_of(err) << '\t' << median_of(mv);
  }
  for (double x : secondary.model) std::cout << '\t' << x;
  std::cout << '\n';
  previous = {secondary.model, std::move(mask), secondary.refined};
}
}  // namespace
int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--checks") from_checks = true;
    if (std::string(argv[i]) == "--track") tracking = true;
  }
  std::cout << "pair\tmainfit\tmainref\tmaincheck\tbound\toutliers\tsecondfit\tsecondref\tsecondcheck\tsuppor"
               "t\tstable\tleft\tright\tgap\terror\tshift\ttracked\tspan_x\tspan_y";
  for (const auto* r : {"fence", "score", "actor"})
    for (const auto* c : {"n", "primary", "secondary", "union", "sx", "sy", "error", "moving"})
      std::cout << '\t' << r << '_' << c;
  for (int k = 0; k < 6; ++k) std::cout << "\tm" << k;
  std::cout << '\n';
  int w, h, pair = 0;
  std::string pa, pb, pf;
  while (std::cin >> w >> h >> pa >> pb >> pf) {
    Plane<std::uint8_t> a(w, h), b(w, h), cost(scene_flow_cells(w), scene_flow_cells(h));
    Plane<ref::FlowVector> flow(cost.width, cost.height);
    if (!load(pa, a.data.data(), a.data.size()) || !load(pb, b.data.data(), b.data.size())) return 2;
    std::ifstream f(pf, std::ios::binary);
    f.read(reinterpret_cast<char*>(flow.data.data()),
           static_cast<std::streamsize>(flow.data.size() * sizeof(ref::FlowVector)));
    f.read(reinterpret_cast<char*>(cost.data.data()), static_cast<std::streamsize>(cost.data.size()));
    if (!f) return 3;
    auto tiles = ref::scene_tile_sums(a, b, flow, cost, 2);
    if (!tiles) return 4;
    run(*tiles, a, b, pair++);
  }
}
