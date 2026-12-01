// Rejeu exploratoire : identité de deux transports locaux, sans réécrire la
// carte globale.
#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>

#include "app/play/layer_plan.h"
#include "kernels/ref/scene_camera.h"
#include "kernels/ref/scene_fit.h"
#include "kernels/ref/scene_flow.h"
#include "kernels/ref/scene_secondary.h"
using namespace kirari::kernels;
using namespace kirari::app::play;

struct Local {
  std::optional<SceneDecorPlane> plane;
  ref::SceneCamera camera;
};

bool still_with_flow(const SceneTileSums& t, const SceneTileCheck& c, const std::array<double, 6>& model,
                     int col, int row, int w, int h) {
  if (t.cells <= 0 || t.pixels <= 0 || t.texture / t.pixels < scene::kFitTexture ||
      c.pixels < scene::kCheckCover * 256 || c.moving >= scene::kMovingShare)
    return false;
  if (c.l1 >= scene::kCheckFloor * c.pixels) return std::hypot(c.sx, c.sy) < scene::kShiftMoving * h / 720.;
  // La preuve faible exige un autre instrument fiable ET un faible écart à
  // l'image sous CETTE affine.
  if (t.unmatched / t.cells > 1 - scene::kFitMatched || c.error > scene::kStillDiff) return false;
  double mx = t.sum_x / t.cells, my = t.sum_y / t.cells;
  if (std::sqrt(std::max(0., t.sum_xx / t.cells + t.sum_yy / t.cells - mx * mx - my * my)) >
      scene::kSpreadMax)
    return false;
  const double scale = .5 * std::max(w, h),
               x = (.5 * (col * 16 + std::min(w, (col + 1) * 16)) - .5 * w) / scale,
               y = (.5 * (row * 16 + std::min(h, (row + 1) * 16)) - .5 * h) / scale;
  return std::hypot(mx - model[0] - model[1] * x - model[2] * y,
                    my - model[3] - model[4] * x - model[5] * y) <= scene::kFitBoundLow * h / 720.;
}

bool prior_at(const ref::SceneSecondaryHistory& hist, int col, int row, int w, int h) {
  const auto& c = hist.camera.model;
  const double scale = .5 * std::max(w, h);
  const double x = .5 * (col * 16 + std::min(w, (col + 1) * 16)),
               y = .5 * (row * 16 + std::min(h, (row + 1) * 16));
  const double a = 1 + c[1] / scale, b = c[2] / scale, d = c[4] / scale, e = 1 + c[5] / scale;
  const double ox = c[0] - (c[1] * w + c[2] * h) * .5 / scale, oy = c[3] - (c[4] * w + c[5] * h) * .5 / scale,
               det = a * e - b * d;
  double px = (e * (x - ox) - b * (y - oy)) / det, py = (-d * (x - ox) + a * (y - oy)) / det;
  return px >= 0 && py >= 0 && px < w && py < h &&
         hist.camera.decor[(int(py) / 16) * ((w + 15) / 16) + int(px) / 16];
}

bool local_gap(const std::array<double, 6>& a, const std::array<double, 6>& b, int col, int row, int w,
               int h) {
  const double scale = .5 * std::max(w, h), unit = h / 720.;
  for (double x : {double(col * 16), double(std::min(w, (col + 1) * 16))})
    for (double y : {double(row * 16), double(std::min(h, (row + 1) * 16))}) {
      const double u = (x - .5 * w) / scale, v = (y - .5 * h) / scale;
      if (std::hypot(a[0] - b[0] + (a[1] - b[1]) * u + (a[2] - b[2]) * v,
                     a[3] - b[3] + (a[4] - b[4]) * u + (a[5] - b[5]) * v) > scene::kFitBoundLow * unit)
        return false;
    }
  return true;
}

Local combined_verify(const SceneFlowTiles& t, const SceneCameraRefined& r, ref::SceneSecondaryHistory& hist,
                      bool local_gap_only) {
  if (r.steps <= 0) {
    hist.clear();
    return {};
  }
  const bool continued =
      hist.camera.refined && hist.flow_width == t.flow_width && hist.flow_height == t.flow_height &&
      (local_gap_only || ref::scene_camera_gap(hist.camera.model, r.model, t.flow_width, t.flow_height) <=
                             scene::kFitBoundLow * t.flow_height / 720.);
  std::vector<std::uint8_t> seen(t.tiles.size(), 0), stable(t.tiles.size(), 0);
  std::vector<double> errors;
  int count = 0, countstable = 0, pixels = 0, strong = 0;
  for (unsigned i = 0; i < t.tiles.size(); ++i) {
    int col = i % t.cols, row = i / t.cols;
    const auto& ct = r.tiles[i];
    if (!still_with_flow(t.tiles[i], ct, r.model, col, row, t.flow_width, t.flow_height)) continue;
    seen[i] = 1;
    ++count;
    pixels += t.tiles[i].pixels;
    if (ct.l1 >= scene::kCheckFloor * ct.pixels) ++strong;
    if (continued && prior_at(hist, col, row, t.flow_width, t.flow_height) &&
        (!local_gap_only || local_gap(hist.camera.model, r.model, col, row, t.flow_width, t.flow_height))) {
      stable[i] = 1;
      ++countstable;
      if (ct.l1 >= scene::kCheckFloor * ct.pixels) errors.push_back(std::hypot(ct.sx, ct.sy));
    }
  }
  const int minimum = std::max(scene::kFitMinTiles, int(std::ceil(scene::kFitMinShare * t.tiles.size())));
  if (count < minimum || strong < scene::kCheckMinTiles) {
    hist.clear();
    return {};
  }
  ref::SceneCamera camera{
      .fit = true, .model = r.model, .decor = std::move(seen), .decor_pixels = pixels, .refined = true};
  hist = {.camera = camera, .flow_width = t.flow_width, .flow_height = t.flow_height, .divisor = t.divisor};
  camera.checks = r.tiles;
  auto work = ref::scene_camera_work(camera, t.flow_width, t.flow_height, t.divisor);
  if (countstable < minimum || errors.size() < scene::kCheckMinTiles) return {{}, std::move(camera)};
  const float residual = ref::scene_fit::median_of(errors) * t.divisor;
  return {SceneDecorPlane{.camera = work.camera, .residual = residual, .decor = std::move(stable)},
          std::move(camera)};
}

Local local(const SceneFlowTiles& sums, const ref::SceneCamera& primary, const SceneMotion& global,
            const Plane<std::uint8_t>& a, const Plane<std::uint8_t>& b, ref::SceneSecondaryHistory& history) {
  const auto c = ref::scene_secondary_request(sums, primary, global, history);
  if (!c) {
    history.clear();
    return {};
  }
  const auto own = ref::scene_camera_refine(a, b, c->request);
  if (!own) {
    history.clear();
    return {};
  }
  auto plane = ref::scene_secondary_verify(sums, *c, *own, history);
  auto camera = history.camera;
  if (camera.refined) camera.checks = own->tiles;
  return {std::move(plane), std::move(camera)};
}

Local raw_local(const SceneFlowTiles& sums, const ref::SceneCamera& primary, const SceneMotion& global,
                const Plane<std::uint8_t>& a, const Plane<std::uint8_t>& b,
                ref::SceneSecondaryHistory& history, bool combined, bool local_gap_only) {
  if (history.camera.refined) {
    if (!combined) return local(sums, primary, global, a, b, history);
    if (!primary.refined || global.cut_likely || global.fade) {
      history.clear();
      return {};
    }
    auto request = ref::scene_camera_request(history.camera);
    if (!request) {
      history.clear();
      return {};
    }
    auto own = ref::scene_camera_refine(a, b, *request);
    if (!own) {
      history.clear();
      return {};
    }
    return combined_verify(sums, *own, history, local_gap_only);
  }
  if (!primary.refined || global.cut_likely || global.fade) return {};
  const double side = scene::kFitBoundLow * sums.flow_height / 720.;
  std::map<std::pair<int, int>, std::vector<unsigned>> bins;
  for (unsigned i = 0; i < sums.tiles.size(); ++i) {
    const auto& t = sums.tiles[i];
    if (t.cells <= 0 || t.pixels <= 0 || t.texture / t.pixels < scene::kFitTexture ||
        t.unmatched / t.cells > 1 - scene::kFitMatched)
      continue;
    double mx = t.sum_x / t.cells, my = t.sum_y / t.cells;
    if (std::sqrt(std::max(0., t.sum_xx / t.cells + t.sum_yy / t.cells - mx * mx - my * my)) >
        scene::kSpreadMax)
      continue;
    auto key = std::pair{int(std::lround(mx / side)), int(std::lround(my / side))};
    if (key == std::pair{0, 0}) continue;
    bins[key].push_back(i);
  }
  if (bins.empty()) return {};
  auto it = std::max_element(bins.begin(), bins.end(),
                             [](const auto& a, const auto& b) { return a.second.size() < b.second.size(); });
  const int minimum = std::max(scene::kFitMinTiles, int(std::ceil(scene::kFitMinShare * sums.tiles.size())));
  if (it->second.size() < minimum) return {};
  auto model = std::array<double, 6>{it->first.first * side, 0., 0., it->first.second * side, 0., 0.};
  std::vector<std::uint8_t> decor(sums.tiles.size(), 0);
  for (unsigned i : it->second) decor[i] = 1;
  ref::SceneSecondaryCandidate c{.request = {.model = model, .decor = std::move(decor)},
                                 .flow_width = sums.flow_width,
                                 .flow_height = sums.flow_height,
                                 .divisor = sums.divisor};
  const auto own = ref::scene_camera_refine(a, b, c.request);
  if (!own) return {};
  if (combined) return combined_verify(sums, *own, history, local_gap_only);
  auto plane = ref::scene_secondary_verify(sums, c, *own, history);
  int measured = 0, stable = 0;
  for (unsigned i = 0; i < own->tiles.size(); ++i) {
    const auto& ct = own->tiles[i];
    if (sums.tiles[i].pixels <= 0 || sums.tiles[i].texture / sums.tiles[i].pixels < scene::kFitTexture)
      continue;
    if (ct.pixels >= scene::kCheckCover * 256 && ct.l1 >= scene::kCheckFloor * ct.pixels) {
      ++measured;
      if (ct.moving < scene::kMovingShare &&
          std::hypot(ct.sx, ct.sy) < scene::kShiftMoving * sums.flow_height / 720.)
        ++stable;
    }
  }
  std::cerr << "seed " << model[0] << ' ' << model[3] << " size " << it->second.size() << " fit";
  for (auto v : own->model) std::cerr << ' ' << v;
  std::cerr << " checks " << measured << ' ' << stable << " stored " << history.camera.refined << '\n';
  auto camera = history.camera;
  if (camera.refined) camera.checks = own->tiles;
  return {std::move(plane), std::move(camera)};
}

std::vector<std::uint8_t> planned(SceneMotion global, const std::optional<SceneDecorPlane>& plane, int w,
                                  int h) {
  global.camera_fit = false;
  global.secondary_decor = plane;
  bool borrowed = false;
  auto layers = plan_layer_planes(global, std::nullopt, w * 2, h * 2, borrowed);
  if (layers.secondary) return layers.secondary->decor;
  return std::vector<std::uint8_t>(global.tiles.size(), 0);
}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 1;
  std::filesystem::path outdir(argv[1]);
  std::filesystem::create_directories(outdir);
  ref::SceneSecondaryHistory h1, h2;
  ref::SceneHistory history;
  std::cout << "pair\tcut\tfade\tfirstproof\tsecondproof\tfirst\tsecond\toverla"
               "p\ta0\ta1\ta2\ta3\ta4\ta5\tb0\tb1\tb2\tb3\tb4\tb5\n";
  int w, h, i = 0;
  std::string pa, pb, pf;
  const auto count = [](const auto& m) { return std::count(m.begin(), m.end(), std::uint8_t{1}); };
  while (std::cin >> w >> h >> pa >> pb >> pf) {
    Plane<std::uint8_t> a(w, h), b(w, h), cost(scene_flow_cells(w), scene_flow_cells(h));
    Plane<ref::FlowVector> flow(cost.width, cost.height);
    std::ifstream fa(pa, std::ios::binary), fb(pb, std::ios::binary), ff(pf, std::ios::binary);
    fa.read(reinterpret_cast<char*>(a.data.data()), a.data.size());
    fb.read(reinterpret_cast<char*>(b.data.data()), b.data.size());
    ff.read(reinterpret_cast<char*>(flow.data.data()), flow.data.size() * sizeof(ref::FlowVector));
    ff.read(reinterpret_cast<char*>(cost.data.data()), cost.data.size());
    if (!fa || !fb || !ff) return 2;
    auto sums = ref::scene_tile_sums(a, b, flow, cost, 2);
    if (!sums) return 3;
    auto primary = ref::scene_camera_of(*sums);
    auto request = ref::scene_camera_request(primary);
    if (request) {
      auto r = ref::scene_camera_refine(a, b, *request);
      if (r) ref::scene_camera_apply(primary, *r);
    }
    auto global = ref::scene_motion_of(*sums, history, primary);
    const auto first = local(*sums, primary, global, a, b, h1);
    // Exclusion du support déjà expliqué : une deuxième affine doit expliquer
    // des observations distinctes.
    auto unexplained = *sums;
    if (first.camera.decor.size() == unexplained.tiles.size())
      for (unsigned j = 0; j < unexplained.tiles.size(); ++j)
        if (first.camera.decor[j]) unexplained.tiles[j] = {};
    auto second = argc == 3 ? raw_local(unexplained, first.camera, global, a, b, h2,
                                        std::string(argv[2]) != "raw", std::string(argv[2]) == "local-gap")
                            : local(unexplained, first.camera, global, a, b, h2);
    const bool distinct =
        first.camera.refined && second.camera.refined &&
        ref::scene_camera_gap(first.camera.model, second.camera.model, w, h) > scene::kFitBoundLow * h / 720.;
    if (!distinct) {
      h2.clear();
      second = {};
    }
    auto fm = planned(global, first.plane, w, h), sm = planned(global, second.plane, w, h);
    int overlap = 0;
    for (unsigned j = 0; j < fm.size(); ++j) {
      if (fm[j] && sm[j]) {
        ++overlap;
        fm[j] = 0;
        sm[j] = 0;
      }
    }
    std::cout << i << '\t' << global.cut_likely << '\t' << global.fade << '\t'
              << (first.plane ? count(first.plane->decor) : 0) << '\t'
              << (second.plane ? count(second.plane->decor) : 0) << '\t' << count(fm) << '\t' << count(sm)
              << '\t' << overlap;
    for (auto v : first.camera.model) std::cout << '\t' << v;
    for (auto v : second.camera.model) std::cout << '\t' << v;
    std::cout << '\n';
    std::ofstream masks(outdir / std::format("{:03}.mask", i), std::ios::binary);
    masks.write(reinterpret_cast<const char*>(fm.data()), fm.size());
    masks.write(reinterpret_cast<const char*>(sm.data()), sm.size());
    ++i;
  }
}
