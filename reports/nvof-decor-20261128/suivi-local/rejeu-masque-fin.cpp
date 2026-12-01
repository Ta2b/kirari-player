// Essai hors lecteur : même modèle local, vérification plus fine et protections
// inchangées.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "app/play/layer_plan.h"
#include "kernels/ref/scene_camera.h"
#include "kernels/ref/scene_fit.h"
#include "kernels/ref/scene_flow.h"
using namespace kirari::kernels;
int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) return 1;
  int side = std::stoi(argv[3]);
  std::ifstream models(argv[1]);
  std::filesystem::path outdir(argv[2]);
  std::filesystem::create_directories(outdir);
  std::vector<std::uint8_t> previous;
  std::array<double, 6> last{};
  ref::SceneHistory history;
  std::cout << "pair\tpublished\tsupport\tresidual\tsecondary_tiles\tprimary_"
               "after\tm0\tm1\tm2\tm3\tm4\tm5\n";
  int w, h, pair = 0, index, available;
  std::string pa, pb, pf;
  while (std::cin >> w >> h >> pa >> pb >> pf) {
    std::array<double, 6> model{};
    models >> index >> available;
    for (auto& v : model) models >> v;
    if (!models || index != pair) return 2;
    Plane<std::uint8_t> a(w, h), b(w, h), cost(scene_flow_cells(w), scene_flow_cells(h));
    Plane<ref::FlowVector> flow(cost.width, cost.height);
    std::ifstream fa(pa, std::ios::binary), fb(pb, std::ios::binary), ff(pf, std::ios::binary);
    fa.read(reinterpret_cast<char*>(a.data.data()), a.data.size());
    fb.read(reinterpret_cast<char*>(b.data.data()), b.data.size());
    ff.read(reinterpret_cast<char*>(flow.data.data()), flow.data.size() * sizeof(ref::FlowVector));
    ff.read(reinterpret_cast<char*>(cost.data.data()), cost.data.size());
    auto sums = ref::scene_tile_sums(a, b, flow, cost, 2);
    if (!sums) return 3;
    auto primary = ref::scene_camera_of(*sums);
    auto request = ref::scene_camera_request(primary);
    if (request) {
      auto r = ref::scene_camera_refine(a, b, *request);
      if (r) ref::scene_camera_apply(primary, *r);
    }
    auto global = ref::scene_motion_of(*sums, history, primary);
    const int cols = (w + side - 1) / side, rows = (h + side - 1) / side;
    std::vector<std::uint8_t> visible(cols * rows, 0), stable(cols * rows, 0), planned(cols * rows, 0),
        classes(cols * rows, 0), primary_initial(cols * rows, 0), primary_after(cols * rows, 0),
        coarse(2040, 0);
    if (argc == 5) {
      std::ifstream f(std::filesystem::path(argv[4]) / std::format("{:03}.mask", pair), std::ios::binary);
      f.read(reinterpret_cast<char*>(coarse.data()), 2040);
      if (!f) return 5;
    }
    std::vector<double> residuals;
    bool continuous = available && !previous.empty() &&
                      ref::scene_camera_gap(last, model, w, h) <= scene::kFitBoundLow * h / 720.;
    if (available && !global.cut_likely && !global.fade) {
      auto checked = ref::scene_camera_check(a, b, model, side);
      if (!checked) return 4;
      const double scale = .5 * std::max(w, h), aa = 1 + last[1] / scale, bb = last[2] / scale,
                   dd = last[4] / scale, ee = 1 + last[5] / scale;
      const double ox = last[0] - (last[1] * w + last[2] * h) * .5 / scale,
                   oy = last[3] - (last[4] * w + last[5] * h) * .5 / scale, det = aa * ee - bb * dd;
      for (int row = 0; row < rows; ++row)
        for (int col = 0; col < cols; ++col) {
          auto i = row * cols + col;
          const auto& c = checked->tiles[i];
          int pixels = 0;
          float texture = 0;
          for (int y = row * side; y < std::min(h, (row + 1) * side); ++y)
            for (int x = col * side; x < std::min(w, (col + 1) * side); ++x) {
              ++pixels;
              if (x + 1 < w) texture += std::abs(int(a.at(x + 1, y)) - int(a.at(x, y)));
              if (y + 1 < h) texture += std::abs(int(a.at(x, y + 1)) - int(a.at(x, y)));
            }
          const bool measured = c.pixels >= scene::kCheckCover * side * side;
          const bool resolved = c.l1 >= scene::kCheckFloor * c.pixels;
          const bool stationary = measured && c.moving < scene::kMovingShare &&
                                  (!resolved || std::hypot(c.sx, c.sy) < scene::kShiftMoving * h / 720.);
          const bool inherited = argc == 5 && coarse[(row * side / 16) * 60 + col * side / 16] && stationary;
          const bool strong = texture >= scene::kFitTexture * pixels && resolved && stationary;
          if (!strong && !inherited) continue;
          visible[i] = 1;
          if (inherited) {
            stable[i] = 1;
            if (resolved) residuals.push_back(std::hypot(c.sx, c.sy));
            continue;
          }
          if (!continuous) continue;
          const double x = .5 * (col * side + std::min(w, (col + 1) * side)),
                       y = .5 * (row * side + std::min(h, (row + 1) * side));
          double px = (ee * (x - ox) - bb * (y - oy)) / det, py = (-dd * (x - ox) + aa * (y - oy)) / det;
          if (px >= 0 && py >= 0 && px < w && py < h &&
              previous[static_cast<int>(py) / side * cols + static_cast<int>(px) / side]) {
            stable[i] = 1;
            residuals.push_back(std::hypot(c.sx, c.sy));
          }
        }
    }
    SceneMotion fine = global;
    fine.cols = cols;
    fine.rows = rows;
    fine.tile_px = side * 2;
    fine.tiles.resize(cols * rows);
    fine.roundtrip.reset();
    fine.roundtrip_photo_edge_a.clear();
    for (int row = 0; row < rows; ++row)
      for (int col = 0; col < cols; ++col) {
        auto i = row * cols + col;
        fine.tiles[i] = global.at(col * side / 16, row * side / 16);
        classes[i] = static_cast<std::uint8_t>(fine.tiles[i].kind);
      }
    int support = std::count(stable.begin(), stable.end(), std::uint8_t{1});
    int minimum = std::max(scene::kFitMinTiles, int(std::ceil(scene::kFitMinShare * stable.size())));
    float residual = -1;
    bool published = support >= minimum;
    if (published) {
      ref::SceneCamera camera;
      camera.fit = true;
      camera.refined = true;
      camera.model = model;
      auto work = ref::scene_camera_work(camera, w, h, 2);
      residual = 2 * ref::scene_fit::median_of(residuals);
      fine.secondary_decor = SceneDecorPlane{.camera = work.camera, .residual = residual, .decor = stable};
    }
    bool borrowed = false;
    auto initial = kirari::app::play::plan_layers(fine, w * 2, h * 2);
    if (initial) primary_initial = initial->decor;
    auto planes = kirari::app::play::plan_layer_planes(fine, std::nullopt, w * 2, h * 2, borrowed);
    if (planes.secondary) planned = planes.secondary->decor;
    if (planes.primary) primary_after = planes.primary->decor;
    std::cout << pair << '\t' << published << '\t' << support << '\t' << residual << '\t'
              << std::count(planned.begin(), planned.end(), std::uint8_t{1}) << '\t'
              << (planes.primary ? std::count(planes.primary->decor.begin(), planes.primary->decor.end(),
                                              std::uint8_t{1})
                                 : 0);
    for (auto v : model) std::cout << '\t' << v;
    std::cout << '\n';
    std::ofstream file(outdir / std::format("{:03}.mask", pair), std::ios::binary);
    for (const auto* m : {&stable, &classes, &planned, &primary_initial, &primary_after})
      file.write(reinterpret_cast<const char*>(m->data()), m->size());
    previous = available ? std::move(visible) : std::vector<std::uint8_t>{};
    last = model;
    ++pair;
  }
}
