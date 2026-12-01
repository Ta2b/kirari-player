// Rejeu CPU de l'API secondaire exacte, sur les tâches NVOF w h a.y b.y flux.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>

#include "app/play/layer_plan.h"
#include "kernels/ref/scene_camera.h"
#include "kernels/ref/scene_flow.h"
#include "kernels/ref/scene_secondary.h"
using namespace kirari::kernels;
namespace {
bool load(const std::string& name, void* p, std::size_t n) {
  std::ifstream f(name, std::ios::binary);
  f.read(static_cast<char*>(p), static_cast<std::streamsize>(n));
  return f.gcount() == static_cast<std::streamsize>(n);
}
struct Roi {
  int x0, y0, x1, y1;
};
constexpr std::array<Roi, 3> kRois{{{40, 425, 360, 500}, {40, 135, 340, 295}, {390, 50, 650, 520}}};
}  // namespace
int main(int argc, char** argv) {
  const std::filesystem::path mask_dir = argc == 2 ? argv[1] : "";
  if (!mask_dir.empty()) std::filesystem::create_directories(mask_dir);
  ref::SceneSecondaryHistory proof;
  ref::SceneHistory global_history;
  std::cout << "pair\tcandidate\tpublished\tsupport\tresidual\tfence_n\tfence_safe\tscore_n\tscore_"
               "safe\tactor_n\tactor_safe\tm0\tm1\tm2\tm3\tm4\tm5\tcut\tfade\ton_drawing\ton_"
               "effect\tp0\tp1\tp2\tp3\tp4\tp5\tprimary_residual\tprimary_skip\tprimary_tiles\tsecondary_"
               "tiles\tprimary_after\teffect_after\tgap50\tgap95\tgapmax\n";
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
    const auto tiles = ref::scene_tile_sums(a, b, flow, cost, 2);
    if (!tiles) return 4;
    const auto& t = *tiles;
    auto primary = ref::scene_camera_of(t);
    const auto request = ref::scene_camera_request(primary);
    if (request) {
      const auto refined = ref::scene_camera_refine(a, b, *request);
      if (refined) ref::scene_camera_apply(primary, *refined);
    }
    auto global = ref::scene_motion_of(t, global_history, primary);
    const auto candidate = ref::scene_secondary_request(t, primary, global, proof);
    std::optional<SceneDecorPlane> plane;
    if (candidate) {
      const auto own = ref::scene_camera_refine(a, b, candidate->request);
      if (own)
        plane = ref::scene_secondary_verify(t, *candidate, *own, proof);
      else
        proof.clear();
    }
    const auto planned_primary = kirari::app::play::plan_layers(global, w * 2, h * 2);
    global.secondary_decor = plane;
    bool borrowed = false;
    const auto planes = kirari::app::play::plan_layer_planes(global, std::nullopt, w * 2, h * 2, borrowed);
    const auto count = [](const auto& values) {
      return std::count(values.begin(), values.end(), std::uint8_t{1});
    };
    int effect_after = 0;
    if (planes.secondary)
      for (std::size_t i = 0; i < t.tiles.size(); ++i)
        effect_after += planes.secondary->decor[i] && global.tiles[i].kind == SceneClass::Effect;
    std::vector<double> gaps;
    if (plane)
      for (std::size_t i = 0; i < t.tiles.size(); ++i)
        if (plane->decor[i]) {
          const double x = (static_cast<int>(i) % t.cols) * 16 + 8,
                       y = (static_cast<int>(i) / t.cols) * 16 + 8;
          const double rx = (x - w * .5) / (w * .5), ry = (y - h * .5) / (w * .5);
          const auto& a = primary.model;
          const auto& b = proof.camera.model;
          gaps.push_back(2 * std::hypot(a[0] - b[0] + (a[1] - b[1]) * rx + (a[2] - b[2]) * ry,
                                        a[3] - b[3] + (a[4] - b[4]) * rx + (a[5] - b[5]) * ry));
        }
    std::sort(gaps.begin(), gaps.end());
    const auto quantile = [&](double q) {
      return gaps.empty() ? -1. : gaps[static_cast<std::size_t>(q * (gaps.size() - 1))];
    };
    int support = 0;
    if (plane)
      for (auto x : plane->decor) support += x != 0;
    std::cout << pair++ << '\t' << static_cast<bool>(candidate) << '\t' << static_cast<bool>(plane) << '\t'
              << support << '\t' << (plane ? plane->residual : -1.F);
    for (const auto roi : kRois) {
      int count = 0, safe = 0;
      for (int row = 0; row < t.rows; ++row)
        for (int col = 0; col < t.cols; ++col) {
          const int x = col * 16 + 8, y = row * 16 + 8;
          if (x < roi.x0 || x >= roi.x1 || y < roi.y0 || y >= roi.y1) continue;
          ++count;
          if (plane) safe += plane->decor[row * t.cols + col] != 0;
        }
      std::cout << '\t' << count << '\t' << safe;
    }
    for (auto x : proof.camera.model) std::cout << '\t' << x;
    int drawing = 0, effect = 0;
    if (plane)
      for (std::size_t i = 0; i < plane->decor.size(); ++i)
        if (plane->decor[i]) {
          drawing += global.tiles[i].kind == SceneClass::Drawing;
          effect += global.tiles[i].kind == SceneClass::Effect;
        }
    std::cout << '\t' << global.cut_likely << '\t' << global.fade << '\t' << drawing << '\t' << effect;
    for (auto x : primary.model) std::cout << '\t' << x;
    std::cout << '\t' << global.residual << '\t'
              << (planned_primary ? 0 : static_cast<int>(planned_primary.error()) + 1) << '\t'
              << (planned_primary ? count(planned_primary->decor) : 0) << '\t'
              << (planes.secondary ? count(planes.secondary->decor) : 0) << '\t'
              << (planes.primary ? count(planes.primary->decor) : 0) << '\t' << effect_after << '\t'
              << quantile(.5) << '\t' << quantile(.95) << '\t' << quantile(1) << '\n';
    if (!mask_dir.empty()) {
      std::ofstream out(mask_dir / std::format("{:03}.mask", pair - 1), std::ios::binary);
      std::vector<std::uint8_t> mask(t.tiles.size(), 0), kinds(t.tiles.size(), 0);
      if (plane) mask = plane->decor;
      for (std::size_t i = 0; i < kinds.size(); ++i)
        kinds[i] = static_cast<std::uint8_t>(global.tiles[i].kind);
      out.write(reinterpret_cast<const char*>(mask.data()), static_cast<std::streamsize>(mask.size()));
      out.write(reinterpret_cast<const char*>(kinds.data()), static_cast<std::streamsize>(kinds.size()));
      if (planes.secondary)
        mask = planes.secondary->decor;
      else
        std::fill(mask.begin(), mask.end(), 0);
      out.write(reinterpret_cast<const char*>(mask.data()), static_cast<std::streamsize>(mask.size()));
      if (planned_primary)
        mask = planned_primary->decor;
      else
        std::fill(mask.begin(), mask.end(), 0);
      out.write(reinterpret_cast<const char*>(mask.data()), static_cast<std::streamsize>(mask.size()));
      if (planes.primary)
        mask = planes.primary->decor;
      else
        std::fill(mask.begin(), mask.end(), 0);
      out.write(reinterpret_cast<const char*>(mask.data()), static_cast<std::streamsize>(mask.size()));
    }
  }
}
