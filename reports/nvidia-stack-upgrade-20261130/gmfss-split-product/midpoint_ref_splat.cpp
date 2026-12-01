// Oracle CPU du softsplat. Réutilise la référence testée Kirari, non les noyaux CUDA.
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/ref/gmfss.h"

namespace {
namespace fs = std::filesystem;
using namespace kirari::kernels;
void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
std::vector<PlaneF> read(const fs::path& file, int w, int h, int n) {
  require(fs::file_size(file) == sizeof(float) * static_cast<std::uint64_t>(w) * h * n,
          "taille entrée oracle");
  std::ifstream in(file, std::ios::binary);
  std::vector<PlaneF> result;
  for (int c = 0; c < n; ++c) {
    auto& p = result.emplace_back(w, h);
    in.read(reinterpret_cast<char*>(p.data.data()), static_cast<std::streamsize>(p.area() * sizeof(float)));
    require(bool(in), "lecture oracle");
    for (const auto f : p.data) require(std::isfinite(f), "entrée non finie");
  }
  return result;
}
void write(const fs::path& file, const std::vector<PlaneF>& planes) {
  std::ofstream out(file, std::ios::binary);
  for (const auto& p : planes) {
    for (const auto f : p.data) require(std::isfinite(f), "sortie non finie");
    out.write(reinterpret_cast<const char*>(p.data.data()),
              static_cast<std::streamsize>(p.area() * sizeof(float)));
  }
  require(bool(out), "écriture oracle");
}
}  // namespace
int main(int argc, char** argv) try {
  require(argc == 4, "usage: PAIR_F32 FUSION_F32 t");
  const fs::path input = argv[1], output = argv[2];
  const float t = std::stof(argv[3]);
  require(t > 0.F && t < 1.F && fs::create_directory(output), "destination/instant");
  constexpr int h = 576, w = 960;
  constexpr std::array channels{64, 128, 192};
  for (int side = 0; side < 2; ++side) {
    const auto s = std::to_string(side);
    const float instant = gmfss_side_time(side, t);
    auto half = read(input / ("half" + s + ".f32"), w, h, 3);
    write(output / ("half" + s + ".f32"), half);
    for (int level = 0; level < 3; ++level) {
      const auto l = std::to_string(level + 1);
      const int gx = w >> level, gy = h >> level;
      std::vector<PlaneF> data;
      if (level == 0) data = std::move(half);
      auto features =
          read(input / ((level == 0 ? "feature" : "source") + s + "_" + l + ".f32"), gx, gy, channels[level]);
      for (auto& p : features) data.push_back(std::move(p));
      auto motion = read(input / ("motion" + s + "_" + l + ".f32"), gx, gy, 3);
      ref::SplatMotion model{.planes = {std::move(motion[0]), std::move(motion[1]), std::move(motion[2])}};
      auto result = ref::soft_splat(data, model, instant);
      require(bool(result), "splat refusé");
      write(output / ("warped" + s + "_" + l + ".f32"), *result);
    }
  }
  std::ofstream f(output / "time.f32", std::ios::binary);
  f.write(reinterpret_cast<const char*>(&t), sizeof(t));
  require(bool(f), "instant écrit");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 2;
}
