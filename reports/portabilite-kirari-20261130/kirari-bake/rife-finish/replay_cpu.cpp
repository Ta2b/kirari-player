#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

// Un fichier C++ généré par slangc -target cpp. Le point d'entrée calcule
// la même grille sur CPU et remplace les stores SPIR-V par un cast FP16.
#include <slang-cpp-prelude.h>

#include "finish_cpu_generated.cpp"
#include "finish_motion_abi.h"

using kirari::bake::rife::MotionParams;
using XScalar = std::conditional_t<X_F16 != 0, half, float>;
using YScalar = std::conditional_t<Y_F16 != 0, half, float>;
static_assert(sizeof(half) == 2);
static_assert(sizeof(Params_0) == sizeof(MotionParams));

template <class T>
std::vector<T> load(const std::filesystem::path& path, std::uint64_t minimum) {
  const auto size = std::filesystem::file_size(path);
  if (size % sizeof(T) || size / sizeof(T) < minimum)
    throw std::runtime_error("Taille de tampon insuffisante : " + path.string());
  std::vector<T> result(size / sizeof(T));
  std::ifstream input(path, std::ios::binary);
  if (!input.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(size)))
    throw std::runtime_error("Lecture incomplète : " + path.string());
  return result;
}

void save(const std::filesystem::path& path, const std::vector<half>& words) {
  std::ofstream output(path, std::ios::binary);
  if (!output.write(reinterpret_cast<const char*>(words.data()),
                    static_cast<std::streamsize>(words.size() * sizeof(half))))
    throw std::runtime_error("Écriture incomplète : " + path.string());
}

int main(int argc, char** argv) try {
  if (argc != 6) {
    std::cerr << "usage : replay_cpu PARAMS X Y FLOW MASK\n";
    return 2;
  }
  const auto raw = load<MotionParams>(argv[1], 1);
  if (raw.size() != 1) throw std::runtime_error("Bloc Params unique attendu");
  const auto& p = raw.front();
  auto required = kirari::bake::rife::ranges(p);
  if (!required) throw std::runtime_error("Dimensions ou disposition incompatibles");
  auto x = load<XScalar>(argv[2], required->x);
  auto y = load<YScalar>(argv[3], required->y);
  const half canary = half(-123.0F);
  std::vector<half> flow(std::uint64_t{4} * p.flow_cstep, canary);
  std::vector<half> mask(required->mask, canary);
  Params_0 params{p.width,   p.height,  p.x_cstep, p.y_cstep, p.flow_cstep,
                  p.x_pitch, p.y_pitch, p.x_pack,  p.y_pack};
  GlobalParams_0 globals{{x.data(), x.size()},
                         {y.data(), y.size()},
                         {flow.data(), flow.size()},
                         {mask.data(), mask.size()},
                         &params};
  using namespace kirari::bake::rife;
  const auto groups = [](std::uint32_t count, std::uint32_t size) { return 1 + (count - 1) / size; };
  ComputeVaryingInput launch{};
  launch.endGroupID = {groups(p.width, kWorkgroupWidth), groups(p.height, kWorkgroupHeight), 1};
  main_0(&launch, nullptr, &globals);
  save(argv[4], flow);
  save(argv[5], mask);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
