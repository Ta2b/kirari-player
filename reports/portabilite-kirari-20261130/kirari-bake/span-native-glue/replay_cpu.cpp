#include <filesystem>
#include <fstream>
#include <iostream>
#include <slang-cpp-prelude.h>
#include <stdexcept>
#include <vector>

#include "gate_cat_abi.h"
#include "span_gate_cpu_generated.cpp"

using namespace kirari::bake::span;
static_assert(sizeof(half) == 2 && sizeof(GateCatParams) == sizeof(Params_0));

template <class T>
std::vector<T> load(const std::filesystem::path& path, std::uint64_t entries) {
  const auto expected = entries * sizeof(T);
  if (std::filesystem::file_size(path) != expected)
    throw std::runtime_error("Taille de tampon inattendue : " + path.string());
  std::vector<T> result(entries);
  std::ifstream input(path, std::ios::binary);
  if (!input.read(reinterpret_cast<char*>(result.data()), static_cast<std::streamsize>(expected)))
    throw std::runtime_error("Lecture incomplète : " + path.string());
  return result;
}

int main(int argc, char** argv) try {
  if (argc != 3) {
    std::cerr << "usage : replay_cpu FIXTURE SORTIE.f16\n";
    return 2;
  }
  const std::filesystem::path folder(argv[1]);
  const auto p = load<GateCatParams>(folder / "params.bin", 1).front();
  const auto sizes = ranges(p);
  if (!sizes) throw std::runtime_error("Dimensions ou bande incompatibles");
  auto c2 = load<half>(folder / "c2.f16", sizes->image_elements);
  auto skip = load<half>(folder / "skip.f16", sizes->image_elements);
  auto stem = load<half>(folder / "stem.f16", sizes->image_elements);
  auto first = load<half>(folder / "first_gate.f16", sizes->image_elements);
  auto relu = load<half>(folder / "last_relu.f16", sizes->image_elements);
  auto weights = load<half>(folder / "weights.f16", kWeightElements);
  auto bias = load<float>(folder / "bias.f32", kBiasElements);
  auto mask = load<std::uint32_t>(folder / "mask.u32", sizes->mask_words);
  Params_0 params{p.width, p.height, p.row_begin, p.row_end, p.use_mask};
  GlobalParams_0 globals{
      {c2.data(), c2.size()},       {skip.data(), skip.size()}, {stem.data(), stem.size()},
      {first.data(), first.size()}, {relu.data(), relu.size()}, {weights.data(), weights.size()},
      {bias.data(), bias.size()},   {mask.data(), mask.size()}, &params};
  ComputeVaryingInput launch{};
  launch.endGroupID = {p.width, sizes->group_rows, 1};
  main_0(&launch, nullptr, &globals);
  std::ofstream output(argv[2], std::ios::binary);
  if (!output.write(reinterpret_cast<const char*>(stem.data()),
                    static_cast<std::streamsize>(stem.size() * sizeof(half))))
    throw std::runtime_error("Écriture incomplète");
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
