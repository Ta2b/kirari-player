#include <bit>
#include <iostream>
#include <slang-cpp-prelude.h>

#include "contract.h"
#include "pixel_cpu_generated.cpp"

int main(int argc, char** argv) try {
  static_assert(std::endian::native == std::endian::little && sizeof(half) == 2);
  using namespace kirari::bake::pixel;
  require(argc == (DUAL_OUTPUT ? 4 : 3), "usage : replay_cpu FIXTURE SORTIE [SORTIE_PLANAR]");
  const std::filesystem::path folder(argv[1]);
  const auto p = shape(folder / "params.bin");
  auto stem = load<half>(folder / "stem.f16", p.width * p.height * 64);
  auto weights = load<std::uint32_t>(folder / "weights.u32", kWeights);
  auto bias = load<float>(folder / "bias.f32", 48);
  auto mask = load<std::uint32_t>(folder / "mask.u32", mask_words(p));
#if PIXEL_SINK == 0
  auto result = load<half>(folder / "seed-planar.f16", p.width * p.height * 48);
#elif PIXEL_SINK == 1
  auto result = load<std::uint16_t>(folder / "seed-rgba16.u16", p.surf_width * p.surf_height * 4);
#else
  auto result = load<std::uint32_t>(folder / "seed-rgb10a2.u32", p.surf_width * p.surf_height);
#endif
#if DUAL_OUTPUT
  auto planar = load<half>(folder / "seed-planar.f16", p.width * p.height * 48);
#endif
  Params_0 params{p.width,    p.height,     p.row_begin,   p.row_end,
                  p.use_mask, p.surf_width, p.surf_height, p.dither};
  GlobalParams_0 globals{{stem.data(), stem.size()},
                         {result.data(), result.size()},
                         {weights.data(), weights.size()},
                         {bias.data(), bias.size()},
                         {mask.data(), mask.size()},
#if DUAL_OUTPUT
                         {planar.data(), planar.size()},
#endif
                         &params};
  ComputeVaryingInput launch{};
  launch.endGroupID = {p.width, p.row_end - p.row_begin, 1};
  main_0(&launch, nullptr, &globals);
  save(argv[2], result.data(), result.size() * sizeof(result[0]));
#if DUAL_OUTPUT
  save(argv[3], planar.data(), planar.size() * sizeof(planar[0]));
#endif
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
