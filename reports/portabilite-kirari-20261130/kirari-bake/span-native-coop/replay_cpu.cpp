#include <cstring>
#include <filesystem>
#include <iostream>
#include <slang-cpp-prelude.h>

#include "../span-native-conv/fixture.h"
#include "coop_cpu_generated.cpp"

int main(int argc, char** argv) try {
  using namespace kirari::bake::span::c1;
  static_assert(OUTPUT_TILE == 8 || OUTPUT_TILE == 16);
  static_assert(sizeof(half) == sizeof(std::uint16_t));
  require(argc == 3, "usage : replay_cpu FIXTURE SORTIE");
  auto f = fixture(argv[1]);
  std::vector<half> source(f.source.size()), output(f.seed.size());
  std::memcpy(source.data(), f.source.data(), source.size() * sizeof(half));
  std::memcpy(output.data(), f.seed.data(), output.size() * sizeof(half));
  const auto& p = f.params;
  Params_0 params{p.width, p.height, p.row_begin, p.row_end, p.use_mask};
  GlobalParams_0 globals{{source.data(), source.size()},       {output.data(), output.size()},
                         {f.weights.data(), f.weights.size()}, {f.bias.data(), f.bias.size()},
                         {f.mask.data(), f.mask.size()},       &params};
  ComputeVaryingInput launch{};
  launch.endGroupID = {(p.width + 15) / 16, group_rows(p, f.sizes), 64 / OUTPUT_TILE};
  main_0(&launch, nullptr, &globals);
  save(argv[2], output.data(), output.size() * sizeof(half));
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
