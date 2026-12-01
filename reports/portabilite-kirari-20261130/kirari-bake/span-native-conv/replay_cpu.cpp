#include <cstring>
#include <filesystem>
#include <iostream>
#include <slang-cpp-prelude.h>

#include "fixture.h"
#include "span_cpu_generated.cpp"

int main(int argc, char** argv) try {
  if (argc != 3) throw std::runtime_error("usage : replay_cpu FIXTURE SORTIE");
  const std::filesystem::path folder(argv[1]);
  using namespace kirari::bake::span::c1;
  auto f = fixture(folder);
  static_assert(sizeof(half) == sizeof(std::uint16_t));
  std::vector<half> source(f.source.size()), output(f.seed.size());
  std::memcpy(source.data(), f.source.data(), source.size() * sizeof(half));
  std::memcpy(output.data(), f.seed.data(), output.size() * sizeof(half));
  const auto& p = f.params;
  Params_0 params{p.width, p.height, p.row_begin, p.row_end, p.use_mask};
#ifdef SPAN_GATE
  std::vector<half> skip(f.skip.size());
  std::memcpy(skip.data(), f.skip.data(), skip.size() * sizeof(half));
#endif
  GlobalParams_0 globals{{source.data(), source.size()},
                         {output.data(), output.size()},
                         {f.weights.data(), f.weights.size()},
                         {f.bias.data(), f.bias.size()},
                         {f.mask.data(), f.mask.size()},
#ifdef SPAN_GATE
                         {skip.data(), skip.size()},
                         {f.attention.data(), f.attention.size()},
                         {f.attention_bias.data(), f.attention_bias.size()},
#endif
                         &params};
  ComputeVaryingInput launch{};
  launch.endGroupID = {p.width, group_rows(p, f.sizes), 1};
  main_0(&launch, nullptr, &globals);
  save(argv[2], output.data(), output.size() * sizeof(half));
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
