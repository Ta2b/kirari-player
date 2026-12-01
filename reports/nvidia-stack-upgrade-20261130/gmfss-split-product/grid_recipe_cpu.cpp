#include <iostream>

#include "gpu/cuda/backend/fused_keys.h"
#include "gpu/cuda/backend/gmfss_mix.h"
#include "gpu/cuda/backend/gmfss_split_grid115.h"
#include "prepare/sha256.h"

int main() {
  namespace c = kirari::gpu::cuda;
  if (kirari::prepare::sha256_hex(c::kGmfssSplitGridHints) != c::kGmfssSplitGridHintsSha) return 1;
  const auto hints = c::gmfss_mix::parse_conv_hints(c::kGmfssSplitGridHints);
  if (!hints || hints->size() != 66 || c::gmfss_mix::conv_hints_text(*hints) != c::kGmfssSplitGridHints)
    return 2;
  const c::GmfssFusedKey key{
      .height = 576,
      .width = 960,
      .engines = {std::string(c::kGmfssSplitGridTag) +
                      "f7243a3ab34b17c7dc3789df97e61a7d0c70cb8f019266b56d9e28017f8e5b8e",
                  "aji-v3-95f1234617d66a1a88910743dd0601ad81fcc9eb6b1db1d04f372de335ad29df.engine"}};
  auto round = c::gmfss_fused_artifact_key_parse(c::gmfss_fused_artifact_key(key));
  if (!round || round->height != key.height || round->width != key.width || round->engines != key.engines)
    return 3;
  std::cout << "66 formes versionnées exactes, clé combo14 distincte relue\n";
}
