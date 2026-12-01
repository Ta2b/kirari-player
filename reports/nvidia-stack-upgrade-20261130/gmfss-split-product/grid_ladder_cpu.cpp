#include <array>
#include <iostream>

#include "gpu/cuda/backend/fused_keys.h"
#include "gpu/cuda/backend/gmfss_split_grid115.h"

int main() {
  namespace c = kirari::gpu::cuda;
  const std::array tags{c::kGmfssSplitGridTag, c::kGmfssSplitGridMixedTag,
                        std::string_view("ifnet115-nonconv-f32-grid-fixe-v1-")};
  for (const auto tag : tags) {
    c::GmfssFusedKey key{
        .height = 576,
        .width = 960,
        .engines = {std::string(tag) + "f7243a3ab34b17c7dc3789df97e61a7d0c70cb8f019266b56d9e28017f8e5b8e",
                    "aji-v3-95f1234617d66a1a88910743dd0601ad81fcc9eb6b1db1d04f372de335ad29df.engine"}};
    const auto got = c::gmfss_fused_artifact_key_parse(c::gmfss_fused_artifact_key(key));
    if (!got || got->height != key.height || got->width != key.width || got->engines != key.engines) return 1;
    for (const auto other : tags)
      if (other != tag && std::string_view(key.engines[0]).starts_with(other)) return 2;
  }
  if (c::gmfss_split_grid_name(c::GmfssSplitGridMode::Combo14) != "combo14" ||
      c::gmfss_split_grid_name(c::GmfssSplitGridMode::Mixed) != "mixte" ||
      c::gmfss_split_grid_name(c::GmfssSplitGridMode::Fixed) != "fixe FP32")
    return 3;
  std::cout << "Trois identités d'artefact distinctes, plan IFNet commun\n";
}
