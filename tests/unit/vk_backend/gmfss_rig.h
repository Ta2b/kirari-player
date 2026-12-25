// The tensors that GMFSS's pair gives and that its fusion takes, by name (nets/gmfss/pair_engine.h), for the
// tests and the benches of its graphs in pieces.
#pragma once

#include <cstdint>
#include <string>

#include "gpu/tensor.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::vk::test {

// "source1_3" is at a quarter of the fusion's size: level 2.
inline int gmfss_level_of(const std::string& name) {
  return name.ends_with("_2") ? 1 : name.ends_with("_3") ? 2 : 0;
}

// Stored by pixel, as the features of both networks are; the halved images and the motions are in planes.
inline bool gmfss_features(const std::string& name) {
  return name.starts_with("feature") || name.starts_with("source");
}

// For a fusion of height × width.
inline Shape gmfss_shape_of(const std::string& name, int height, int width) {
  const int level = gmfss_level_of(name);
  const std::int64_t planes = name.starts_with("feature")  ? kernels::kGmfssFeaturePlanes
                              : name.starts_with("source") ? kernels::gmfss_warped_channels(level + 1)
                              : name.starts_with("motion") ? kernels::kGmfssMotionChannels
                                                           : kernels::kGmfssImagePlanes;
  return {.dims = {1, planes, height >> level, width >> level}};
}

}  // namespace kirari::gpu::vk::test
