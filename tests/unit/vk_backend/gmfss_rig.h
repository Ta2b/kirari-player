// The two graphs of each version of GMFSS, and the tensors that its pair gives and that its fusion takes, by
// name (nets/gmfss/pair_engine.h), for the tests and the benches of its graphs in pieces.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>

#include "core/types.h"
#include "gpu/tensor.h"
#include "kernels/spec/gmfss.h"
#include "onnx/gmfss_pair_pieces.h"
#include "onnx/neuflow_pieces.h"

namespace kirari::gpu::vk::test {

struct GmfssGraphs {
  const char* name;
  const char* pair_file;
  const char* fusion_file;
  // The cut of the pair, for a fusion of height × width.
  std::expected<std::filesystem::path, Refusal> (*cut_pair)(const std::filesystem::path& pair, int height,
                                                            int width);

  std::filesystem::path pair() const { return std::filesystem::path(KIRARI_GMFSS_MODEL_DIR) / pair_file; }
  std::filesystem::path fusion() const { return std::filesystem::path(KIRARI_GMFSS_MODEL_DIR) / fusion_file; }
};
inline constexpr std::array kGmfssGraphs{GmfssGraphs{.name = "Fortuna Union",
                                                     .pair_file = "gmfss_fortuna_union_pair.onnx",
                                                     .fusion_file = "gmfss_fortuna_union_fusion.onnx",
                                                     .cut_pair = onnx::derive_gmfss_pair_pieces},
                                         GmfssGraphs{.name = "AnimeRun",
                                                     .pair_file = "gmfss_animerun_pair.onnx",
                                                     .fusion_file = "gmfss_animerun_fusion.onnx",
                                                     .cut_pair = onnx::derive_gmfss_pair_pieces},
                                         GmfssGraphs{.name = "NeuFlow v2",
                                                     .pair_file = "gmfss_neuflow_pair.onnx",
                                                     .fusion_file = "gmfss_neuflow_fusion.onnx",
                                                     .cut_pair = onnx::derive_neuflow_pair_pieces}};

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
