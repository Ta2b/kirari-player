// GMFSS Fortuna Union's fusion cut for the Vulkan backend (docs/interpolation.md): its IFNet and its GridNet,
// two small models that the generic engine builds. What comes between them, the splats of both sides, is
// written by our kernels where the GridNet reads it (kernels/glsl/gmfss_index.glsl), instead of being an
// input of the graph that it slices and joins again.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "core/types.h"
#include "onnx/gmfss_fused.h"
#include "onnx/gmfss_pieces.h"
#include "onnx/onnx_split.h"

namespace kirari::onnx {

// Of a height × width fusion:
// - Middle: the halved images and the instant → the IFNet's image, at that size;
// - Grid: x0 (the image of the first side pushed to the instant, the IFNet's, that of the second side), then
//   x1 to x3 (the features of both sides pushed to the instant, a level each) → the image, at twice this
//   size.
enum class GmfssFusionPiece : std::uint8_t { Middle, Grid };
inline constexpr std::size_t kGmfssFusionPieces = 2;
std::string_view piece_name(GmfssFusionPiece piece);  // "middle", "grid"

// The tensors that change name from one export to the next.
struct GmfssFusionTensors {
  std::string middle;
  std::array<std::string, kGmfssGridInputs> grid;
};
// Refused: those of gmfss_ifnet_tensor and of gmfss_grid_inputs.
std::expected<GmfssFusionTensors, Refusal> gmfss_fusion_tensors(std::span<const std::byte> fusion);

// The inputs and the outputs of a piece in the fusion, FP16, with their shapes: the contract of the cut, of
// the build and of the engine.
SplitPiece gmfss_piece(GmfssFusionPiece piece, const GmfssFusionTensors& names, int height, int width);

inline constexpr GmfssCut kGmfssFusionCut{.title = "GMFSS fusion in pieces",
                                          .header = "kirari-gmfss-fusion",
                                          .extension = ".gmfssgrid",
                                          .derivation = "grid1",
                                          .pieces = kGmfssFusionPieces};

// Both pieces and the manifest of the fusion `fusion` (derive_gmfss_cut). Refused besides: those of
// gmfss_fusion_tensors.
std::expected<std::filesystem::path, Refusal> derive_gmfss_fusion_pieces(const std::filesystem::path& fusion,
                                                                         int height, int width);

}  // namespace kirari::onnx
