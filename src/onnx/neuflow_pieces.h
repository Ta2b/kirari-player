// GMFSS's pair with NeuFlow v2 cut for the Vulkan backend (docs/interpolation.md), as gmfss_pair_pieces.h
// cuts the one with GMFlow: small models that the generic engine builds, and between them our kernels
// (kernels/glsl/neuflow_*.comp). What is left to these is what the graph writes at an eighth of the images
// with the correlations of each cell with every other, 266 MB at 1080p, and the upsampling of the flow.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <string_view>

#include "core/types.h"
#include "onnx/gmfss_pieces.h"
#include "onnx/onnx_split.h"

namespace kirari::onnx {

// Of a height × width fusion; a cell is 8 × 8 of its pixels.
// - Encode, for one image: at twice this size → the FeatureNet's three levels, then the halved image;
// - Backbone, for one image: the halved one → its features at a sixteenth, with the place of each cell, at an
//   eighth, and those of the upsampling;
// - Coarse, for both images: the first two → the flow of each cell (FP32, in cells) after the attention and
//   the refinement at a sixteenth, then the features to correlate and the context;
// - Refine: what an iteration at an eighth reads → the correction of the flow, then the next state;
// - Mask: the flow and the features of the upsampling → nine logits for each pixel of a cell;
// - Metric: the MetricNet, its 14 planes → the metric of each side.
enum class NeuflowPiece : std::uint8_t { Encode, Backbone, Coarse, Refine, Mask, Metric };
inline constexpr std::size_t kNeuflowPieces = 6;
std::string_view piece_name(NeuflowPiece piece);

// What an iteration reads, by channel: the correlations (81), the context (64), the state (64), the flow (2)
// and the radius of the correlations.
inline constexpr int kNeuflowRefineInputs = 81 + 64 + 64 + 2 + 1;

// The inputs and the outputs of a piece in the pair, with their types and shapes: the contract of the cut, of
// the build and of the engine. Encode is cut from what the pair does with its second image.
SplitPiece neuflow_piece(NeuflowPiece piece, int height, int width);

inline constexpr GmfssCut kNeuflowPairCut{.title = "GMFSS pair with NeuFlow in pieces",
                                          .header = "kirari-neuflow-pieces",
                                          .extension = ".neuflowpieces",
                                          .derivation = "neuflow1",
                                          .pieces = kNeuflowPieces};

// The six pieces and the manifest of the pair `pair` (derive_gmfss_cut). Refused besides: ModelMismatch (a
// pair without NeuFlow, or a structure that the kernels do not redo).
std::expected<std::filesystem::path, Refusal> derive_neuflow_pair_pieces(const std::filesystem::path& pair,
                                                                         int height, int width);

}  // namespace kirari::onnx
