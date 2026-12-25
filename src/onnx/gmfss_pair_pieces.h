// GMFSS Fortuna Union's pair cut for the Vulkan backend (docs/interpolation.md): its convolutions, four small
// models that the generic engine builds. GMFlow's transformer, its matching and all that ties the pieces
// together are redone by our kernels (kernels/glsl/gmflow_*.comp, gmfss_pair_*.comp) with the weights of the
// whole pair. A pair whose structure the readers of the native kernels do not recognize is refused, and
// playback keeps the whole graph.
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

// Of a height × width fusion, the first two for one image: it belongs to two pairs in a row, and what they
// make of it serves both.
// - Encode: an image at twice this size → the FeatureNet's three levels, the halved image, and the latter as
//   GMFlow normalizes it;
// - Backbone: that one → the features of GMFlow's backbone at a quarter and at an eighth;
// - Mask: the flow and the features at a quarter → the 144 logits of the convex upsampling;
// - Metric: the MetricNet, its 14 planes → the metric of each side.
enum class GmfssPiece : std::uint8_t { Encode, Backbone, Mask, Metric };
inline constexpr std::size_t kGmfssPieces = 4;
std::string_view piece_name(GmfssPiece piece);  // "encode", "backbone", "mask", "metric"

// The inputs and the outputs of a piece in the pair, FP16, with their shapes: the contract of the cut, of the
// build and of the engine. Encode and Backbone are cut from what the pair does with its second image, whose
// weights are the first one's. Encode's outputs: feature1_1, source1_2, source1_3, half1, then the normalized
// image.
SplitPiece gmfss_piece(GmfssPiece piece, int height, int width);

inline constexpr GmfssCut kGmfssPairCut{.title = "GMFSS pair in pieces",
                                        .header = "kirari-gmfss-pieces",
                                        .extension = ".gmfsspieces",
                                        .derivation = "pieces2",
                                        .pieces = kGmfssPieces};

// The four pieces and the manifest of the pair `pair` (derive_gmfss_cut). Refused besides: ModelMismatch (a
// structure that the kernels do not redo).
std::expected<std::filesystem::path, Refusal> derive_gmfss_pair_pieces(const std::filesystem::path& pair,
                                                                       int height, int width);

}  // namespace kirari::onnx
