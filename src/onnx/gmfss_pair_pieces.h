// GMFSS Fortuna Union's pair cut for the Vulkan backend (docs/interpolation.md): its convolutions, three
// small models that the generic engine builds. GMFlow's transformer, its matching and all that ties the
// pieces together are redone by our kernels (kernels/glsl/gmflow_*.comp, gmfss_pair_*.comp) with the weights
// of the whole pair. A pair whose structure the readers of the native kernels do not recognize is refused,
// and playback keeps the whole graph.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "onnx/onnx_split.h"

namespace kirari::onnx {

// Of a height × width fusion:
// - Encode: the two images at twice this size → the FeatureNet's three levels of each one, the halved images,
//   and the features of GMFlow's backbone at a quarter and at an eighth;
// - Mask: the flow and the features at a quarter → the 144 logits of the convex upsampling;
// - Metric: the MetricNet, its 14 planes → the metric of each side.
enum class GmfssPiece : std::uint8_t { Encode, Mask, Metric };
inline constexpr std::size_t kGmfssPieces = 3;
std::string_view piece_name(GmfssPiece piece);  // "encode", "mask", "metric"

// The inputs and the outputs of a piece in the pair, FP16, with their shapes: the contract of the cut, of the
// build and of the engine. Encode's outputs: feature0_1, feature1_1, source0_2, source1_2, source0_3,
// source1_3, half0, half1, then the features at a quarter and at an eighth, both images in a batch.
SplitPiece gmfss_piece(GmfssPiece piece, int height, int width);

// The manifest (".gmfsspieces") the backend reads: the fusion's size, then in the manifest's folder the FP16
// pair whose weights the kernels read and the three pieces in the order of GmfssPiece, with their sizes and
// SHA-256 digests.
inline constexpr std::string_view kGmfssPiecesExtension = ".gmfsspieces";

struct GmfssPiecesManifest {
  int height = 0;
  int width = 0;
  std::vector<std::string> pieces;  // the whole pair, then the three pieces
  std::vector<std::uint64_t> sizes;
  std::vector<std::string> digests;
};

std::string format_gmfss_pieces_manifest(const GmfssPiecesManifest& manifest);
// Refused: FieldOutOfRange (absent or unknown field, another version, size not a multiple of 32, another
// number of pieces).
std::expected<GmfssPiecesManifest, Refusal> parse_gmfss_pieces_manifest(std::string_view text);
// The manifest of file path, read then parsed. Refused: FileUnreadable, those of the parsing.
std::expected<GmfssPiecesManifest, Refusal> load_gmfss_pieces_manifest(const std::filesystem::path& path);

bool is_gmfss_pieces_manifest(const std::filesystem::path& path);

// Version of the derivation: it goes into the file names.
inline constexpr std::string_view kGmfssPiecesDerivation = "pieces1";

// The three pieces and the manifest of pair pair (FP16), written next to it: the caller passes the copy
// derived into its derived folder (static_gmfss), never the installed pair. What is already there and intact
// is kept. Returns the manifest's path. Refused: ShapeInvalid (size), ModelUnreadable, ModelMismatch (a
// structure that the kernels do not redo), FileUnwritable.
std::expected<std::filesystem::path, Refusal> derive_gmfss_pieces(const std::filesystem::path& pair,
                                                                  int height, int width);

}  // namespace kirari::onnx
