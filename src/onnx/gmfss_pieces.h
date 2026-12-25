// A graph of GMFSS Fortuna Union cut for the Vulkan backend: the small models left to the generic engine, the
// rest being redone by our kernels, and the manifest that names them. Shared by the pair
// (gmfss_pair_pieces.h) and the fusion (gmfss_fusion_pieces.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "onnx/onnx_split.h"

namespace kirari::onnx {

// What a cut has of its own.
struct GmfssCut {
  std::string_view title;       // in the refusals
  std::string_view header;      // the first word of its manifest
  std::string_view extension;   // of its manifest
  std::string_view derivation;  // its version, in the file names
  std::size_t pieces = 0;
};

// The manifest: the fusion's size, then in the manifest's folder the whole graph in FP16 and its pieces, in
// the order of the cut, with their sizes and SHA-256 digests.
struct GmfssPiecesManifest {
  int height = 0;
  int width = 0;
  std::vector<std::string> pieces;  // the whole graph, then the pieces
  std::vector<std::uint64_t> sizes;
  std::vector<std::string> digests;
};

bool is_manifest_of(const GmfssCut& cut, const std::filesystem::path& path);
std::string format_gmfss_pieces(const GmfssCut& cut, const GmfssPiecesManifest& manifest);
// Refused: FieldOutOfRange (absent or unknown field, another version, size not a multiple of 32, another
// number of pieces).
std::expected<GmfssPiecesManifest, Refusal> parse_gmfss_pieces(const GmfssCut& cut, std::string_view text);
// The manifest of file path, read then parsed. Refused: FileUnreadable, those of the parsing.
std::expected<GmfssPiecesManifest, Refusal> load_gmfss_pieces(const GmfssCut& cut,
                                                              const std::filesystem::path& path);

// The pieces to extract from the bytes of the whole graph, once its structure is recognized.
using GmfssCuts = std::function<std::expected<std::vector<SplitPiece>, Refusal>(std::span<const std::byte>)>;
// The pieces and the manifest of a graph (FP16), written next to it: the caller passes the copy derived into
// its derived folder (static_gmfss), never the installed graph. What is already there and intact is kept.
// Returns the manifest's path. Refused: ShapeInvalid (size), ModelUnreadable, those of cuts, FileUnwritable.
std::expected<std::filesystem::path, Refusal> derive_gmfss_cut(const GmfssCut& cut,
                                                               const std::filesystem::path& graph, int height,
                                                               int width, const GmfssCuts& cuts);

// An FP16 tensor of a piece, of a fixed shape.
SplitTensor half_tensor(std::string name, std::initializer_list<std::int64_t> dims);

}  // namespace kirari::onnx
