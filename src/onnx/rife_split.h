// Cutting an ONNX RIFE into six small models (fused RIFE, kernels/spec/rife_fused.h): the encoder and one
// model per block, low-resolution convolutions that the backend builds into six engines; all the rest of the
// graph (DepthToSpace, Resize, flow, grid, GridSample, Concat, blend) is redone by our kernels. The split
// only applies to a graph whose whole structure is recognized: names of the tensors at the boundaries,
// operators, scales of the Resizes, constants of the Muls and Splits, attributes of Resize and GridSample.
// Otherwise a refusal says what is missing and playback keeps the whole RIFE. Today: RIFE 4.25 (5 blocks) and
// 4.22 lite (4 blocks), 11-plane vs-mlrt exports, FP16, converted by tools/rife/convert_rife_fp16.py (the
// Casts around the Resizes and GridSamples do not count: the kernels redo these operations).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::onnx {

struct RifeSplit {
  kernels::RifeFusedPlan plan;
  std::string encode_input;   // 2 × 3 × H × W in the graph; the piece takes it image by image (1 × 3)
  std::string encode_output;  // the encoding, 4 planes per image
  std::array<std::string, kernels::kFusedMaxBlocks> block_input;   // X_k
  std::array<std::string, kernels::kFusedMaxBlocks> block_output;  // Y_k
  std::int32_t elem_type = 10;                                     // ONNX type of the boundaries: FLOAT16
};

// Recognizes the graph. Refused: ModelUnreadable, InputMismatch (input that is not 1 × 11 × H × W in FP16),
// FormatUnsupported (external weights, nested graphs), FieldMissing (unknown structure).
std::expected<RifeSplit, Refusal> analyze_rife(std::span<const std::byte> model);

// One of the pieces, an ONNX model with a fixed input shape.
struct RifePiece {
  std::string name;  // "encode", "bloc0"…
  std::vector<std::byte> model;
};

// "encode" for 0, "bloc<k-1>" for k ≥ 1.
std::string rife_piece_name(int index);

// The 1 + blocks pieces for a padded size (height and width the split accepts: rife_fused_size_valid).
// Refused: ShapeInvalid for another size, and those of the extraction.
std::expected<std::vector<RifePiece>, Refusal> split_rife(std::span<const std::byte> model,
                                                          const RifeSplit& split, int height, int width);

// What the backend reads to build and load fused RIFE: a small text file (".rifefused") next to the six
// models it names. It carries the padded size, the split, what the chain outputs (the image, or the flow and
// the mask of the motion variant) and the files of the pieces, in order: encoder, blocks 0 to N-1.
inline constexpr std::string_view kRifeFusedExtension = ".rifefused";

// Image: the interpolated image, bilinear warp like the graph; ImageCubic: the same, final warp in
// Catmull-Rom (kernels::RifeWarp, optional); Motion: the flow and the mask. The pieces are the same for all
// three, only the manifest differs.
enum class RifeFusedOutput : std::uint8_t { Image, Motion, ImageCubic };
// "image", "motion", "image-cubic": the manifest's field and the end of its name.
std::string_view output_name(RifeFusedOutput output);

struct RifeFusedManifest {
  RifeFusedOutput output = RifeFusedOutput::Image;
  int height = 0;
  int width = 0;
  kernels::RifeFusedPlan plan;
  std::vector<std::string> pieces;  // 1 + blocks file names, without folder
  // The size of each piece at writing time, in the same order: a piece truncated since then shows and is
  // rewritten. Empty for an older manifest; otherwise as many as pieces.
  std::vector<std::uint64_t> sizes;
  // The SHA-256 of each piece at writing time, checked before trusting it; empty for an older manifest, which
  // is then redone.
  std::vector<std::string> digests;
};

std::string format_manifest(const RifeFusedManifest& manifest);
// Refused: FieldMissing, FieldOutOfRange (absent or unknown field, or split/size the kernels do not accept).
std::expected<RifeFusedManifest, Refusal> parse_manifest(std::string_view text);
// The manifest of file path, read then parsed. Refused: FileUnreadable, those of parse_manifest.
std::expected<RifeFusedManifest, Refusal> load_rife_manifest(const std::filesystem::path& path);

// The file of a path: ".rifefused"?
bool is_rife_fused_manifest(const std::filesystem::path& path);

// Version of the derivation: it goes into the file names, so a changed cutting rule produces other files.
// fusion3: the encoder in a batch of 1 (one image), to encode only the new B when the pair follows the
// previous one (Engine::next_pair_follows).
inline constexpr std::string_view kRifeFusedDerivation = "fusion3";

// The start of the name of each file derived from rife_onnx ("<model>-fusion3-"), followed by the size, the
// model's fingerprint and the piece: the family the player purges (purge_sized_derivatives).
std::string rife_fused_family(const std::filesystem::path& rife_onnx);

// The six pieces of rife_onnx for a padded size and their manifest, written into dir (created if missing)
// under names that carry the derivation's version, the size and the model's fingerprint; what is already
// there is kept (written alongside then renamed: never a half-written file). Returns the manifest's path.
// Refused: ModelUnreadable, those of analyze_rife and split_rife, FileUnwritable.
std::expected<std::filesystem::path, Refusal> derive_rife_fused(const std::filesystem::path& rife_onnx,
                                                                const std::filesystem::path& dir, int height,
                                                                int width, RifeFusedOutput output);

}  // namespace kirari::onnx
