// Cutting an ONNX DistilDRBA (v2 lite, export from tools/drba/export_distil_drba.py converted to FP16) into
// four small models (fused DistilDRBA, kernels/spec/drba_fused.h): the encoder, one image at a time, and one
// model per block, low-resolution convolutions that the backend builds into four engines; all the rest of the
// graph (image reductions, choice of the pair's side, Resize, DepthToSpace, flow, grid, GridSample, Concat,
// blend) is redone by our kernels. The split only applies to a graph whose whole structure is recognized:
// nodes and wiring of the glue, scales of the Resizes, constants of the Muls and Slices, attributes of
// Resize, GridSample and DepthToSpace. Otherwise a refusal says what is missing and playback keeps the whole
// DistilDRBA.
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
#include "kernels/spec/drba_fused.h"

namespace kirari::onnx {

struct DrbaSplit {
  std::string encode_input;                                        // an image reduced by 4: 1 × 3 × H/4 × W/4
  std::string encode_output;                                       // its encoding: 1 × 16 × H/4 × W/4
  std::array<std::string, kernels::kDrbaFusedBlocks> block_input;  // X_k
  std::array<std::string, kernels::kDrbaFusedBlocks> block_output;  // Y_k
  std::int32_t elem_type = 10;                                      // ONNX type of the boundaries: FLOAT16
};

// A glue node the recognition requires, with its exact inputs ("": tensor not checked).
struct DrbaExpectedNode {
  std::string name;
  std::string op;
  std::vector<std::string> inputs;
};
// A required constant: input `input` of node `node` is `values`.
struct DrbaExpectedConstant {
  std::string node;
  std::size_t input = 0;
  std::vector<double> values;
};
struct DrbaExpectedWiring {
  std::vector<DrbaExpectedNode> nodes;
  std::vector<DrbaExpectedConstant> constants;
};
// The glue wiring of the reference graph (the tests build a graph from it).
DrbaExpectedWiring drba_expected_wiring();

// Recognizes the graph. Refused: ModelUnreadable, InputMismatch (inputs that are not "pair01" and "pair12" in
// 1 × 7 × H × W FP16), ModelMismatch (external weights, nested graphs, unknown structure).
std::expected<DrbaSplit, Refusal> analyze_drba(std::span<const std::byte> model);

// "Motion" DistilDRBA: the same graph, which outputs the full-resolution flow (1 × 4, "/Mul_59") and the mask
// after sigmoid (1 × 1, "/Sigmoid") instead of the blended image. The graph's final warp reads the center
// image (flow 0-1, mask weight) and that of the chosen side (flow 2-3), which are always a and b of the pair:
// the warp and blend of kernels/spec/warp.h redo them, on the upscaled images. Refused: ModelUnreadable,
// ModelMismatch (absent tensors: another export).
inline constexpr std::string_view kDrbaFlowTensor = "/Mul_59_output_0";
inline constexpr std::string_view kDrbaMaskTensor = "/Sigmoid_output_0";
std::expected<std::vector<std::byte>, Refusal> with_drba_motion_outputs(std::span<const std::byte> model);

// One of the pieces, an ONNX model with a fixed input shape.
struct DrbaPiece {
  std::string name;  // "encode", "bloc0"…
  std::vector<std::byte> model;
};

// "encode" for 0, "bloc<k-1>" for k ≥ 1.
std::string drba_piece_name(int index);

// The four pieces for a padded size (drba_fused_size_valid). Refused: ShapeInvalid for another size, and
// those of the extraction.
std::expected<std::vector<DrbaPiece>, Refusal> split_drba(std::span<const std::byte> model,
                                                          const DrbaSplit& split, int height, int width);

// What the backend reads to build and load fused DistilDRBA: a small text file (".drbafused") next to the
// four models it names, in order: encoder, blocks 0 to 2.
inline constexpr std::string_view kDrbaFusedExtension = ".drbafused";

struct DrbaFusedManifest {
  int height = 0;
  int width = 0;
  std::vector<std::string> pieces;  // 4 file names, without folder
  // The size of each piece at writing time (see RifeFusedManifest::sizes); empty for an older manifest.
  std::vector<std::uint64_t> sizes;
  // The SHA-256 of each piece at writing time, checked before trusting it; empty for an older manifest, which
  // is then redone.
  std::vector<std::string> digests;
};

std::string format_drba_manifest(const DrbaFusedManifest& manifest);
// Refused: ModelMismatch, FieldOutOfRange (absent or unknown field, or a size the kernels do not accept).
std::expected<DrbaFusedManifest, Refusal> parse_drba_manifest(std::string_view text);
// The manifest of file path, read then parsed. Refused: FileUnreadable, those of parse_drba_manifest.
std::expected<DrbaFusedManifest, Refusal> load_drba_manifest(const std::filesystem::path& path);

// The file of a path: ".drbafused"?
bool is_drba_fused_manifest(const std::filesystem::path& path);

// Version of the derivation: it goes into the file names, so a changed cutting rule produces other files.
// fusion3: the encoder in a batch of 1 (one image), to encode only the new image when the trio follows the
// previous one (Engine::next_pair_follows).
inline constexpr std::string_view kDrbaFusedDerivation = "fusion3";

// The start of the name of each file derived from drba_onnx ("<model>-fusion3-"), followed by the size, the
// model's fingerprint and the piece: the family the player purges (purge_sized_derivatives).
std::string drba_fused_family(const std::filesystem::path& drba_onnx);

// The four pieces of drba_onnx for a padded size and their manifest, written into dir (created if missing)
// under names that carry the derivation's version, the size and the model's fingerprint; what is already
// there is kept (written alongside then renamed: never a half-written file). Returns the manifest's path.
// Refused: ModelUnreadable, those of analyze_drba and split_drba, FileUnwritable.
std::expected<std::filesystem::path, Refusal> derive_drba_fused(const std::filesystem::path& drba_onnx,
                                                                const std::filesystem::path& dir, int height,
                                                                int width);

}  // namespace kirari::onnx
