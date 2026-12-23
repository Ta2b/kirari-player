// Cutting TemporalFix into small models (fused TemporalFix, kernels/spec/tfix_fused.h): the encoder (one
// image), the three flow blocks and the confidence head (batches of six supports), convolutions that the
// backend builds into five engines; all the rest of the graph (blurs, Resize, grids, GridSample, Concat,
// blend) is redone by our kernels. The split only applies to a graph whose structure is recognized: names of
// the tensors at the boundaries, input Concats, times of the supports, weights of the blurs, constants of the
// blend, attributes of the Resizes and GridSamples (not the Resizes' sizes, which the graph computes at run
// time). Otherwise a refusal says what is missing, and playback keeps the whole graph.
// Today: s1 v1.1, s2 v1 and s3 v1 from pifroggi/vs_temporalfix (FP16 exports, opset 18).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

// The two fused engines: the encoder (one ingested image → its kept buffer) and the window.
enum class TfixRole : std::uint8_t { Encoder, Window };
std::string_view role_name(TfixRole role);  // "encoder", "window"

// The tensors at the boundaries of the pieces.
struct TfixSplit {
  std::string encode_input = "/Reshape_1_output_0";
  std::string encode_output = "/encode/Resize_output_0";
  // The encoder's last convolution, which its Resize upscales ×2: the native kernels stop there.
  std::string encode_last = "/encode/proj/Conv_output_0";
  std::vector<std::string> block_input;   // X0, X1, X2
  std::vector<std::string> block_output;  // the last convolution of each block, before its Resize
  std::string conf_input = "/conf_head/Concat_output_0";
  std::string conf_output = "/conf_head/net/net.2/Conv_output_0";
};

// Recognizes the graph. Refused: ModelUnreadable, ModelMismatch (external weights, nested graphs, unknown
// structure).
std::expected<TfixSplit, Refusal> analyze_tfix(std::span<const std::byte> model);

struct TfixPiece {
  std::string name;  // "encode", "bloc0", "bloc1", "bloc2", "conf"
  std::vector<std::byte> model;
};

// The pieces of a role for a height × width network (tfix_size_valid): the encoder alone, or the three blocks
// and the head. Refused: ShapeInvalid for another size, and those of the extraction.
std::expected<std::vector<TfixPiece>, Refusal> split_tfix(std::span<const std::byte> model,
                                                          const TfixSplit& split, TfixRole role, int height,
                                                          int width);

// The manifest (".tfixfused") the backend reads to build and load a fused engine: the role, the network's
// size, half size and the files of the pieces, in split_tfix order.
inline constexpr std::string_view kTfixFusedExtension = ".tfixfused";

struct TfixFusedManifest {
  TfixRole role = TfixRole::Window;
  int height = 0;  // the network
  int width = 0;
  bool half = false;
  std::vector<std::string> pieces;
  std::vector<std::uint64_t> sizes;
  std::vector<std::string> digests;
};

// The pieces of a role: 1 (encoder) or 4 (window).
std::size_t tfix_piece_count(TfixRole role);

std::string format_tfix_manifest(const TfixFusedManifest& manifest);
// Refused: FieldOutOfRange (absent or unknown field, size the kernels do not accept, number of pieces).
std::expected<TfixFusedManifest, Refusal> parse_tfix_manifest(std::string_view text);
// The manifest of file path, read then parsed. Refused: FileUnreadable, those of parse_tfix_manifest.
std::expected<TfixFusedManifest, Refusal> load_tfix_manifest(const std::filesystem::path& path);

bool is_tfix_fused_manifest(const std::filesystem::path& path);

// Version of the derivation: it goes into the file names.
inline constexpr std::string_view kTfixFusedDerivation = "fusion1";

// The start of the name of each file derived for a role ("<model>-fusion1-window-half-"), followed by the
// size, the model's fingerprint and the piece: the family the player purges (purge_sized_derivatives).
std::string tfix_fused_family(const std::filesystem::path& onnx, TfixRole role, bool half);

// The pieces of a role and their manifest, written into dir under names that carry the derivation, the role,
// the size, half size and the model's fingerprint; what is already there and stays intact is kept. Returns
// the manifest's path. Refused: ModelUnreadable, those of analyze_tfix and split_tfix, FileUnwritable.
std::expected<std::filesystem::path, Refusal> derive_tfix_fused(const std::filesystem::path& onnx,
                                                                const std::filesystem::path& dir,
                                                                TfixRole role, int height, int width,
                                                                bool half);

}  // namespace kirari::onnx
