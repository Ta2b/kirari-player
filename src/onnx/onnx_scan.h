// Minimal reading of an ONNX: the graph summary (its inputs, read by lower's decoder), where the splits and
// the derived files read their names, types and dimensions, and the fingerprints of its weights.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

// ONNX's TensorProto.DataType, for the types that concern us.
enum class OnnxType : std::int32_t {
  Float = 1,
  Float16 = 10,
};

struct OnnxInput {
  std::string name;
  std::int32_t elem_type = 0;      // OnnxType, or another ONNX code
  std::vector<std::int64_t> dims;  // -1: symbolic or absent dimension
};

struct OnnxSummary {
  std::vector<OnnxInput> inputs;  // graph inputs, initializers excluded
  std::vector<std::string> outputs;
};

// The graph's inputs and outputs, without its nodes nor its weights. Refused: ModelUnreadable, ModelMismatch
// (what lower's decoder refuses, external weights aside: whoever decodes the weights refuses them).
std::expected<OnnxSummary, Refusal> scan_onnx(std::span<const std::byte> model);

// A refusal of lower's decoder in this module's codes: unreadable bytes are ModelUnreadable; external
// weights, sparse initializers or a type outside the subset are ModelMismatch.
Refusal decoder_refusal(Refusal refusal);

// The fingerprint (SHA-256 of the type, the dimensions and the bytes) of each initializer of this name in the
// main graph. An absent name is not there. Used to know whether two names carry the same weights.
std::expected<std::map<std::string, std::string, std::less<>>, Refusal> initializer_digests(
    std::span<const std::byte> model, const std::set<std::string, std::less<>>& names);

// A piece name read in a manifest: a bare file name that no system reads differently (neither folder, nor ":"
// of a drive or of an NTFS stream, nor a character or a name that Windows refuses).
bool is_piece_file_name(std::string_view name);

}  // namespace kirari::onnx
