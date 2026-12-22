// Minimal reading of an ONNX: the external weight locations at the protobuf format level, and the graph
// summary (its inputs, read by lower's decoder), where the splits and the derived files read their names,
// types and dimensions.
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
  Undefined = 0,
  Float = 1,
  Uint8 = 2,
  Int8 = 3,
  Float16 = 10,
};

struct OnnxInput {
  std::string name;
  std::int32_t elem_type = 0;      // OnnxType, or another ONNX code
  std::vector<std::int64_t> dims;  // -1: symbolic or absent dimension
};

struct OnnxSummary {
  std::vector<OnnxInput> inputs;  // graph inputs, initializers excluded
};

// Locations of all the external weights (nested graphs, sparse tensors and functions included), deduplicated.
// Malformed metadata is refused.
std::expected<std::vector<std::string>, Refusal> onnx_external_locations(std::span<const std::byte> model);

// The graph inputs. Refused: ModelUnreadable, FormatUnsupported (what lower's decoder refuses, external
// weights aside) and the refusals of onnx_external_locations.
std::expected<OnnxSummary, Refusal> scan_onnx(std::span<const std::byte> model);

// A refusal of lower's decoder in this module's codes: unreadable bytes are ModelUnreadable; external
// weights, sparse initializers or a type outside the subset are FormatUnsupported.
Refusal decoder_refusal(Refusal refusal);

// The fingerprint (SHA-256 of the type, the dimensions and the bytes) of each initializer of this name in the
// main graph. An absent name is not there. Used to know whether two names carry the same weights.
std::expected<std::map<std::string, std::string, std::less<>>, Refusal> initializer_digests(
    std::span<const std::byte> model, const std::set<std::string, std::less<>>& names);

// A weight location stays under the model's folder: relative, without "..", without "\" or ":".
bool is_safe_location(const std::string& location);
// A piece name read in a manifest: a bare file name that no system reads differently (neither folder, nor ":"
// of a drive or of an NTFS stream, nor a Windows reserved name).
bool is_piece_file_name(std::string_view name);

}  // namespace kirari::onnx
