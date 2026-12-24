// The initializer digests read the protobuf fields (onnx.proto, ONNX 1.19.1); the graph's inputs and outputs
// come from lower's decoder.
#include "onnx/onnx_scan.h"

#include <algorithm>
#include <set>
#include <string_view>
#include <utility>

#include "core/sha256.h"
#include "core/text.h"
#include "core/utf8.h"
#include "lower/onnx_model.h"
#include "onnx/protobuf_fields.h"

namespace kirari::onnx {
namespace {

using Bytes = std::span<const std::byte>;

// The wire-format reader is that of lower (protobuf_fields.h): a second decoder, here, truncated the field
// number to 32 bits and accepted any tenth varint byte, and two reads of the same file did not agree.
using Field = protobuf::RawField;
using protobuf::malformed;
using Reader = protobuf::Fields;

std::string as_text(Bytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

}  // namespace

Refusal decoder_refusal(Refusal refusal) {
  if (refusal.code == RefusalCode::OnnxMalformed) refusal.code = RefusalCode::ModelUnreadable;
  if (refusal.code == RefusalCode::OnnxExternalData || refusal.code == RefusalCode::OnnxUnsupported)
    refusal.code = RefusalCode::ModelMismatch;
  refusal.detail = "ONNX: " + refusal.detail;
  return refusal;
}

std::expected<OnnxSummary, Refusal> scan_onnx(Bytes model) {
  // By lower's decoder, the only one of the project: what this reads is what the lowering reads.
  auto found = lower::onnx::read_onnx_interface(model);
  if (!found) return std::unexpected(decoder_refusal(std::move(found.error())));
  OnnxSummary summary;
  for (lower::onnx::ValueInfo& input : found->inputs) {
    // A dimension without a value (symbolic, or 0 in some exports) is free.
    for (std::int64_t& dim : input.dims) dim = dim > 0 ? dim : -1;
    summary.inputs.push_back(OnnxInput{
        .name = std::move(input.name), .elem_type = input.elem_type, .dims = std::move(input.dims)});
  }
  for (lower::onnx::ValueInfo& output : found->outputs) summary.outputs.push_back(std::move(output.name));
  return summary;
}

std::expected<std::map<std::string, std::string, std::less<>>, Refusal> initializer_digests(
    Bytes model, const std::set<std::string, std::less<>>& names) {
  std::map<std::string, std::string, std::less<>> digests;
  Reader top(model);
  Field field;
  while (top.next(field)) {
    if (!field.delimited || field.number != 7) continue;
    Reader graph(field.payload);
    Field item;
    while (graph.next(item)) {
      if (!item.delimited || item.number != 5) continue;
      // TensorProto: everything but the name (field 8), put end to end with each field's number.
      std::string name;
      std::string content;
      Reader tensor(item.payload);
      Field part;
      while (tensor.next(part)) {
        if (part.delimited && part.number == 8) {
          name = as_text(part.payload);
          continue;
        }
        content += std::to_string(part.number) + (part.delimited ? ":" : "=");
        if (part.delimited) {
          content += std::to_string(part.payload.size()) + ":";
          content.append(reinterpret_cast<const char*>(part.payload.data()), part.payload.size());
        } else {
          content += std::to_string(part.scalar);
        }
        content += ';';
      }
      if (!tensor.ok()) return malformed("malformed ONNX initializer");
      if (names.contains(name)) digests.insert_or_assign(std::move(name), core::sha256_hex(content));
    }
    if (!graph.ok()) return malformed("malformed ONNX graph");
  }
  if (!top.ok()) return malformed("malformed ONNX");
  return digests;
}

namespace {

// A name Windows reserves for a device (CON, NUL, COM1, COM¹, CONIN$…), with or without an extension,
// whatever the case. The spaces that follow the base go away ("CON .bin" opens CON).
bool reserved_device_name(std::string_view component) {
  const std::size_t dot = component.find('.');
  std::string base(component.substr(0, dot));
  while (!base.empty() && base.back() == ' ') base.pop_back();
  for (char& c : base) c = core::ascii_upper(c);
  if (base == "CON" || base == "PRN" || base == "AUX" || base == "NUL" || base == "CONIN$" ||
      base == "CONOUT$") {
    return true;
  }
  if (!base.starts_with("COM") && !base.starts_with("LPT")) return false;
  const std::string_view digit = std::string_view(base).substr(3);
  // A digit from 1 to 9, or the superscript ¹ ² ³ (U+00B9, U+00B2, U+00B3), which Windows treats the same
  // way.
  if (digit.size() == 1) return digit[0] >= '1' && digit[0] <= '9';
  return digit == "\xC2\xB9" || digit == "\xC2\xB2" || digit == "\xC2\xB3";
}

// A character Windows refuses in a file name.
bool windows_forbidden_char(char c) {
  return static_cast<unsigned char>(c) < 0x20 || std::string_view("<>:\"|?*").contains(c);
}

}  // namespace

bool is_piece_file_name(std::string_view name) {
  // A trailing dot or space goes away under Windows, which also refuses some characters and reserves names
  // for devices. Refused on all systems: the same manifest must be refused everywhere. A name that is not
  // UTF-8 would throw when turned into a path under Windows.
  return !name.empty() && core::is_utf8(name) && name.back() != '.' && name.back() != ' ' &&
         name.find_first_of("/\\") == std::string_view::npos &&
         std::ranges::none_of(name, windows_forbidden_char) && !reserved_device_name(name);
}

}  // namespace kirari::onnx
