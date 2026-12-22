// The external weight locations and the initializer digests read the protobuf fields (onnx.proto,
// ONNX 1.19.1); only declared messages are descended into: the raw bytes of a tensor are never read as
// protobuf. The graph inputs come from lower's decoder.
#include "onnx/onnx_scan.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <optional>
#include <set>
#include <string_view>
#include <utility>

#include "core/sha256.h"
#include "core/text.h"
#include "core/utf8.h"
#include "core/utf8_path.h"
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

enum class Kind : std::uint8_t { Model, Graph, Node, Attribute, Tensor, Sparse, Function, Training };

// The type of the message contained in field number of a message of kind kind, if it contains one.
std::optional<Kind> child_kind(Kind kind, std::uint32_t number) {
  switch (kind) {
    case Kind::Model:
      if (number == 7) return Kind::Graph;
      if (number == 20) return Kind::Training;
      if (number == 25) return Kind::Function;
      return std::nullopt;
    case Kind::Graph:
      if (number == 1) return Kind::Node;
      if (number == 5) return Kind::Tensor;
      if (number == 15) return Kind::Sparse;
      return std::nullopt;
    case Kind::Node:
      return number == 5 ? std::optional(Kind::Attribute) : std::nullopt;
    case Kind::Attribute:
      if (number == 5 || number == 10) return Kind::Tensor;
      if (number == 6 || number == 11) return Kind::Graph;
      if (number == 22 || number == 23) return Kind::Sparse;
      return std::nullopt;
    case Kind::Sparse:
      return number == 1 || number == 2 ? std::optional(Kind::Tensor) : std::nullopt;
    case Kind::Function:
      if (number == 7) return Kind::Node;
      if (number == 11) return Kind::Attribute;
      return std::nullopt;
    case Kind::Training:
      return number == 1 || number == 2 ? std::optional(Kind::Graph) : std::nullopt;
    case Kind::Tensor:
      return std::nullopt;
  }
  return std::nullopt;
}

class LocationWalker {
 public:
  std::expected<void, Refusal> walk(Bytes data, Kind kind, unsigned depth) {
    if (depth > 64) return malformed("ONNX metadata nested beyond 64 levels");
    Reader reader(data);
    Field field;
    bool external = false;
    bool metadata = false;
    bool graph = false;
    std::string location;
    while (reader.next(field)) {
      if (kind == Kind::Tensor && field.number == 14) external = field.scalar == 1;  // data_location
      if (!field.delimited) continue;
      if (kind == Kind::Tensor && field.number == 13) {  // external_data
        metadata = true;
        auto entry = read_entry(field.payload);
        if (!entry) return std::unexpected(entry.error());
        if (entry->first == "location") {
          if (!location.empty() && location != entry->second)
            return malformed("contradictory weight locations");
          location = entry->second;
        }
        continue;
      }
      const auto child = child_kind(kind, field.number);
      if (!child) continue;
      if (kind == Kind::Model && *child == Kind::Graph) graph = true;
      if (auto ok = walk(field.payload, *child, depth + 1); !ok) return ok;
    }
    if (!reader.ok()) return malformed("malformed ONNX weight metadata");
    if (kind == Kind::Model && !graph) return malformed("ONNX graph missing");
    if (kind == Kind::Tensor && (external || metadata)) {
      // The location must stay under the model's folder (is_safe_location), refused here so that no reader
      // of external weights can follow one outside it.
      if (location.find('\0') != std::string::npos || !is_safe_location(location)) {
        return malformed("weight location missing, invalid or outside the model's folder");
      }
      found_.insert(location);
    }
    return {};
  }

  std::vector<std::string> locations() const { return {found_.begin(), found_.end()}; }

 private:
  // StringStringEntryProto: key = 1, value = 2.
  static std::expected<std::pair<std::string, std::string>, Refusal> read_entry(Bytes data) {
    Reader reader(data);
    Field field;
    std::pair<std::string, std::string> entry;
    while (reader.next(field)) {
      if (field.delimited && field.number == 1) entry.first = as_text(field.payload);
      if (field.delimited && field.number == 2) entry.second = as_text(field.payload);
    }
    if (!reader.ok()) return malformed("malformed ONNX external_data");
    return entry;
  }

  std::set<std::string> found_;
};

}  // namespace

std::expected<std::vector<std::string>, Refusal> onnx_external_locations(Bytes model) {
  if (model.empty()) return malformed("empty ONNX");
  LocationWalker walker;
  if (auto ok = walker.walk(model, Kind::Model, 0); !ok) return std::unexpected(ok.error());
  return walker.locations();
}

Refusal decoder_refusal(Refusal refusal) {
  if (refusal.code == RefusalCode::OnnxMalformed) refusal.code = RefusalCode::ModelUnreadable;
  if (refusal.code == RefusalCode::OnnxExternalData || refusal.code == RefusalCode::OnnxUnsupported)
    refusal.code = RefusalCode::FormatUnsupported;
  refusal.detail = "ONNX: " + refusal.detail;
  return refusal;
}

std::expected<OnnxSummary, Refusal> scan_onnx(Bytes model) {
  // The locations are not used here: reading them refuses malformed or escaping weight metadata.
  if (auto locations = onnx_external_locations(model); !locations) return std::unexpected(locations.error());
  // The inputs by lower's decoder, the only one of the project: a file the lowering refuses is refused here.
  auto inputs = lower::onnx::read_onnx_inputs(model);
  if (!inputs) return std::unexpected(decoder_refusal(std::move(inputs.error())));
  OnnxSummary summary;
  for (lower::onnx::ValueInfo& input : *inputs) {
    // A dimension without a value (symbolic, or 0 in some exports) is free.
    for (std::int64_t& dim : input.dims) dim = dim > 0 ? dim : -1;
    summary.inputs.push_back(OnnxInput{
        .name = std::move(input.name), .elem_type = input.elem_type, .dims = std::move(input.dims)});
  }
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

// A component Windows would read differently from how it is written (a trailing dot or space goes away), that
// contains a forbidden character or that Windows reserves for a device. Refused on all systems: the same
// model must be refused everywhere.
bool windows_hostile_component(std::string_view component) {
  if (component.empty() || component == "." || component == "..") return false;
  return component.back() == '.' || component.back() == ' ' ||
         std::ranges::any_of(component, windows_forbidden_char) || reserved_device_name(component);
}

}  // namespace

bool is_safe_location(const std::string& location) {
  if (!core::is_utf8(location)) return false;  // path_from_utf8 would throw under Windows
  const std::filesystem::path relative = core::path_from_utf8(location);
  // has_root_path: under Windows, "/etc/passwd" is not absolute (no drive) but starts from the current
  // drive's root; "C:poids.bin" has a drive without a root.
  if (location.empty() || relative.has_root_path() || location.find('\\') != std::string::npos ||
      location.find(':') != std::string::npos) {
    return false;
  }
  if (std::ranges::any_of(relative, [](const std::filesystem::path& part) { return part == ".."; }))
    return false;
  std::size_t start = 0;
  while (start <= location.size()) {
    const std::size_t end = std::min(location.find('/', start), location.size());
    if (windows_hostile_component(std::string_view(location).substr(start, end - start))) return false;
    start = end + 1;
  }
  return true;
}

bool is_piece_file_name(std::string_view name) {
  return !name.empty() && name != "." && name.find('/') == std::string_view::npos &&
         is_safe_location(std::string(name));
}

}  // namespace kirari::onnx
