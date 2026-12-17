// Reading the protobuf wire format: varint, length, fixed32 and fixed64.
//
// Just what is needed to decode an ONNX ModelProto without dependencies. Each read checks its bounds: a
// truncated or inconsistent message becomes an OnnxMalformed refusal, never a read outside the buffer. Groups
// (wire types 3 and 4), abandoned by protobuf, are refused.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/types.h"

namespace kirari::lower::proto {

using Bytes = std::span<const std::byte>;

enum class WireType : std::uint8_t { Varint = 0, Fixed64 = 1, Length = 2, Fixed32 = 5 };

// A decoded field. scalar carries the value of a Varint, Fixed64 or Fixed32; bytes carries the content of a
// Length field, a subview of the original buffer.
struct Field {
  std::uint32_t number = 0;
  WireType wire = WireType::Varint;
  std::uint64_t scalar = 0;
  Bytes bytes;
  Bytes raw;  // the whole field, tag included: to copy as is
};

// The header of a field at the start of data: tag, then value of a Varint (scalar) or length of what follows
// (payload: a Length's, 8 or 4 for Fixed64 and Fixed32, 0 for a Varint). size: bytes of the header. The
// repository's only decoder of the wire format.
struct FieldHeader {
  std::uint32_t number = 0;
  WireType wire = WireType::Varint;
  std::uint64_t scalar = 0;
  std::uint64_t payload = 0;
  std::size_t size = 0;
};
std::expected<FieldHeader, Refusal> field_header(Bytes data);

class Reader {
 public:
  explicit Reader(Bytes data) : data_(data) {}

  // Next field; std::nullopt at the exact end of the message.
  std::expected<std::optional<Field>, Refusal> next();

 private:
  Bytes data_;
  std::size_t pos_ = 0;
};

std::unexpected<Refusal> malformed(std::string detail);
// What the decoder can read but the reader does not support (OnnxUnsupported).
std::unexpected<Refusal> unsupported(std::string detail);

// Little-endian integers of the first four or eight bytes of bytes (size checked by the caller).
std::uint32_t read_le32(Bytes bytes);
std::uint64_t read_le64(Bytes bytes);

// Calls fn on each field of the message; stops at the first refusal. The repository's only walk over the
// fields of a message.
template <class Fn>
std::expected<void, Refusal> for_each_field(Bytes bytes, Fn&& fn) {
  Reader reader(bytes);
  for (;;) {
    auto field = reader.next();
    if (!field) return std::unexpected(field.error());
    if (!*field) return {};
    if (auto ok = fn(**field); !ok) return ok;
  }
}

// Conversions of a field to protobuf types, with a check of the wire type.
std::expected<std::int64_t, Refusal> as_int64(const Field& field);
std::expected<std::int32_t, Refusal> as_int32(const Field& field);  // refuses outside int32
std::expected<float, Refusal> as_float(const Field& field);
std::expected<std::string, Refusal> as_string(const Field& field);

// Repeated fields: protobuf accepts the packed form (Length) and the element-by-element form; both are
// appended to out.
std::expected<void, Refusal> append_int64s(const Field& field, std::vector<std::int64_t>& out);
std::expected<void, Refusal> append_floats(const Field& field, std::vector<float>& out);

}  // namespace kirari::lower::proto
