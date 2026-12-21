// Reading and writing the protobuf format, field by field, to modify an ONNX model without an onnx
// dependency: only known messages are descended into, the rest is copied byte for byte. Internal to onnx/;
// the reading is that of lower/protobuf.h.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "lower/protobuf.h"

namespace kirari::onnx::protobuf {

using Bytes = std::span<const std::byte>;

// A protobuf field: its number, its (delimited) content and its raw bytes, tag included.
struct RawField {
  std::uint32_t number = 0;
  bool delimited = false;
  std::uint64_t scalar = 0;  // value of a varint field
  Bytes payload;
  Bytes raw;
};

// The reader of lower/protobuf.h (the only one in the repository) in the form onnx/ expects: next() false at
// the end of the message as on an error, which ok() tells apart.
class Fields {
 public:
  explicit Fields(Bytes data) : reader_(data) {}

  bool next(RawField& field) {
    if (!ok_) return false;
    auto read = reader_.next();
    if (!read) {
      ok_ = false;
      return false;
    }
    if (!*read) return false;
    const lower::proto::Field& got = **read;
    const bool delimited = got.wire == lower::proto::WireType::Length;
    field = RawField{.number = got.number,
                     .delimited = delimited,
                     .scalar = got.wire == lower::proto::WireType::Varint ? got.scalar : 0,
                     .payload = delimited ? got.bytes : Bytes{},
                     .raw = got.raw};
    return true;
  }
  bool ok() const { return ok_; }

 private:
  lower::proto::Reader reader_;
  bool ok_ = true;
};

inline void put_varint(std::vector<std::byte>& out, std::uint64_t value) {
  while (value >= 0x80U) {
    out.push_back(static_cast<std::byte>((value & 0x7fU) | 0x80U));
    value >>= 7U;
  }
  out.push_back(static_cast<std::byte>(value));
}

inline void put_delimited(std::vector<std::byte>& out, std::uint32_t number, Bytes payload) {
  put_varint(out, (std::uint64_t{number} << 3U) | 2U);
  put_varint(out, payload.size());
  out.insert(out.end(), payload.begin(), payload.end());
}

// The refusal of a model whose protobuf does not read: one code for every reader and rewrite of onnx/.
inline std::unexpected<Refusal> malformed(std::string detail) {
  return std::unexpected(Refusal{RefusalCode::ModelUnreadable, std::move(detail)});
}

inline constexpr std::uint32_t kModelGraph = 7;  // ModelProto.graph

// The model with its main graph replaced by new_graph, the other fields copied as they are and in their
// order: the one copy of this rewrite. Two graph fields (protobuf merges them, a rewrite would keep one of
// them unchanged) are refused, as onnx_graph_field refuses them.
inline std::expected<std::vector<std::byte>, Refusal> with_graph(Bytes model, Bytes new_graph) {
  // Reserved for the result only: the fields other than the graph, and the new graph with its header (at
  // most 16 bytes). The source graph, most of the model, is not copied.
  std::size_t kept = 0;
  {
    Fields scan(model);
    RawField field;
    while (scan.next(field))
      if (field.number != kModelGraph || !field.delimited) kept += field.raw.size();
  }
  std::vector<std::byte> out;
  out.reserve(kept + new_graph.size() + 16);
  Fields fields(model);
  RawField field;
  bool replaced = false;
  while (fields.next(field)) {
    if (field.number == kModelGraph && field.delimited) {
      if (replaced) return malformed("ONNX: two graph fields in the model");
      put_delimited(out, kModelGraph, new_graph);
      replaced = true;
    } else {
      out.insert(out.end(), field.raw.begin(), field.raw.end());
    }
  }
  if (!fields.ok()) return malformed("ONNX: malformed model protobuf");
  if (!replaced) return malformed("ONNX: no main graph");
  return out;
}

}  // namespace kirari::onnx::protobuf
