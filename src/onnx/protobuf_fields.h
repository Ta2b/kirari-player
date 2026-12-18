// Reading and writing the protobuf format, field by field, to modify an ONNX model without an onnx
// dependency: only known messages are descended into, the rest is copied byte for byte. Internal to onnx/;
// the reading is that of lower/protobuf.h.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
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

}  // namespace kirari::onnx::protobuf
