// Helpers shared by the two halves of the ONNX decoder (onnx_reader.cpp: graph, nodes, inputs;
// onnx_tensor.cpp: tensors and attributes).
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <utility>
#include <vector>

#include "core/types.h"
#include "lower/onnx_model.h"
#include "lower/protobuf.h"

namespace kirari::lower::onnx::detail {

using proto::Bytes;
using proto::Field;
using proto::for_each_field;
using proto::unsupported;

// Reads a string field into out.
inline std::expected<void, Refusal> read_string(const Field& field, std::string& out) {
  auto value = proto::as_string(field);
  if (!value) return std::unexpected(value.error());
  out = std::move(*value);
  return {};
}

// A packed integer of one byte costs eight in memory, an empty two-byte string costs thirty-two. Without a
// bound, a hostile file close to 2 GiB asked for 16 to 32 GiB and ended in bad_alloc instead of a refusal. No
// real model comes close to these bounds: beyond them, values are in raw_data.
inline constexpr std::size_t kMaxTypedInts = std::size_t{1} << 24U;
inline constexpr std::size_t kMaxStrings = std::size_t{1} << 20U;
// Likewise, an empty two-byte node costs more than two hundred, an initializer or an input as much. No real
// model comes close to these caps (RIFE: a few thousand nodes); beyond them, a typed refusal rather than a
// bad_alloc far from the cause.
inline constexpr std::size_t kMaxNodes = std::size_t{1} << 20U;
inline constexpr std::size_t kMaxInitializers = std::size_t{1} << 20U;
inline constexpr std::size_t kMaxValueInfos = std::size_t{1} << 16U;
inline constexpr std::size_t kMaxAttributes = std::size_t{1} << 12U;
inline constexpr std::size_t kMaxOpsets = std::size_t{1} << 10U;

// The caps above are per list: a file that spreads its strings or integers over many nodes, each list just
// under its cap, still asked for sixteen times its size. The decode also charges what these lists take
// against a budget proportional to the file (kBudgetPerByte times its size, plus kBudgetBase), set by
// read_onnx for its thread; nullptr outside a decode.
inline constexpr std::size_t kBudgetPerByte = 4;
inline constexpr std::size_t kBudgetBase = std::size_t{16} << 20U;
struct Budget {
  std::size_t left = 0;
};
inline thread_local Budget* tls_budget = nullptr;

// Sets the budget of a decode of `bytes` bytes on this thread, for the scope.
class BudgetScope {
 public:
  explicit BudgetScope(std::size_t bytes) : budget_{.left = kBudgetBase + (kBudgetPerByte * bytes)} {
    previous_ = tls_budget;
    tls_budget = &budget_;
  }
  ~BudgetScope() { tls_budget = previous_; }
  BudgetScope(const BudgetScope&) = delete;
  BudgetScope& operator=(const BudgetScope&) = delete;

 private:
  Budget budget_;
  Budget* previous_ = nullptr;
};

inline std::expected<void, Refusal> charge(std::size_t bytes) {
  if (tls_budget == nullptr) return {};
  if (bytes > tls_budget->left) return proto::malformed("lists larger than the file allows");
  tls_budget->left -= bytes;
  return {};
}

inline std::expected<void, Refusal> push_string(const Field& field, std::vector<std::string>& out) {
  if (out.size() >= kMaxStrings) return proto::malformed("too many strings in a list");
  auto value = proto::as_string(field);
  if (!value) return std::unexpected(value.error());
  if (auto ok = charge(sizeof(std::string) + value->size()); !ok) return ok;
  out.push_back(std::move(*value));
  return {};
}

// A packed field holds at most one integer per byte: the bound is checked before reading it.
inline std::expected<void, Refusal> append_ints(const Field& field, std::vector<std::int64_t>& out) {
  const std::size_t more = field.wire == proto::WireType::Length ? field.bytes.size() : 1;
  if (out.size() + more > kMaxTypedInts) return proto::malformed("too many typed integer values");
  if (auto ok = charge(more * sizeof(std::int64_t)); !ok) return ok;
  return proto::append_int64s(field, out);
}

// A TensorProto (initializer or attribute value) added to out.
std::expected<void, Refusal> push_tensor(const Field& field, std::vector<Tensor>& out);
// An AttributeProto.
std::expected<Attribute, Refusal> read_attribute(Bytes bytes);

}  // namespace kirari::lower::onnx::detail
