#include "lower/constant_pool.h"

#include <cstddef>
#include <cstring>
#include <span>
#include <vector>

#include "core/xxh64.h"

namespace kirari::lower {
namespace {

std::uint64_t content_hash(const Value& value) {
  const auto dims = core::xxh64(std::as_bytes(std::span(value.dims)), static_cast<std::uint64_t>(value.type));
  return core::xxh64(std::as_bytes(std::span(value.i)), core::xxh64(std::as_bytes(std::span(value.f)), dims));
}

// By their bits: 0 and -0 stay apart, a NaN equals itself.
template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

bool same_content(const Value& a, const Value& b) {
  return a.type == b.type && a.dims == b.dims && same_bits(a.f, b.f) && same_bits(a.i, b.i);
}

}  // namespace

TensorId ConstantPool::canonical(TensorId id) {
  if (id == kNoTensor || graph_->tensors[id].kind != TensorKind::Constant) return id;
  if (const auto found = seen_.find(id); found != seen_.end()) return found->second;
  const Value& value = graph_->tensors[id].value;
  const std::uint64_t hash = content_hash(value);
  const auto [first, last] = by_content_.equal_range(hash);
  for (auto it = first; it != last; ++it) {
    if (same_content(graph_->tensors[it->second].value, value)) return seen_[id] = it->second;
  }
  by_content_.emplace(hash, id);
  return seen_[id] = id;
}

}  // namespace kirari::lower
