#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>

#include "gpu/cuda/backend/rife_tile_shortlist_data.h"
#include "gpu/cuda/backend/rife_tile_trace.h"

namespace kirari::gpu::cuda::rife_tile_shortlist {

// Le champ avant le seuil est l'empreinte propre au binaire privé. Comparer les autres champs
// de l'identité intégralement, puis vérifier les poids dérivés dans leur ordre d'origine.
inline bool matches(std::string_view identity, std::span<const std::string> digests) noexcept {
  const std::string_view observed = kIdentity;
  const auto last = identity.rfind('|');
  const auto old_last = observed.rfind('|');
  if (last == std::string_view::npos || old_last == std::string_view::npos || last == 0 || old_last == 0)
    return false;
  const auto previous = identity.rfind('|', last - 1);
  const auto old_previous = observed.rfind('|', old_last - 1);
  if (previous == std::string_view::npos || old_previous == std::string_view::npos ||
      last - previous != 17 || old_last - old_previous != 17)
    return false;
  return identity.substr(0, previous) == observed.substr(0, old_previous) &&
         identity.substr(last) == observed.substr(old_last) && std::ranges::equal(digests, kPieceSha256);
}

struct Counts {
  std::size_t wanted = 0;
  std::size_t found = 0;
  std::size_t accepted = 0;
  std::size_t full = 0;
  std::size_t timings = 0;
};

inline thread_local Counts counts;
inline thread_local bool active = false;

class Session {
 public:
  explicit Session(bool wanted) noexcept : owns_(wanted && rife_tile_trace::active && !active) {
    if (owns_) {
      counts = {};
      active = true;
    }
  }
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  ~Session() {
    if (owns_) active = false;
  }
  Counts result() const noexcept { return owns_ ? counts : Counts{}; }

 private:
  bool owns_;
};

inline const Entry* find(const rife_tile_trace::Shape& shape) noexcept {
  if (!active) return nullptr;
  ++counts.wanted;
  const auto found = std::ranges::find(kRows, shape, &Entry::shape);
  if (found == kRows.end() || found->count < 1 || found->count > static_cast<int>(found->configs.size()))
    return nullptr;
  ++counts.found;
  return &*found;
}

inline bool includes(const Entry& row, const rife_tile_trace::Config& cfg) noexcept {
  const auto end = row.configs.begin() + row.count;
  return std::find(row.configs.begin(), end, cfg) != end;
}

}  // namespace kirari::gpu::cuda::rife_tile_shortlist
