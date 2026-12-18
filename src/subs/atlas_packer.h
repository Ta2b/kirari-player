// Shelf packing of rectangles, bounded by a maximum side. Pure function, stateless: same sizes, same
// positions.
#pragma once

#include <expected>
#include <span>
#include <vector>

#include "core/types.h"

namespace kirari::subs {

// Minimum gap between two rectangles: bilinear sampling at the edge of a rectangle never reads its neighbor.
inline constexpr int kAtlasPadding = 1;

struct PackSize {
  int width = 0;
  int height = 0;
};

struct PackPoint {
  int x = 0;
  int y = 0;
  friend bool operator==(const PackPoint&, const PackPoint&) = default;
};

struct Packing {
  int width = 0;  // extent used, at most max_side
  int height = 0;
  std::vector<PackPoint> positions;  // positions[i]: top-left corner of sizes[i]
};

// Places each rectangle in an atlas of at most max_side × max_side, without overlap and with kAtlasPadding
// pixels of gap. Deterministic result. Refused: null or negative size, max_side outside [1, 65536], or
// content that does not fit (SubtitleAtlasFull).
std::expected<Packing, Refusal> pack(std::span<const PackSize> sizes, int max_side);

}  // namespace kirari::subs
