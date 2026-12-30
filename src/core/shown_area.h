// The part of the picture the screen shows, as shares of its width and height: the whole of it, or the
// picture without the black bars encoded in it (media/black_bars.h).
#pragma once

#include <array>
#include <cmath>

namespace kirari {

struct ShownArea {
  double left = 0.0;
  double top = 0.0;
  double right = 1.0;
  double bottom = 1.0;
  constexpr double width() const { return right - left; }
  constexpr double height() const { return bottom - top; }
  constexpr bool whole() const { return *this == ShownArea{}; }
  constexpr bool valid() const {
    return left >= 0.0 && top >= 0.0 && right <= 1.0 && bottom <= 1.0 && left < right && top < bottom;
  }
  friend constexpr bool operator==(const ShownArea&, const ShownArea&) = default;
};

// In whole pixels of a picture of this size: left, top, right, bottom. Between two pixels, libplacebo would
// keep an offset that its hooks refuse where nothing is enlarged, and drop the grade.
inline std::array<float, 4> pixels_of(const ShownArea& area, int width, int height) {
  const auto at = [](double share, int side) { return static_cast<float>(std::lround(share * side)); };
  return {at(area.left, width), at(area.top, height), at(area.right, width), at(area.bottom, height)};
}

}  // namespace kirari
