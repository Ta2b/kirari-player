// Pictures for the flash limiter's tests.
#pragma once

#include <cstddef>

#include "media/flash_cells.h"

namespace kirari::media::test {

// The same light on the whole screen, without red: the pre-analysis grid by default.
inline FlashCells flat_cells(double nits, int w = kFlashCellsW, int h = kFlashCellsH) {
  FlashCells cells;
  cells.w = w;
  cells.h = h;
  cells.nits.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), static_cast<float>(nits));
  return cells;
}

}  // namespace kirari::media::test
