// The working size; the contract is in work_size.h.
#include "chain/plan/work_size.h"

#include <algorithm>
#include <cmath>

namespace kirari::app::play {

bool span_runs(bool upscale, bool restore_lines, int source_height, int work_height) {
  if (!upscale) return false;
  // Without "Restore line art", a source taller than the step keeps all its detail: the "Source" height
  // (0) downscales to half of 4K before SPAN, so a source taller than that is kept as is too.
  const int step = work_height > 0 ? work_height : kMaxOutputHeight / 2;
  return restore_lines || source_height <= step;
}

WorkSize work_size(int width, int height, int work_height) {
  if (work_height <= 0 || height <= work_height || width <= 0 || height <= 0) return {width, height};
  const auto scaled = static_cast<int>(std::lround(static_cast<double>(width) * work_height / height));
  return {std::max(2, scaled + (scaled % 2)), work_height};
}

int span_height_cap(int width, int height) {
  constexpr int kHalfWidth = kMaxOutputWidth / 2;
  constexpr int kHalfHeight = kMaxOutputHeight / 2;
  if (width <= 0 || height <= 0) return kHalfHeight;
  // The source already fits in half of 4K. The cap must not reduce it by a line when its height is odd; the
  // networks' constraints are checked separately.
  if (width <= kHalfWidth && height <= kHalfHeight) return kHalfHeight;
  int lines = std::min(kHalfHeight, static_cast<int>(static_cast<long long>(kHalfWidth) * height / width));
  lines -= lines % 2;
  // work_size rounds the width then makes it even: one line less as long as it exceeds.
  while (lines > 2 && work_size(width, height, lines).width > kHalfWidth) lines -= 2;
  return std::max(2, lines);
}

WorkSize chain_work_size(bool upscale, bool restore_lines, int width, int height, int work_height) {
  if (!span_runs(upscale, restore_lines, height, work_height)) {
    // A source that SPAN leaves aside for its detail (upscale, without "Restore line art") is not reduced.
    const int asked = upscale ? 0 : work_height;
    if (width <= kMaxOutputWidth && height <= kMaxOutputHeight) return work_size(width, height, asked);
    // An 8K source would carry interpolation, ring and grade at four times the memory and time per frame.
    int lines = std::min(kMaxOutputHeight, static_cast<int>(static_cast<long long>(kMaxOutputWidth) * height /
                                                            std::max(width, 1)));
    lines -= lines % 2;
    while (lines > 2 && work_size(width, height, lines).width > kMaxOutputWidth) lines -= 2;
    lines = std::max(2, lines);
    return work_size(width, height, asked > 0 ? std::min(asked, lines) : lines);
  }
  const int cap = span_height_cap(width, height);
  const int lines = work_height > 0 ? std::min(work_height, cap) : cap;
  return work_size(width, height, lines);
}

}  // namespace kirari::app::play
