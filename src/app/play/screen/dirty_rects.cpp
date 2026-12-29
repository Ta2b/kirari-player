// The merge of the rectangles to draw (dirty_rects.h).
#include "app/play/screen/dirty_rects.h"

#include <algorithm>

namespace kirari::app::play {

void add_dirty_rect(std::vector<pl_rect2d>& rects, pl_rect2d added) {
  if (added.x1 <= added.x0 || added.y1 <= added.y0) return;
  // A rectangle that touches or overlaps another merges into it; the merge can touch others.
  for (bool merged = true; merged;) {
    merged = false;
    for (auto it = rects.begin(); it != rects.end(); ++it) {
      if (added.x0 > it->x1 || it->x0 > added.x1 || added.y0 > it->y1 || it->y0 > added.y1) continue;
      added = {std::min(added.x0, it->x0), std::min(added.y0, it->y0), std::max(added.x1, it->x1),
               std::max(added.y1, it->y1)};
      rects.erase(it);
      merged = true;
      break;
    }
  }
  rects.push_back(added);
  // Beyond the bound (a very fragmented interface), the two closest are merged: the area stays bounded.
  while (rects.size() > kMaxDirtyRects) {
    std::size_t best_a = 0;
    std::size_t best_b = 1;
    long long best_growth = -1;
    for (std::size_t a = 0; a < rects.size(); ++a) {
      for (std::size_t b = a + 1; b < rects.size(); ++b) {
        const long long w = std::max(rects[a].x1, rects[b].x1) - std::min(rects[a].x0, rects[b].x0);
        const long long h = std::max(rects[a].y1, rects[b].y1) - std::min(rects[a].y0, rects[b].y0);
        const long long growth = w * h;
        if (best_growth < 0 || growth < best_growth) {
          best_growth = growth;
          best_a = a;
          best_b = b;
        }
      }
    }
    rects[best_a] = {
        std::min(rects[best_a].x0, rects[best_b].x0), std::min(rects[best_a].y0, rects[best_b].y0),
        std::max(rects[best_a].x1, rects[best_b].x1), std::max(rects[best_a].y1, rects[best_b].y1)};
    rects.erase(rects.begin() + static_cast<std::ptrdiff_t>(best_b));
  }
}

}  // namespace kirari::app::play
