// Which panes of an interface frame (ui/glass_shape.h) read the picture behind them, and in which order the
// interface is drawn around them. Three layers: what the panes lie on (a home screen's artwork), the panes,
// everything else. The first and the last are kept while the interface does not change; the panes are drawn
// again at each presentation.
//
// A pane over another one is not glass over glass, which would read the picture through both: it is drawn
// plain, in its place. So is a pane over what another pane carries.
#pragma once

#include <cstddef>
#include <vector>

#include "app/play/ui/glass_shape.h"

struct ImDrawData;

namespace kirari::app::play {

struct GlassPlan {
  std::vector<GlassShape> live;
  // The commands before this one, counted over all the lists, are under the panes; 0: none is.
  std::size_t under = 0;
  std::vector<std::size_t> plain;  // the panes drawn plain, by the same count, in order
};

bool has_glass(const ImDrawData* data);  // null: no interface
// readable: the picture behind can be read; otherwise every pane is plain.
GlassPlan plan_glass(const ImDrawData& data, bool readable);

}  // namespace kirari::app::play
