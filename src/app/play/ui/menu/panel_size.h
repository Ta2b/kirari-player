// The place of the settings menu, kept as shares of the place the window leaves it rather than in pixels: the
// menu follows the window when it changes size, and a size dragged at the edges or a position where it was
// moved becomes a new share.
#pragma once

namespace kirari::app::play {

struct PanelArea {
  float width = 0.0F;
  float height = 0.0F;
  bool operator==(const PanelArea&) const = default;
};

// A rectangle within the place: x and y from its top left corner.
struct PanelRect {
  float x = 0.0F;
  float y = 0.0F;
  float width = 0.0F;
  float height = 0.0F;
  bool operator==(const PanelRect&) const = default;
};

// The rectangle brought back inside the place, its size unchanged; one larger than the place starts at its
// top left corner, which holds the title.
PanelRect kept_inside(PanelRect rect, PanelArea area);

// The largest size a dragged edge may give the menu: up to the edge of the place on the side of the pointer
// (`x` and `y`, from the place's top left corner), the opposite edge staying where it is.
PanelArea room_to_resize(PanelRect rect, PanelArea area, float x, float y);

// The menu without a video behind it (home screen, engine build): stuck to the right over the whole height,
// with a fixed width that leaves `keep_left` on the left for the screen's card (bounded to `narrowest` and
// `widest`). It neither moves nor resizes: nothing to reveal behind it, and the card stays visible.
PanelRect fixed_panel(PanelArea area, float widest, float narrowest, float keep_left);

class PanelSize {
 public:
  // The wanted rectangle for this place, at least as large as `least` and kept inside it; the first time,
  // `first` (in pixels).
  PanelRect target(PanelArea area, PanelRect first, PanelArea least = {});
  // True when the place has changed since the previous frame: the wanted rectangle is then imposed on the
  // panel.
  bool area_changed() const { return area_changed_; }
  // The panel's rectangle after it is drawn. A difference with the previous frame, the place staying the
  // same, comes from dragged edges or a move: it becomes the new share.
  void observe(PanelRect rect);

 private:
  bool placed_ = false;  // false: no share yet, `first`
  PanelRect share_;      // the rectangle as shares of the place
  PanelArea area_;
  PanelRect last_;
  bool area_changed_ = true;
};

}  // namespace kirari::app::play
