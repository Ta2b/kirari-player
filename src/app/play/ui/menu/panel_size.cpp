// The place of the settings menu as shares of the window (panel_size.h).
#include "app/play/ui/menu/panel_size.h"

#include <algorithm>
#include <cmath>

namespace kirari::app::play {

namespace {

float share_of(float size, float room) {
  return room > 0.0F ? std::clamp(size / room, 0.0F, 1.0F) : 1.0F;
}

PanelRect shares_of(PanelRect rect, PanelArea area) {
  return {.x = share_of(rect.x, area.width),
          .y = share_of(rect.y, area.height),
          .width = share_of(rect.width, area.width),
          .height = share_of(rect.height, area.height)};
}

bool moved(PanelRect a, PanelRect b) {
  return std::abs(a.x - b.x) > 0.5F || std::abs(a.y - b.y) > 0.5F || std::abs(a.width - b.width) > 0.5F ||
         std::abs(a.height - b.height) > 0.5F;
}

}  // namespace

PanelRect kept_inside(PanelRect rect, PanelArea area) {
  rect.x = std::clamp(rect.x, 0.0F, std::max(0.0F, area.width - rect.width));
  rect.y = std::clamp(rect.y, 0.0F, std::max(0.0F, area.height - rect.height));
  return rect;
}

PanelArea room_to_resize(PanelRect rect, PanelArea area, float x, float y) {
  const bool from_left = x < rect.x + rect.width * 0.5F;
  const bool from_top = y < rect.y + rect.height * 0.5F;
  return {.width = from_left ? rect.x + rect.width : area.width - rect.x,
          .height = from_top ? rect.y + rect.height : area.height - rect.y};
}

PanelRect fixed_panel(PanelArea area, float widest, float narrowest, float keep_left) {
  const float width =
      std::min(std::clamp(area.width - keep_left, std::min(narrowest, widest), widest), area.width);
  return {.x = area.width - width, .y = 0.0F, .width = width, .height = area.height};
}

PanelRect PanelSize::target(PanelArea area, PanelRect first, PanelArea least) {
  if (!placed_) {
    share_ = shares_of(first, area);
    placed_ = true;
  }
  area_changed_ = area != area_;
  area_ = area;
  return kept_inside({.x = share_.x * area.width,
                      .y = share_.y * area.height,
                      .width = std::max(share_.width * area.width, least.width),
                      .height = std::max(share_.height * area.height, least.height)},
                     area);
}

void PanelSize::observe(PanelRect rect) {
  // A rectangle trimmed by the panel's minimum, or imposed because the place changed, does not count.
  if (!area_changed_ && last_.width > 0.0F && moved(rect, last_)) share_ = shares_of(rect, area_);
  last_ = rect;
}

}  // namespace kirari::app::play
