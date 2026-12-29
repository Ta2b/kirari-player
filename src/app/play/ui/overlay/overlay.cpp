// The playback bar of the theme in use (overlay.h).
#include "app/play/ui/overlay/overlay.h"

#include <algorithm>

#include "app/play/settings/settings.h"
#include "app/play/ui/bar_layout.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/ui_fonts.h"

namespace kirari::app::play::overlay {

float salon_margin(float width) {
  return std::clamp(width * 0.05F, 24.0F, 96.0F);
}

bool salon_names_series(float height) {
  return height >= 400.0F;
}

Reserve reserve(UiTheme theme, ImVec2 window) {
  switch (theme) {
    case UiTheme::Classic:
      return {.bottom = kBarHeight,
              .corner = kBarHeight,
              .top = kBarPad * 1.5F + kUiFontSize * 1.1F,
              .right = kBarPad};
    case UiTheme::Fluent:
      return {.bottom = 116.0F, .corner = 116.0F, .top = 44.0F, .right = 12.0F};
    case UiTheme::Material:
      return {.bottom = 100.0F, .corner = 100.0F, .top = 48.0F, .right = 16.0F};
    case UiTheme::Minimal:
      return {.bottom = 84.0F, .corner = 84.0F, .top = 44.0F, .right = 0.0F};
    case UiTheme::Adwaita:
      return {.bottom = 100.0F, .corner = 100.0F, .top = 0.0F, .right = 24.0F};
    case UiTheme::Salon:
      // The series' name stands over the bar, at the left: the subtitles clear it, the buttons do not.
      return {.bottom = salon_names_series(window.y) ? 236.0F : 146.0F,
              .corner = 146.0F,
              .top = 0.0F,
              .right = salon_margin(window.x)};
    case UiTheme::Glass:
      return {.bottom = 122.0F, .corner = 122.0F, .top = 60.0F, .right = 20.0F};
    case UiTheme::Breeze:
      return {.bottom = 92.0F,
              .corner = 92.0F,
              .top = 38.0F,
              .right = std::max(18.0F, (window.x - 1120.0F) * 0.5F)};
  }
  return {};
}

void draw(Overlay& o) {
  o.pen.list = ImGui::GetBackgroundDrawList();
  switch (theme::current()) {
    case UiTheme::Classic:
      return draw_classic(o);
    case UiTheme::Fluent:
      return draw_fluent(o);
    case UiTheme::Material:
      return draw_material(o);
    case UiTheme::Minimal:
      return draw_minimal(o);
    case UiTheme::Adwaita:
      return draw_adwaita(o);
    case UiTheme::Salon:
      return draw_salon(o);
    case UiTheme::Glass:
      return draw_glass(o);
    case UiTheme::Breeze:
      return draw_breeze(o);
  }
}

}  // namespace kirari::app::play::overlay
