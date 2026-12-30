// The playback bar of each theme (theme.h): one file per theme places the pieces that parts.h and acts.h
// draw. Everything the bar does stays within reach in each of them; what no longer fits in a narrow window
// goes in the order of fit().
#pragma once

#include <cstdint>
#include <vector>

#include <imgui.h>

#include "app/play/session/input.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/controls_draw.h"
#include "app/play/ui/controls_icons.h"

namespace kirari::app::play {
enum class UiTheme : std::uint8_t;  // settings.h
}

namespace kirari::app::play::overlay {

// The bar being drawn, in this frame.
struct Overlay {
  Controls& controls;
  const ControlsView& view;
  const UiLook& look;
  std::vector<Input>& actions;
  ImVec2 screen;  // the window, in pixels
  std::int64_t now_us = 0;
  icons::Pen pen;     // the list of the open zone, the scale, the bar's opacity
  bool held = false;  // the pointer is on a piece of the bar, or a menu of it is open: it stays

  float px(float points) const { return points * pen.scale; }
  // A long message, in a low window, comes up to what stands in the middle of the picture down to bottom: the
  // buttons leave it the place, or its lines would be read over them.
  bool message_over(float bottom) const { return controls.toast_reserve() > screen.y - bottom; }
};

// What the bar takes: its height at the bottom, and its title at the top, in points: the subtitles and the
// measurement lines keep clear of them.
struct Reserve {
  float bottom = 0.0F;
  float corner = 0.0F;  // at the bottom right, under "Skip opening" and the next episode's card
  float top = 0.0F;
  float right = 0.0F;  // from the window's right edge to what stands in that corner
  float side = 0.0F;   // what the bar holds along that edge, higher up: the card stands beside it
};
// window: its size, in points.
Reserve reserve(UiTheme theme, ImVec2 window);
// The living room's bar has the series' name over it; a low window gives this room back to the picture.
bool salon_names_series(float height);
float salon_margin(float width);  // on each side of it, in points

void draw_classic(Overlay& o);
void draw_fluent(Overlay& o);
void draw_material(Overlay& o);
void draw_minimal(Overlay& o);
void draw_adwaita(Overlay& o);
void draw_salon(Overlay& o);
void draw_breeze(Overlay& o);
void draw_macos(Overlay& o);
void draw_glass(Overlay& o);
// The one of the theme in use.
void draw(Overlay& o);

}  // namespace kirari::app::play::overlay
