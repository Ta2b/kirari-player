// A pane whose background is the picture behind it: Liquid Glass's lenses, Fluent's acrylic, Breeze's blurred
// panels. ImGui only draws triangles: the pane travels in its draw lists as a callback command that carries
// its shape, and the renderer (screen/glass_pass.h) draws it at each presentation, the picture behind it
// moving even when the interface does not.
#pragma once

#include <imgui.h>

namespace kirari::app::play {

// In output pixels; colours in straight sRGB.
struct GlassShape {
  ImVec2 min;
  ImVec2 max;
  float round = 0.0F;
  float unit = 1.0F;    // a point in pixels: the rim's thickness follows it
  float blur = 0.0F;    // the spread of the blur
  float lens = 0.0F;    // the width of the rim that bends the picture; 0: a flat pane
  float shadow = 0.0F;  // how far it goes around
  ImVec4 tint;          // laid over the picture
  float saturation = 1.0F;
  // The greatest relative luminance the pane lets through before its tint: white text stays readable on any
  // picture.
  float brightest = 1.0F;
  float rim = 0.0F;    // the light caught by the edge
  float grain = 0.0F;  // acrylic's noise
  float opacity = 1.0F;
  // What is drawn where the picture cannot be read (a target that gives none), or over another pane.
  ImVec4 plain;
};

// The pane under what `list` draws next.
void add_glass(ImDrawList* list, const GlassShape& shape);
// The pane under everything the window has drawn: behind a popup or a window already laid out.
void add_glass_behind(ImDrawList* list, const GlassShape& shape);
// The pane this command carries; null for another command.
GlassShape* glass_of(ImDrawList& list, ImDrawCmd& command);
const GlassShape* glass_of(const ImDrawCmd& command);  // once rendered (ImGui::Render)

}  // namespace kirari::app::play
