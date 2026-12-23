// The text a composed ImGui frame cuts at the left or the right of the area it is drawn in: a line that does
// not wrap, a label longer than its column, a tooltip half out of the window.
#pragma once

#include <algorithm>
#include <cstddef>

#include <imgui.h>
#include <imgui_internal.h>  // the windows of the frame

namespace kirari::app::play::test {

// The lines and the frames are drawn without the font's texture: only glyphs then have texture coordinates.
inline void draw_plain_lines() {
  ImGuiStyle& style = ImGui::GetStyle();
  style.AntiAliasedLinesUseTex = false;
  style.AntiAliasedLines = false;
}

// How many pixels of a glyph the list clips, at most, on either side; 0: every line is whole.
inline float cut_text(const ImDrawList& list) {
  const ImVec2 white = ImGui::GetFontTexUvWhitePixel();
  float cut = 0.0F;
  for (const ImDrawCmd& cmd : list.CmdBuffer) {
    for (unsigned int i = 0; i < cmd.ElemCount; ++i) {
      const std::size_t at = cmd.VtxOffset + list.IdxBuffer[static_cast<int>(cmd.IdxOffset + i)];
      const ImDrawVert& vertex = list.VtxBuffer[static_cast<int>(at)];
      if (vertex.uv.x == white.x && vertex.uv.y == white.y) continue;
      if (vertex.pos.y < cmd.ClipRect.y || vertex.pos.y > cmd.ClipRect.w) continue;  // scrolled out
      cut = std::max({cut, vertex.pos.x - cmd.ClipRect.z, cmd.ClipRect.x - vertex.pos.x});
    }
  }
  return cut;
}

// The same over everything the last frame drew.
inline float cut_text() {
  float cut = 0.0F;
  for (const ImDrawList* list : ImGui::GetDrawData()->CmdLists) cut = std::max(cut, cut_text(*list));
  return cut;
}

// A glyph's box leaves up to a pixel beside its ink.
inline constexpr float kWholeText = 1.0F;

}  // namespace kirari::app::play::test
