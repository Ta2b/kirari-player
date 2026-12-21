// The hover that spreads (hover_ink.h).
#include "app/play/ui/hover_ink.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/ui/motion.h"

namespace kirari::app::play {
namespace {

// The circle takes this long to cover the control from the entry point, on the entry curve (motion.h): very
// fast at the start, it slows down as it touches the edges.
constexpr std::int64_t kSpreadUs = 300'000;

// A hover colour, its mark and its default rest colour (without a background in the previous frame). The mark
// differs from one kind to the other: a combo box draws its field (FrameBgHovered) and its arrow
// (ButtonHovered) side by side.
struct Ink {
  ImU32 real = 0;
  ImU32 mark = 0;
  ImU32 rest_color = 0;
};

// The flipped bits, one pattern per kind: seven kinds at most.
constexpr std::array<ImU32, 7> kFlips{
    1U << IM_COL32_R_SHIFT,
    1U << IM_COL32_G_SHIFT,
    1U << IM_COL32_B_SHIFT,
    (1U << IM_COL32_R_SHIFT) | (1U << IM_COL32_G_SHIFT),
    (1U << IM_COL32_R_SHIFT) | (1U << IM_COL32_B_SHIFT),
    (1U << IM_COL32_G_SHIFT) | (1U << IM_COL32_B_SHIFT),
    (1U << IM_COL32_R_SHIFT) | (1U << IM_COL32_G_SHIFT) | (1U << IM_COL32_B_SHIFT),
};

std::vector<Ink>& inks() {
  static std::vector<Ink> all;
  return all;
}

// The mark of real, registered if needed; real itself if there is no free pattern left. The style's colours
// each have their own, even when equal (the field and the arrow of a combo box): their backgrounds are told
// apart; a pushed colour takes back that of another one already seen.
ImU32 register_ink(ImU32 real, ImU32 rest_color, bool shared) {
  if (shared)
    for (const Ink& ink : inks())
      if (ink.real == real) return ink.mark;
  if (inks().size() == kFlips.size()) return real;
  const ImU32 mark = real ^ kFlips[inks().size()];
  inks().push_back(Ink{.real = real, .mark = mark, .rest_color = rest_color});
  return mark;
}

struct Spread {
  ImGuiID id = 0;
  ImVec2 from;
  std::int64_t start_us = 0;
  std::array<std::optional<ImU32>, kFlips.size()> rest;  // each kind's rest colour, read on entry
};

Spread& spread() {
  static Spread state;
  return state;
}

// The vertices of each window in the previous frame: the control had its real rest colour there, that of a
// selected tab or line, of an accent button, which the style alone does not say. All windows: the pointer can
// come from another window straight onto the control.
using Seen = std::unordered_map<const ImGuiWindow*, std::vector<ImDrawVert>>;

Seen& seen() {
  static Seen state;
  return state;
}

constexpr ImU32 opaque_bits(ImU32 color) {
  return color & ~IM_COL32_A_MASK;
}

// --- Clipping the circle to the control's shape ---

// Sutherland-Hodgman: the subject polygon clipped by the convex clip polygon, in the same orientation.
std::vector<ImVec2> clip_convex(std::vector<ImVec2> subject, const std::vector<ImVec2>& clip, float sense) {
  for (std::size_t i = 0; i < clip.size() && !subject.empty(); ++i) {
    const ImVec2 a = clip[i];
    const ImVec2 b = clip[(i + 1) % clip.size()];
    const auto inside = [&](ImVec2 p) {
      return sense * ((b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)) >= 0.0F;
    };
    const auto cross = [&](ImVec2 p, ImVec2 q) {
      const float d1 = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
      const float d2 = (b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x);
      const float t = d1 / (d1 - d2);
      return ImVec2(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t);
    };
    std::vector<ImVec2> kept;
    kept.reserve(subject.size() + 2);
    for (std::size_t j = 0; j < subject.size(); ++j) {
      const ImVec2 p = subject[j];
      const ImVec2 q = subject[(j + 1) % subject.size()];
      const bool p_in = inside(p);
      const bool q_in = inside(q);
      if (p_in) kept.push_back(p);
      if (p_in != q_in) kept.push_back(cross(p, q));
    }
    subject = std::move(kept);
  }
  return subject;
}

float signed_area(const std::vector<ImVec2>& polygon) {
  float area = 0.0F;
  for (std::size_t i = 0; i < polygon.size(); ++i) {
    const ImVec2 p = polygon[i];
    const ImVec2 q = polygon[(i + 1) % polygon.size()];
    area += p.x * q.y - q.x * p.y;
  }
  return area;
}

// --- Outline of backgrounds with textured corners ---

// ImGui's rounded corners come from a texture: the background is no longer an outline of vertices but a grid
// of nine tiles (corners, edges, centre), on which the clipping found nothing and the circle was not drawn;
// the hover only appeared once the circle was "finished". The grid gives the outline: its outermost columns
// and rows are the corners, with the radius of the smaller of the two sides.
std::vector<float> distinct(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  std::vector<float> kept;
  for (const float v : values)
    if (kept.empty() || v - kept.back() > 0.25F) kept.push_back(v);
  return kept;
}

// The gap between the edge and the next line of the grid, if it fits within half of the background (a
// corner); otherwise the edge has no corner on that side.
float corner(const std::vector<float>& lines, bool from_start) {
  const float span = lines.back() - lines.front();
  const float gap = from_start ? lines[1] - lines.front() : lines.back() - lines[lines.size() - 2];
  return gap <= span * 0.5F + 0.25F ? gap : 0.0F;
}

std::optional<std::vector<ImVec2>> grid_outline(const std::vector<ImVec2>& points) {
  std::vector<float> xs;
  std::vector<float> ys;
  for (const ImVec2 p : points) {
    xs.push_back(p.x);
    ys.push_back(p.y);
  }
  xs = distinct(std::move(xs));
  ys = distinct(std::move(ys));
  if (xs.size() < 3 || xs.size() > 4 || ys.size() < 2 || ys.size() > 4) return std::nullopt;
  const float left = corner(xs, true);
  const float right = corner(xs, false);
  const float top = ys.size() > 2 ? corner(ys, true) : 0.0F;
  const float bottom = ys.size() > 2 ? corner(ys, false) : 0.0F;
  const ImVec2 min{xs.front(), ys.front()};
  const ImVec2 max{xs.back(), ys.back()};
  // Clockwise on screen: top left, top right, bottom right, bottom left.
  const std::array<std::pair<ImVec2, float>, 4> corners{{
      {{min.x, min.y}, std::min(left, top)},
      {{max.x, min.y}, std::min(right, top)},
      {{max.x, max.y}, std::min(right, bottom)},
      {{min.x, max.y}, std::min(left, bottom)},
  }};
  constexpr int kSteps = 6;
  std::vector<ImVec2> outline;
  for (std::size_t k = 0; k < corners.size(); ++k) {
    const auto [at, radius] = corners[k];
    if (radius < 0.5F) {
      outline.push_back(at);
      continue;
    }
    const float sx = at.x == min.x ? 1.0F : -1.0F;
    const float sy = at.y == min.y ? 1.0F : -1.0F;
    const ImVec2 center{at.x + sx * radius, at.y + sy * radius};
    const float start = std::numbers::pi_v<float> * (1.0F + 0.5F * static_cast<float>(k));
    for (int i = 0; i <= kSteps; ++i) {
      const float a = start + 0.5F * std::numbers::pi_v<float> * static_cast<float>(i) / kSteps;
      outline.emplace_back(center.x + radius * std::cos(a), center.y + radius * std::sin(a));
    }
  }
  return outline;
}

// --- The circle slipped under the text ---

// The circle of radius grown × (distance to the farthest corner), clipped to shape, drawn at the end of the
// list then moved right after the background's last index: it inherits its clipping and its texture.
void insert_ink(ImDrawList& list, const std::vector<ImVec2>& shape, ImVec2 from, float grown, ImU32 color,
                int after_cmd, int after_idx) {
  float reach = 0.0F;
  for (const ImVec2 p : shape) reach = std::max(reach, std::hypot(p.x - from.x, p.y - from.y));
  const float radius = reach * grown;
  if (radius < 0.5F) return;
  constexpr int kSegments = 48;
  std::vector<ImVec2> circle(kSegments);
  for (int i = 0; i < kSegments; ++i) {
    const float a = 2.0F * std::numbers::pi_v<float> * static_cast<float>(i) / kSegments;
    circle[static_cast<std::size_t>(i)] =
        ImVec2(from.x + radius * std::cos(a), from.y + radius * std::sin(a));
  }
  const float sense = signed_area(shape) >= 0.0F ? 1.0F : -1.0F;
  if (sense < 0.0F) std::reverse(circle.begin(), circle.end());
  const std::vector<ImVec2> ink = clip_convex(std::move(circle), shape, sense);
  if (ink.size() < 3) return;

  // Enough room in the command's 16-bit indices, without opening another one.
  if (list._VtxCurrentIdx + ink.size() * 2 + 8 >= (1U << 16)) return;
  const int commands = list.CmdBuffer.Size;
  const int idx_before = list.IdxBuffer.Size;
  list.AddConvexPolyFilled(ink.data(), static_cast<int>(ink.size()), color);
  if (list.CmdBuffer.Size != commands) return;
  const int added = list.IdxBuffer.Size - idx_before;
  if (added == 0) return;
  ImDrawCmd& last = list.CmdBuffer.back();
  ImDrawCmd& target = list.CmdBuffer[after_cmd];
  // The added indices count from the last command's base; they move to the target's.
  const auto shift = static_cast<int>(last.VtxOffset) - static_cast<int>(target.VtxOffset);
  for (int i = idx_before; i < list.IdxBuffer.Size; ++i)
    list.IdxBuffer[i] = static_cast<ImDrawIdx>(static_cast<int>(list.IdxBuffer[i]) + shift);
  std::rotate(list.IdxBuffer.begin() + after_idx + 1, list.IdxBuffer.begin() + idx_before,
              list.IdxBuffer.end());
  last.ElemCount -= static_cast<unsigned>(added);
  target.ElemCount += static_cast<unsigned>(added);
  for (int c = after_cmd + 1; c < list.CmdBuffer.Size; ++c)
    list.CmdBuffer[c].IdxOffset += static_cast<unsigned>(added);
}

// The background's colour at the same place in the previous frame; without a background found, the style's
// (transparent for a list line).
ImU32 rest_color(const Ink& ink, const ImGuiWindow* window, const std::vector<ImVec2>& shape) {
  if (const auto before = seen().find(window); before != seen().end()) {
    const auto at = [&](ImVec2 p) -> std::optional<ImU32> {
      for (const ImDrawVert& vertex : before->second)
        if ((vertex.col & IM_COL32_A_MASK) != 0 && std::abs(vertex.pos.x - p.x) < 0.25F &&
            std::abs(vertex.pos.y - p.y) < 0.25F)
          return vertex.col;
      return std::nullopt;
    };
    const std::optional<ImU32> first = at(shape.front());
    if (first && at(shape[shape.size() / 2]) == first) return *first;
  }
  return ink.rest_color;
}

// A background of the ink kind, vertices first to last: it goes back to rest, the circle grows over it.
void spread_shape(ImDrawList& list, const Ink& ink, std::optional<ImU32>& rest, const ImGuiWindow* window,
                  ImVec2 from, float grown, int first, int last) {
  std::vector<ImVec2> shape;
  for (int v = first; v <= last; ++v)
    if (list.VtxBuffer[v].col == ink.mark) shape.push_back(list.VtxBuffer[v].pos);
  if (shape.size() < 3) return;
  if (!rest) rest = rest_color(ink, window, shape);
  const std::vector<ImVec2> outline = grid_outline(shape).value_or(shape);
  // The anti-aliasing fringe follows each vertex of the background, in the same colour, transparent. A
  // background with textured corners has no fringe: the next vertex is already the text's, which must not go
  // under the circle.
  const bool fringe = last + 1 < list.VtxBuffer.Size && list.VtxBuffer[last + 1].col == opaque_bits(ink.mark);
  const int end = last + (fringe ? 2 : 1);
  for (int v = first; v < end; ++v) {
    ImU32& col = list.VtxBuffer[v].col;
    if (col == ink.mark)
      col = *rest;
    else if (col == opaque_bits(ink.mark))
      col = opaque_bits(*rest);
  }
  int after_cmd = -1;
  int after_idx = -1;
  for (int c = 0; c < list.CmdBuffer.Size; ++c) {
    const ImDrawCmd& command = list.CmdBuffer[c];
    for (unsigned i = command.IdxOffset; i < command.IdxOffset + command.ElemCount; ++i) {
      const auto v = static_cast<int>(list.IdxBuffer[static_cast<int>(i)] + command.VtxOffset);
      if (v >= first && v < end) {
        after_cmd = c;
        after_idx = static_cast<int>(i);
      }
    }
  }
  if (after_cmd >= 0) insert_ink(list, outline, from, grown, ink.real, after_cmd, after_idx);
}

// The backgrounds of the ink kind in the list, each one apart: marked vertices that follow each other (one in
// two with anti-aliasing) make a shape; a gap, another one.
void spread_in(ImDrawList& list, const Ink& ink, std::optional<ImU32>& rest, const ImGuiWindow* window,
               ImVec2 from, float grown) {
  std::vector<std::pair<int, int>> runs;
  const int count = list.VtxBuffer.Size;  // the circle adds vertices, in its colour, never marked
  for (int v = 0; v < count; ++v) {
    if (list.VtxBuffer[v].col != ink.mark) continue;
    if (runs.empty() || v - runs.back().second > 2) {
      runs.emplace_back(v, v);
    } else {
      runs.back().second = v;
    }
  }
  for (const auto& [first, last] : runs) spread_shape(list, ink, rest, window, from, grown, first, last);
}

}  // namespace

void mark_hover_colors(ImGuiStyle& style) {
  inks().clear();
  // ImGuiCol_COUNT: transparent, an unselected list line has no background.
  constexpr std::array<std::pair<ImGuiCol, ImGuiCol>, 4> kStyled{{
      {ImGuiCol_ButtonHovered, ImGuiCol_Button},
      {ImGuiCol_FrameBgHovered, ImGuiCol_FrameBg},
      {ImGuiCol_HeaderHovered, ImGuiCol_COUNT},
      {ImGuiCol_TabHovered, ImGuiCol_Tab},
  }};
  for (const auto& [hovered, rest] : kStyled) {
    const ImU32 real = ImGui::ColorConvertFloat4ToU32(style.Colors[hovered]);
    const ImU32 rest_color =
        rest == ImGuiCol_COUNT ? opaque_bits(real) : ImGui::ColorConvertFloat4ToU32(style.Colors[rest]);
    // ColorConvertU32ToFloat4 then GetColorU32 give the mark back to the bit (style alpha at 1).
    style.Colors[hovered] = ImGui::ColorConvertU32ToFloat4(register_ink(real, rest_color, false));
  }
}

ImVec4 inked(ImVec4 hovered) {
  const ImU32 real = ImGui::ColorConvertFloat4ToU32(hovered);
  return ImGui::ColorConvertU32ToFloat4(register_ink(real, real, true));
}

void spread_hover_ink(std::int64_t now_us) {
  const ImGuiContext& g = *GImGui;
  Spread& state = spread();
  const ImGuiWindow* window = g.HoveredWindow;
  // Not in a popup window (combo box list, track menu): the pointer moves there from one line to the next,
  // each one restarted its circle from the entry point and the rest colour was read on the neighbouring line,
  // which shares its edges; these lists keep ImGui's immediate hover.
  const bool popup = window != nullptr && (window->RootWindow->Flags & ImGuiWindowFlags_Popup) != 0;
  if (g.HoveredId == 0 || window == nullptr || popup) {
    state.id = 0;
  } else {
    if (g.HoveredId != state.id) state = Spread{.id = g.HoveredId, .from = g.IO.MousePos, .start_us = now_us};
    const float grown = tween(state.start_us, kSpreadUs, now_us, ease_enter);
    // Covered, the control keeps ImGui's colour: its mark cannot be seen.
    if (grown < 1.0F) {
      note_motion();
      for (std::size_t k = 0; k < inks().size(); ++k)
        spread_in(*window->DrawList, inks()[k], state.rest[k], window, state.from, grown);
    }
  }
  // A window gone (a closed popup, a tooltip) leaves its entry: forgotten, the map no longer grows with them.
  std::erase_if(seen(), [&](const auto& entry) {
    return std::ranges::none_of(g.Windows, [&](const ImGuiWindow* each) {
      return each == entry.first && each->Active && !each->Hidden;
    });
  });
  for (const ImGuiWindow* each : g.Windows)
    if (each->Active && !each->Hidden)
      seen()[each].assign(each->DrawList->VtxBuffer.begin(), each->DrawList->VtxBuffer.end());
}

}  // namespace kirari::app::play
