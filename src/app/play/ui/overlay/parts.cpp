// The pieces of the playback bars (parts.h).
#include "app/play/ui/overlay/parts.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <format>
#include <iterator>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/glass_windows.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/window_motion.h"
#include "app/play/ui/window_tip.h"

namespace kirari::app::play::overlay {
namespace {

// A colour at the bar's opacity, whatever ImGui's own.
ImU32 tint(const Overlay& o, ImVec4 color, float alpha = 1.0F) {
  color.w *= o.pen.opacity * alpha;
  return ImGui::ColorConvertFloat4ToU32(color);
}

}  // namespace

// --- Zones ---

void begin_zone(Overlay& o, const char* id, ImVec2 min, ImVec2 max) {
  ImGui::SetNextWindowPos(min);
  ImGui::SetNextWindowSize({std::max(max.x - min.x, 1.0F), std::max(max.y - min.y, 1.0F)});
  ImGui::PushStyleVar(ImGuiStyleVar_Alpha, o.pen.opacity);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, {1.0F, 1.0F});
  constexpr ImGuiWindowFlags kFlags =
      ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoMove |
      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
      ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollWithMouse;
  ImGui::Begin(id, nullptr, kFlags);
  ImGui::PopStyleVar(2);  // margins: only the bar's window, not its menus
  o.pen.list = ImGui::GetWindowDrawList();
}

void end_zone(Overlay& o, bool holds) {
  o.held = o.held || (holds && ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem)) ||
           ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
  const ImGuiWindow* window = ImGui::GetCurrentWindow();
  ImGui::End();
  ImGui::PopStyleVar();
  // The bar rises a little when appearing, and comes down when fading out.
  transform_window(window, {}, 1.0F, {0.0F, (1.0F - o.pen.opacity) * o.px(14.0F)});
  o.pen.list = ImGui::GetBackgroundDrawList();
}

// --- Shades and panels ---

void shade(const Overlay& o, float top, float bottom, std::initializer_list<ShadeStop> stops) {
  ImDrawList* list = ImGui::GetBackgroundDrawList();
  for (const auto* stop = stops.begin(); stop != stops.end() && std::next(stop) != stops.end(); ++stop) {
    const ShadeStop& next = *std::next(stop);
    const ImU32 above = icons::black(stop->dark * o.pen.opacity);
    const ImU32 below = icons::black(next.dark * o.pen.opacity);
    list->AddRectFilledMultiColor({0.0F, std::round(top + (bottom - top) * stop->at)},
                                  {o.screen.x, std::round(top + (bottom - top) * next.at)}, above, above,
                                  below, below);
  }
}

namespace {

// A shade as a mesh of rings that fades between them: no banding, unlike shapes laid one on the other.
// point(ring, side) and dark(ring) from the inside out.
template <class Point, class Dark>
void shade_rings(ImDrawList* list, int rings, int sides, Point&& point, Dark&& dark) {
  const ImVec2 uv = list->_Data->TexUvWhitePixel;
  list->PrimReserve(sides * rings * 6, sides * (rings + 1));
  const unsigned base = list->_VtxCurrentIdx;
  for (int ring = 0; ring <= rings; ++ring) {
    const ImU32 color = icons::black(dark(ring));
    for (int side = 0; side < sides; ++side) list->PrimWriteVtx(point(ring, side), uv, color);
  }
  const auto index = [&](int ring, int side) {
    return static_cast<ImDrawIdx>(base + static_cast<unsigned>(ring * sides + side % sides));
  };
  for (int ring = 0; ring < rings; ++ring) {
    for (int k = 0; k < sides; ++k) {
      for (const ImDrawIdx corner : {index(ring, k), index(ring + 1, k), index(ring + 1, k + 1),
                                     index(ring, k), index(ring + 1, k + 1), index(ring, k + 1)})
        list->PrimWriteIdx(corner);
    }
  }
}

// The soft shadow of a rounded panel, from its edge outwards: the panel lets the video through, nothing is
// drawn under it. It falls a little lower than the panel.
void panel_shadow(const Overlay& o, ImDrawList* list, ImVec2 min, ImVec2 max, float round, float reach) {
  constexpr int kRings = 6;
  constexpr int kCorner = 12;  // points of a corner
  const auto point = [&](int ring, int side) {
    const float out = static_cast<float>(ring) / kRings;
    const int corner = side / kCorner;  // clockwise from the bottom right
    const float a = (static_cast<float>(corner) + static_cast<float>(side % kCorner) / (kCorner - 1)) *
                    std::numbers::pi_v<float> * 0.5F;
    const ImVec2 centre{corner == 0 || corner == 3 ? max.x - round : min.x + round,
                        corner <= 1 ? max.y - round : min.y + round};
    const float radius = round + reach * out;
    return ImVec2(centre.x + std::cos(a) * radius, centre.y + std::sin(a) * radius + reach * 0.15F * out);
  };
  shade_rings(list, kRings, 4 * kCorner, point, [&](int ring) {
    const float left = 1.0F - static_cast<float>(ring) / kRings;
    return 0.34F * left * left * o.pen.opacity;
  });
}

}  // namespace

void round_shade(const Overlay& o, ImVec2 centre, ImVec2 radius, float dark) {
  constexpr int kRings = 8;
  constexpr int kSides = 48;
  const auto point = [&](int ring, int side) {
    const float out = static_cast<float>(ring) / kRings;
    const float a = 2.0F * std::numbers::pi_v<float> * static_cast<float>(side) / kSides;
    return ImVec2(centre.x + std::cos(a) * radius.x * out, centre.y + std::sin(a) * radius.y * out);
  };
  shade_rings(ImGui::GetBackgroundDrawList(), kRings, kSides, point, [&](int ring) {
    const float left = 1.0F - static_cast<float>(ring) / kRings;
    return dark * left * left * (3.0F - 2.0F * left) * o.pen.opacity;
  });
}

void draw_panel(const Overlay& o, ImDrawList* list, ImVec2 min, ImVec2 max, const Panel& panel) {
  const float round = std::min(o.px(panel.round), (max.y - min.y) * 0.5F);
  if (panel.pane != nullptr && panel.pane->on())
    return play::draw_pane(list, *panel.pane, min, max, round, o.pen.opacity);
  if (panel.shadow > 0.0F) panel_shadow(o, list, min, max, round, o.px(panel.shadow));
  list->AddRectFilled(min, max, tint(o, panel.fill), round);
  if (panel.edge.w <= 0.0F) return;
  const float thick = std::max(1.0F, std::round(o.pen.scale));
  const int first = list->VtxBuffer.Size;
  const float half = thick * 0.5F;
  list->AddRect({min.x + half, min.y + half}, {max.x - half, max.y - half}, tint(o, panel.edge), round - half,
                ImDrawFlags_None, thick);
  if (!panel.lit) return;
  for (int v = first; v < list->VtxBuffer.Size; ++v) {
    ImDrawVert& vertex = list->VtxBuffer[v];
    const float t = std::clamp((vertex.pos.y - min.y) / (max.y - min.y), 0.0F, 1.0F);
    const float light = std::abs(2.0F * t - 1.0F);
    const auto alpha = static_cast<float>((vertex.col & IM_COL32_A_MASK) >> IM_COL32_A_SHIFT);
    const auto lit = static_cast<ImU32>(alpha * (0.30F + 0.70F * light * light));
    vertex.col = (vertex.col & ~IM_COL32_A_MASK) | (lit << IM_COL32_A_SHIFT);
  }
}

// --- Texts ---

float text_height(const TextLook& look) {
  return ImGui::GetFontSize() * look.size;
}

float text_width(std::string_view text, const TextLook& look) {
  ImFont* font = look.strong ? theme::strong_font() : ImGui::GetFont();
  return font->CalcTextSizeA(text_height(look), FLT_MAX, 0.0F, text.data(), text.data() + text.size()).x;
}

float draw_text(const Overlay& o, ImVec2 left_middle, std::string_view text, const TextLook& look,
                std::optional<ImVec4> color) {
  if (text.empty()) return 0.0F;
  ImFont* font = look.strong ? theme::strong_font() : ImGui::GetFont();
  const float size = text_height(look);
  const ImVec2 at{std::round(left_middle.x), std::round(left_middle.y - size * 0.5F)};
  const char* begin = text.data();
  const char* end = begin + text.size();
  if (look.shadow) {
    // Two steps: a tight one that draws the edge of the letters, a wide one that holds them on a bright
    // image.
    o.pen.list->AddText(font, size, {at.x, at.y + o.px(2.0F)}, icons::black(0.22F * o.pen.opacity), begin,
                        end);
    o.pen.list->AddText(font, size, {at.x, at.y + o.px(1.0F)}, icons::black(0.45F * o.pen.opacity), begin,
                        end);
  }
  o.pen.list->AddText(font, size, at, tint(o, color.value_or(ImVec4(1.0F, 1.0F, 1.0F, 1.0F)), look.alpha),
                      begin, end);
  return text_width(text, look);
}

void draw_logo(const Overlay& o, ImVec2 at, float side, float round) {
  if (o.look.logo == nullptr) return;
  const float size = o.px(side);
  const ImVec2 min{std::round(at.x), std::round(at.y)};
  o.pen.list->AddImageRounded(o.look.logo->GetTexRef(), min, {min.x + size, min.y + size}, {0.0F, 0.0F},
                              {1.0F, 1.0F}, icons::white(o.pen.opacity), o.px(round));
}

std::string title_in(const Overlay& o, float room, const TextLook& look) {
  // ellipsize_title measures with the interface's font; the strong one is a little wider.
  const float scale = look.size * (look.strong ? 1.08F : 1.0F);
  return room > 0.0F ? ellipsize_title(o.look.title, room / scale) : std::string();
}

std::string chapter_title(const Overlay& o) {
  const auto chapter = chapter_at(o.view.chapters, o.view.chapter_us());
  return chapter ? o.view.chapters[*chapter].title : std::string();
}

ClockText clock_text(const ControlsView& view, bool remaining_time) {
  const std::string total =
      remaining_time && view.duration_us > 0
          ? "−" + format_clock(remaining_us(view.position_us, view.duration_us), view.duration_us)
          : format_clock(view.duration_us > 0 ? view.duration_us : kNoPts, view.duration_us);  // 0: unknown
  return {.position = format_clock(view.position_us, view.duration_us), .total = total};
}

ClockText widest_clock(const ControlsView& view, bool remaining_time) {
  const auto digit_width = [](char digit) { return ImGui::CalcTextSize(&digit, &digit + 1).x; };
  const char widest = std::ranges::max(std::string_view("0123456789"), {}, digit_width);
  const auto widened = [&](std::string text) {
    std::ranges::replace_if(text, [](char c) { return c >= '0' && c <= '9'; }, widest);
    return text;
  };
  ControlsView end = view;
  if (view.duration_us > 0) end.position_us = view.duration_us;
  const ClockText text = clock_text(end, false);
  return {.position = widened(text.position), .total = (remaining_time ? "−" : "") + widened(text.total)};
}

void clock_button(Overlay& o, ImVec2 min, ImVec2 max) {
  if (o.view.duration_us <= 0 || max.x <= min.x || max.y <= min.y) return;
  ImGui::SetCursorScreenPos(min);
  if (ImGui::InvisibleButton("##clock", {max.x - min.x, max.y - min.y}))
    o.actions.emplace_back(ToggleRemainingTime{});
  tooltip(o.look.remaining_time ? i18n::tr("Show the total duration") : i18n::tr("Show the remaining time"));
}

// --- Tooltips and bubble ---

namespace {

// The bar's tooltips sit above their button, centred, as on YouTube: under the pointer, where ImGui puts
// them, the bottom of the screen pushed them back onto the icon, which they half covered. Near an edge, the
// tooltip aligns with the button; a long one (the next episode's title) then stays inside the window, which
// ImGui does not see to when the place is given. A button at the top of the window has it below.
void beside_item(ImVec2 text) {
  const ImVec2 min = ImGui::GetItemRectMin();
  const ImVec2 max = ImGui::GetItemRectMax();
  const float width = ImGui::GetIO().DisplaySize.x;
  const float middle = (min.x + max.x) * 0.5F;
  const float tip = text.x + 2.0F * ImGui::GetStyle().WindowPadding.x;
  const float tall = text.y + 2.0F * ImGui::GetStyle().WindowPadding.y;
  float left = middle - tip * 0.5F;
  if (middle > width * 0.8F)
    left = max.x - tip;
  else if (middle < width * 0.2F)
    left = min.x;
  left = std::clamp(left, tip_margin(), std::max(tip_margin(), width - tip_margin() - tip));
  const float gap = ImGui::GetFontSize() * 0.25F;
  const bool above = min.y > ImGui::GetIO().DisplaySize.y * 0.25F;
  ImGui::SetNextWindowPos({left, above ? std::max(min.y - gap - tall, 0.0F) : max.y + gap});
}

ImVec2 wrapped_size(const std::string& text, float wrap) {
  return ImGui::CalcTextSize(text.data(), text.data() + text.size(), false, wrap);
}

}  // namespace

void tooltip(std::string_view text) {
  if (!ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) return;
  const std::string shown = localized_spaces(text);  // ":", "%" do not go alone at the start of a line
  beside_item(wrapped_size(shown, tip_room()));
  draw_tip(shown);
}

void settings_tooltip(std::string_view chain_note, float scale) {
  if (!ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) return;
  if (chain_note.empty()) {
    tooltip(i18n::tr("Settings (p)"));
    return;
  }
  const std::string note = localized_spaces(chain_note);
  // The notice under the frame has no button: the way to try the stage again is said here.
  const std::string retry =
      localized_spaces(i18n::tr("Settings > Video > General offers \"Retry\" to prepare the stage again."));
  const float wrap = std::min(360.0F * scale, tip_room());
  const ImVec2 first = wrapped_size(note, wrap);
  const ImVec2 second = wrapped_size(retry, wrap);
  beside_item({std::max(first.x, second.x),
               ImGui::GetTextLineHeight() + first.y + second.y + 2.0F * ImGui::GetStyle().ItemSpacing.y});
  ImGui::BeginTooltip();
  ImGui::TextUnformatted(i18n::tr("Settings (p)"));
  ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + wrap);
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
  ImGui::TextUnformatted(note.c_str());
  ImGui::PopStyleColor();
  ImGui::TextUnformatted(retry.c_str());
  ImGui::PopTextWrapPos();
  ImGui::EndTooltip();
}

void bubble(const Overlay& o, float x, float bottom, std::string_view whole, float min_x, float max_x) {
  ImDrawList* list = ImGui::GetForegroundDrawList();
  const ImVec2 pad{o.px(9.0F), o.px(4.0F)};
  const std::string text = ellipsize(std::string(whole), max_x - min_x - 2.0F * pad.x);
  const ImVec2 size = ImGui::CalcTextSize(text.c_str());
  const float width = size.x + 2.0F * pad.x;
  const float x0 = std::round(std::clamp(x - width * 0.5F, min_x, std::max(min_x, max_x - width)));
  const ImVec2 p0{x0, std::round(bottom - size.y - 2.0F * pad.y)};
  list->AddRectFilled(p0, {x0 + width, bottom}, icons::black(0.82F * o.pen.opacity),
                      std::min(theme::look().frame_round * o.pen.scale, (size.y + 2.0F * pad.y) * 0.5F));
  list->AddText({p0.x + pad.x, p0.y + pad.y}, icons::white(o.pen.opacity), text.c_str());
}

// --- Progress bar ---

namespace {

// The pointer's place on the bar, nothing when ImGui no longer knows the mouse (focus lost, mouse gone).
std::optional<double> valid_pointer(double pointer) {
  if (!ImGui::IsMousePosValid()) return std::nullopt;
  return pointer;
}

// The progress bar held: the mouse moved, or stopped on a target whose seek is still due.
bool drags(const Overlay& o) {
  return ImGui::IsMouseDragging(ImGuiMouseButton_Left, o.px(2.0F)) ||
         o.controls.drag_seek_due(o.now_us, o.view.duration_us);
}

// The thumbnail of the hovered instant, above its bubble, kept within the bar.
void draw_preview(const Overlay& o, std::int64_t at_us, float x, float bubble_bottom, ImVec2 span) {
  const std::optional<PreviewTile> tile = o.look.previews->tile(at_us);
  if (!tile || tile->texture == nullptr) return;
  const ImVec2 size{o.px(kPreviewWidth), o.px(kPreviewWidth) * tile->height / std::max(tile->width, 1.0F)};
  const float bottom = bubble_bottom - ImGui::GetFontSize() - o.px(14.0F);
  const float left = std::clamp(x - size.x * 0.5F, span.x, std::max(span.x, span.y - size.x));
  ImDrawList* list = ImGui::GetForegroundDrawList();
  const float round = o.px(std::min(theme::look().popup_round, 10.0F));
  const float rim = o.px(2.0F);
  const ImVec2 p0{left, bottom - size.y};
  const ImVec2 p1{left + size.x, bottom};
  list->AddRectFilled({p0.x - rim, p0.y - rim}, {p1.x + rim, p1.y + rim}, icons::black(0.82F * o.pen.opacity),
                      round + rim);
  list->AddImageRounded(tile->texture->GetTexRef(), p0, p1, {0.0F, 0.0F}, {tile->u1, tile->v1},
                        icons::white(o.pen.opacity), round);
}

}  // namespace

Seek take_seek(Overlay& o, ImVec2 span, float y, float tall) {
  const ImGuiIO& io = ImGui::GetIO();
  ImGui::SetCursorScreenPos({span.x, y - tall * 0.5F});
  ImGui::InvisibleButton("##seek", {std::max(span.y - span.x, 1.0F), tall});
  const bool hovered = ImGui::IsItemHovered();
  const bool active = ImGui::IsItemActive();
  const double pointer =
      std::clamp(static_cast<double>((io.MousePos.x - span.x) / std::max(span.y - span.x, 1.0F)), 0.0, 1.0);
  const bool seekable = o.view.duration_us > 0;
  if (seekable) {
    if (ImGui::IsItemActivated()) {
      o.controls.press(pointer);
    } else if (active && drags(o)) {
      if (auto seek = o.controls.drag_to(pointer, o.view.duration_us, o.now_us))
        o.actions.emplace_back(Command{*seek});
    }
    if (ImGui::IsItemDeactivated() && o.controls.dragging())
      o.actions.emplace_back(Command{o.controls.release(valid_pointer(pointer), o.view.duration_us)});
  }
  const bool lit = (hovered || active) && seekable;
  const ButtonMotion& feel = o.controls.buttons().follow(ImGui::GetID("##seek"), lit, active && seekable,
                                                         false, io.DeltaTime, o.now_us);
  o.held = o.held || active || o.controls.dragging();
  return {.span = span,
          .y = y,
          .played = static_cast<float>(
              o.controls.drag_fraction().value_or(fraction_of(o.view.position_us, o.view.duration_us))),
          .pointer = static_cast<float>(pointer),
          .lit = lit,
          .hover = std::max(feel.hover.value, 0.0F),
          .press = feel.press.value};
}

ImVec4 chapter_color(ChapterKind kind) {
  switch (kind) {
    case ChapterKind::Opening:
      return theme::rgb(0x4FD1BF);
    case ChapterKind::Ending:
      return theme::rgb(0xBF8CFF);
    case ChapterKind::Preview:
      return theme::rgb(0xFFFFFF);
    case ChapterKind::Other:
      break;
  }
  return {};
}

namespace {

void draw_knob(const Overlay& o, const Seek& seek, const RailLook& rail) {
  ImDrawList* list = o.pen.list;
  const float size = o.px(rail.knob + (rail.knob_lit - rail.knob) * std::min(seek.hover, 1.15F) +
                          2.0F * std::max(seek.press, 0.0F));
  if (size < 1.0F) return;
  const ImVec2 middle{seek.x_of(seek.played), seek.y};
  if (rail.knob_width > rail.knob) {
    const float wide = size * rail.knob_width / std::max(rail.knob, 1.0F);
    const float x = std::clamp(middle.x, seek.span.x + wide * 0.5F, seek.span.y - wide * 0.5F);
    list->AddRectFilled({x - wide * 0.5F, seek.y - size * 0.5F}, {x + wide * 0.5F, seek.y + size * 0.5F},
                        tint(o, rail.knob_color), size * 0.5F);
    return;
  }
  if (rail.knob_edge > 0.0F || rail.inner > 0.0F)
    list->AddCircleFilled({middle.x, middle.y + o.px(1.0F)}, size * 0.5F + o.px(0.5F),
                          icons::black(0.35F * o.pen.opacity));
  list->AddCircleFilled(middle, size * 0.5F, tint(o, rail.knob_color));
  if (rail.knob_edge > 0.0F)
    list->AddCircle(middle, size * 0.5F - o.px(rail.knob_edge) * 0.5F, tint(o, rail.edge_color), 0,
                    o.px(rail.knob_edge));
  if (rail.inner > 0.0F)
    list->AddCircleFilled(middle, o.px(rail.inner) * 0.5F * (1.0F + 0.16F * seek.hover - 0.2F * seek.press),
                          tint(o, rail.played));
}

}  // namespace

void draw_rail(const Overlay& o, const Seek& seek, const RailLook& rail) {
  ImDrawList* list = o.pen.list;
  const float thick = o.px(rail.thick + (rail.thick_lit - rail.thick) * std::min(seek.hover, 1.2F));
  const float top = seek.y - thick * 0.5F;
  const float bottom = seek.y + thick * 0.5F;
  const float round = rail.round ? thick * 0.5F : 0.0F;
  const float gap = o.px(rail.gap) * 0.5F;
  const float played = seek.x_of(seek.played);
  const float pointer = seek.lit ? seek.x_of(seek.pointer) : seek.span.x;
  each_chapter(o.view, [&](float from, float to, ChapterKind kind) {
    const bool first = from <= 0.0F;
    const bool last = to >= 1.0F;
    float left = seek.x_of(from);
    float right = seek.x_of(to);
    // Two chapters a pixel apart keep a mark each.
    const float cut = std::min(gap, (right - left) * 0.3F);
    if (!first) left += cut;
    if (!last) right -= cut;
    const ImDrawFlags corners =
        (first || rail.round_parts ? ImDrawFlags_RoundCornersLeft : ImDrawFlags_None) |
        (last || rail.round_parts ? ImDrawFlags_RoundCornersRight : ImDrawFlags_None);
    const auto part = [&](float a, float b, ImVec4 color, ImDrawFlags flags) {
      a = std::max(a, left);
      b = std::min(b, right);
      if (b > a && color.w > 0.0F)
        list->AddRectFilled({a, top}, {b, bottom}, tint(o, color),
                            flags == ImDrawFlags_None ? 0.0F : std::min(round, (b - a) * 0.5F),
                            flags == ImDrawFlags_None ? ImDrawFlags_RoundCornersNone : flags);
    };
    const bool tinted = rail.kinds && kind != ChapterKind::Other;
    const ImVec4 hue = chapter_color(kind);
    // The preview is white like the rest: a little brighter.
    part(left, right,
         tinted ? theme::with_alpha(hue, kind == ChapterKind::Preview ? 0.55F : 0.61F) : rail.rest, corners);
    if (pointer > played) part(played, pointer, rail.ghost, ImDrawFlags_None);
    const bool whole = played >= right;
    part(left, played, tinted ? hue : rail.played,
         whole ? corners : corners & ~ImDrawFlags_RoundCornersRight);
    if (rail.gap <= 0.0F && rail.cut.w > 0.0F && !first)
      list->AddRectFilled({left - o.px(1.0F), top}, {left + o.px(1.0F), bottom}, tint(o, rail.cut));
  });
  draw_knob(o, seek, rail);
}

void draw_seek_hint(const Overlay& o, const Seek& seek, float bottom) {
  if (!seek.lit) return;
  const float shown = o.controls.dragging() ? seek.played : seek.pointer;
  const std::int64_t shown_us = time_at(shown, o.view.duration_us);
  std::string text = format_clock(shown_us, o.view.duration_us);
  if (const auto chapter = chapter_at(o.view.chapters, shown_us);
      chapter && !o.view.chapters[*chapter].title.empty())
    text += " · " + o.view.chapters[*chapter].title;
  // Kept in the window rather than in the bar, which some themes lay narrower.
  const ImVec2 edges{std::min(seek.span.x, o.px(18.0F)), std::max(seek.span.y, o.screen.x - o.px(18.0F))};
  bubble(o, seek.x_of(shown), bottom, text, edges.x, edges.y);
  if (o.look.previews != nullptr) draw_preview(o, shown_us, seek.x_of(shown), bottom, edges);
}

// --- Volume ---

float sound_open() {
  return std::clamp(ImGui::GetStateStorage()->GetFloat(ImGui::GetID("##sound_open")), 0.0F, 1.0F);
}

void follow_sound(Overlay& o, ImVec2 min, ImVec2 max) {
  const ImGuiID opened = ImGui::GetID("##sound_open");
  const bool over = ImGui::IsMouseHoveringRect(min, max) || ImGui::GetActiveID() == ImGui::GetID("##volume");
  const ButtonMotion& feel =
      o.controls.buttons().follow(opened, over, false, false, ImGui::GetIO().DeltaTime, o.now_us);
  ImGui::GetStateStorage()->SetFloat(opened, feel.hover.value);
}

float volume_level(const Controls& controls) {
  return controls.muted() ? 0.0F : controls.volume() / kMaxVolume;
}

void volume_slider(Overlay& o, ImVec2 left_middle, float width, float tall, const VolumeLook& look,
                   float shown) {
  if (shown <= 0.02F) return;
  const ImGuiIO& io = ImGui::GetIO();
  const float open = std::min(shown, 1.0F);
  const float x0 = left_middle.x;
  const float y = left_middle.y;
  // The knob stays inside the slider's width, whatever its size.
  const float half = o.px(std::max(look.knob, look.knob_width)) * 0.5F;
  const float from = x0 + half;
  const float reach = std::max(width * open - 2.0F * half, 1.0F);
  ImGui::SetCursorScreenPos({x0, y - tall * 0.5F});
  ImGui::InvisibleButton("##volume", {std::max(width * open, 1.0F), tall});
  if (ImGui::IsItemActive()) {
    const float wanted = std::clamp((io.MousePos.x - from) / reach, 0.0F, 1.0F) * kMaxVolume;
    if (std::abs(wanted - o.controls.volume()) > 0.004F || o.controls.muted())
      o.actions.emplace_back(Command{o.controls.set_volume(wanted)});
  }
  const bool lit = ImGui::IsItemHovered() || ImGui::IsItemActive();
  const ButtonMotion& feel = o.controls.buttons().follow(ImGui::GetItemID(), lit, ImGui::IsItemActive(),
                                                         false, io.DeltaTime, o.now_us);
  o.held = o.held || ImGui::IsItemActive();
  const float x = from + reach * volume_level(o.controls);
  const float thick = o.px(look.thick + 0.6F * std::max(feel.hover.value, 0.0F));
  ImDrawList* list = o.pen.list;
  list->AddRectFilled({from, y - thick * 0.5F}, {from + reach, y + thick * 0.5F}, tint(o, look.rest, open),
                      thick * 0.5F);
  list->AddRectFilled({from, y - thick * 0.5F}, {x, y + thick * 0.5F}, tint(o, look.filled, open),
                      thick * 0.5F);
  if (look.unity) {
    const float unity = from + reach / kMaxVolume;  // 100 % marker
    const float mark = thick * 0.5F + o.px(3.0F);
    list->AddLine({unity, y - mark}, {unity, y + mark}, tint(o, ImVec4(1.0F, 1.0F, 1.0F, 0.45F), open),
                  std::max(1.0F, o.pen.scale));
  }
  const float radius = o.px(look.knob) * 0.5F * (1.0F + 0.12F * feel.hover.value + 0.10F * feel.press.value);
  if (look.knob_width > look.knob) {
    const float wide = radius * look.knob_width / look.knob;
    list->AddRectFilled({x - wide, y - radius}, {x + wide, y + radius}, tint(o, look.knob_color, open),
                        radius);
  } else {
    list->AddCircleFilled({x, y}, radius, tint(o, look.knob_color, open));
  }
  if (look.knob_edge > 0.0F)
    list->AddCircle({x, y}, radius - o.px(look.knob_edge) * 0.5F, tint(o, look.edge_color, open), 0,
                    o.px(look.knob_edge));
  if (look.inner > 0.0F) list->AddCircleFilled({x, y}, o.px(look.inner) * 0.5F, tint(o, look.filled, open));
  if (!lit) return;
  const std::string percent = o.controls.muted()
                                  ? std::string(i18n::tr("Muted"))
                                  : std::format("{} %", std::lround(o.controls.volume() * 100.0F));
  bubble(o, x, y - std::max(radius, thick) - o.px(6.0F), percent, o.px(8.0F), o.screen.x - o.px(8.0F));
}

}  // namespace kirari::app::play::overlay
