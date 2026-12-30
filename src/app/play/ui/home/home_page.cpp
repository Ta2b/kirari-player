// The pieces of the home pages, and the window that holds them (home_page.h).
#include "app/play/ui/home/home_page.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/controls_icons.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/window_tip.h"
#include "core/utf8_path.h"

namespace kirari::app::play::home {
namespace {

ImU32 paint(ImVec4 color) {
  return ImGui::GetColorU32(color);
}

// × the interface's font.
float share_of(float css) {
  return css / (theme::current() == UiTheme::Salon ? 16.5F : 14.0F);
}

ImFont* font_of(const Type& type) {
  return type.strong ? theme::strong_font() : ImGui::GetFont();
}

struct Pixels {
  ImVec2 min;
  ImVec2 max;
};
Pixels pixels(const Page& p, const Rect& r) {
  const ImVec2 min = p.at(r.x, r.y);
  const ImVec2 max = p.at(r.right(), r.bottom());
  return {.min = {std::round(min.x), std::round(min.y)}, .max = {std::round(max.x), std::round(max.y)}};
}

void place(Page& p, const Rect& r) {
  p.bottom = std::max(p.bottom, r.bottom());
}

// The part of an image that fills a place of another shape.
void cover(Page& p, ImTextureData* texture, float aspect, const Rect& r, float round, ImDrawFlags corners) {
  const Pixels px = pixels(p, r);
  const float wanted = r.w / std::max(r.h, 1.0F);
  ImVec2 from{0.0F, 0.0F};
  ImVec2 to{1.0F, 1.0F};
  if (wanted < aspect) {
    from.x = (1.0F - wanted / aspect) * 0.5F;
    to.x = 1.0F - from.x;
  } else {
    from.y = (1.0F - aspect / wanted) * 0.5F;
    to.y = 1.0F - from.y;
  }
  p.list->AddImageRounded(texture->GetTexRef(), px.min, px.max, from, to, IM_COL32_WHITE, round * p.unit,
                          corners);
}

// "Remove from the list" and "Clear history", confirmed by a second click.
void forget_menu(Page& p, std::size_t index) {
  if (!ImGui::BeginPopupContextItem("##forget")) return;
  if (ImGui::Selectable(i18n::tr("Remove from the list"))) p.view.forget_recent = index;
  if (!p.view.confirm_forget_all) {
    if (ImGui::Selectable(i18n::tr("Clear history"), false, ImGuiSelectableFlags_NoAutoClosePopups))
      p.view.confirm_forget_all = true;
  } else {
    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
    if (ImGui::Selectable(i18n::tr("Clear all positions?"))) {
      p.view.forget_all = true;
      p.view.confirm_forget_all = false;
    }
    ImGui::PopStyleColor();
  }
  ImGui::EndPopup();
}

// Why the video that was chosen does not play, at the bottom of the window whatever the scroll.
void draw_problem(const Page& p) {
  if (p.view.problem.empty()) return;
  const float pad = 16.0F * p.unit;
  const float room = std::min((p.room.w - 32.0F) * p.unit - 2.0F * pad - 28.0F * p.unit, 640.0F * p.unit);
  const ImVec2 text = ImGui::CalcTextSize(p.view.problem.c_str(), nullptr, false, room);
  const ImVec2 size{text.x + 2.0F * pad + 28.0F * p.unit, text.y + 1.5F * pad};
  const ImVec2 min{std::round((p.room.x + p.room.w * 0.5F) * p.unit - size.x * 0.5F),
                   std::round(p.height * p.unit - size.y - 20.0F * p.unit)};
  const ImVec2 max{min.x + size.x, min.y + size.y};
  const float round = std::min(theme::look().popup_round * p.unit, size.y * 0.5F);
  const theme::Palette& c = theme::colors();
  p.list->AddRectFilled(min, max, paint(theme::with_alpha(c.popup.w < 0.5F ? c.window : c.popup, 1.0F)),
                        round);
  p.list->AddRect(min, max, paint(theme::with_alpha(c.warn, 0.7F)), round, ImDrawFlags_None,
                  std::max(1.0F, p.unit));
  draw_icon(p.list, Icon::Warning, {min.x + pad + 8.0F * p.unit, (min.y + max.y) * 0.5F}, 20.0F * p.unit,
            paint(c.warn));
  p.list->AddText(ImGui::GetFont(), ImGui::GetFontSize(), {min.x + pad + 28.0F * p.unit, min.y + pad * 0.75F},
                  paint(c.text), p.view.problem.c_str(), nullptr, room);
}

void draw_page(Page& p) {
  switch (theme::current()) {
    case UiTheme::Classic:
      return classic(p);
    case UiTheme::Fluent:
      return fluent(p);
    case UiTheme::Material:
      return material(p);
    case UiTheme::Minimal:
      return minimal(p);
    case UiTheme::Adwaita:
      return adwaita(p);
    case UiTheme::Salon:
      return salon(p);
    case UiTheme::MacOS:
    case UiTheme::Glass:
      return glass(p);
    case UiTheme::Breeze:
      return breeze(p);
  }
}

// Classic has no icon font: the two signs its page needs, as lines.
void line_icon(const Page& p, Icon which, ImVec2 centre, float size, ImVec4 color) {
  if (which == Icon::Close) {
    const float arm = size * 0.32F;
    const float thick = std::max(1.5F * p.unit, 1.0F);
    p.list->AddLine({centre.x - arm, centre.y - arm}, {centre.x + arm, centre.y + arm}, paint(color), thick);
    p.list->AddLine({centre.x - arm, centre.y + arm}, {centre.x + arm, centre.y - arm}, paint(color), thick);
  } else if (which == Icon::Play) {
    icons::icon_play({.list = p.list, .scale = p.unit, .opacity = color.w}, centre, size);
  }
}

// Where the menu leaves the page: beside it when the larger of the two places is wide enough, otherwise the
// whole window, the menu over it.
Rect room_beside(ImVec2 screen, float scale, const std::optional<PanelSpan>& settings, bool& behind) {
  behind = settings.has_value();
  const Rect whole{0.0F, 0.0F, screen.x / scale, screen.y / scale};
  if (!settings || theme::current() != UiTheme::Classic) return whole;
  const float left = settings->left;
  const float right = screen.x - settings->right;
  if (std::max(left, right) < kHomeCardRoom * scale) return whole;
  behind = false;
  return left >= right ? Rect{0.0F, 0.0F, left / scale, whole.h}
                       : Rect{settings->right / scale, 0.0F, right / scale, whole.h};
}

}  // namespace

// --- Shapes ---

void fill(Page& p, const Rect& r, ImVec4 color, float round, ImDrawFlags corners) {
  const Pixels px = pixels(p, r);
  p.list->AddRectFilled(px.min, px.max, paint(color), std::min(round, r.h * 0.5F) * p.unit, corners);
}

void outline(Page& p, const Rect& r, ImVec4 color, float round, float thick) {
  const Pixels px = pixels(p, r);
  const float line = std::max(1.0F, std::round(thick * p.unit));
  p.list->AddRect(px.min, px.max, paint(color), std::min(round, r.h * 0.5F) * p.unit, ImDrawFlags_None, line);
}

void fade(Page& p, const Rect& r, float above, float below, float round, ImDrawFlags corners) {
  const Pixels px = pixels(p, r);
  const int first = p.list->VtxBuffer.Size;
  p.list->AddRectFilled(px.min, px.max, IM_COL32_BLACK, round * p.unit, corners);
  // The shape is convex and the slope linear: its opacity on the outline gives it everywhere inside.
  const float opacity = ImGui::GetStyle().Alpha;
  for (int k = first; k < p.list->VtxBuffer.Size; ++k) {
    ImDrawVert& vertex = p.list->VtxBuffer[k];
    const float t = std::clamp((vertex.pos.y - px.min.y) / std::max(px.max.y - px.min.y, 1.0F), 0.0F, 1.0F);
    const float own = static_cast<float>((vertex.col & IM_COL32_A_MASK) >> IM_COL32_A_SHIFT) / 255.0F;
    vertex.col =
        ImGui::ColorConvertFloat4ToU32({0.0F, 0.0F, 0.0F, own * opacity * (above + (below - above) * t)});
  }
}

void draw_logo(Page& p, float x, float y, float side, float round) {
  if (p.logo == nullptr) return;
  const Pixels px = pixels(p, {x, y, side, side});
  p.list->AddImageRounded(p.logo->GetTexRef(), px.min, px.max, {0.0F, 0.0F}, {1.0F, 1.0F}, IM_COL32_WHITE,
                          round * p.unit);
}

void icon(Page& p, Icon which, float x, float y, float size, ImVec4 color) {
  if (theme::icon_font() == nullptr) return line_icon(p, which, p.at(x, y), size * p.unit, color);
  draw_icon(p.list, which, p.at(x, y), size * p.unit, paint(color));
}

// --- Texts ---

float wide(std::string_view text, const Type& type) {
  const float size = ImGui::GetFontSize() * share_of(type.size);
  return font_of(type)->CalcTextSizeA(size, FLT_MAX, 0.0F, text.data(), text.data() + text.size()).x /
         theme::unit();
}

float write(Page& p, float x, float y, std::string_view text, const Type& type) {
  const float size = ImGui::GetFontSize() * share_of(type.size);
  const ImVec2 at = p.at(x, y);
  p.list->AddText(font_of(type), size, {std::round(at.x), std::round(at.y - size * 0.5F)}, paint(type.color),
                  text.data(), text.data() + text.size());
  p.bottom = std::max(p.bottom, y + type.size);
  return wide(text, type);
}

void write_centred(Page& p, float x, float y, std::string_view text, const Type& type) {
  write(p, x - wide(text, type) * 0.5F, y, text, type);
}

std::string cut(const std::string& title, float room, const Type& type) {
  if (wide(title, type) <= room) return title;
  // The cut measures with the interface's font: a strong one is a little wider.
  return ellipsize_title(title, room * theme::unit() / (share_of(type.size) * (type.strong ? 1.08F : 1.0F)));
}

// --- Buttons ---

float push_width(const Push& look, std::string_view label) {
  const float text = label.empty() ? 0.0F : wide(label, {.size = look.text, .strong = look.strong});
  return std::max(2.0F * look.pad + text + look.icon + (label.empty() ? 0.0F : look.gap), look.height);
}

bool push(Page& p, const char* id, float x, float y, const Push& look, std::optional<Icon> sign,
          std::string_view label) {
  const Type type{.size = look.text, .color = look.ink, .strong = look.strong};
  float width = push_width(look, label);
  if (!sign) width -= look.icon + look.gap;
  const Rect r{x, y, width, look.height};
  ImGui::SetCursorScreenPos(p.at(x, y));
  const bool pressed = ImGui::InvisibleButton(id, {width * p.unit, look.height * p.unit});
  const bool over = ImGui::IsItemHovered();
  fill(p, r, over ? look.lit : look.rest, look.round);
  if (look.edge.w > 0.0F) outline(p, r, look.edge, look.round);
  const float text = label.empty() ? 0.0F : wide(label, type);
  float from = x + (width - text - (sign ? look.icon + (label.empty() ? 0.0F : look.gap) : 0.0F)) * 0.5F;
  if (sign) {
    icon(p, *sign, from + look.icon * 0.5F, r.middle(), look.icon, look.ink);
    from += look.icon + look.gap;
  }
  if (!label.empty()) write(p, from, r.middle(), label, type);
  place(p, r);
  return pressed;
}

float open_button(Page& p, float x, float y, const Push& look, std::string_view label) {
  ImGui::BeginDisabled(p.view.dialog_open);
  if (push(p, "##open", x, y, look, Icon::Folder, label)) p.view.open_file = true;
  ImGui::EndDisabled();
  return push_width(look, label);
}

float settings_button(Page& p, float x, float y, const Push& look, std::string_view label) {
  if (push(p, "##settings", x, y, look, Icon::Gear, label)) p.view.show_settings = true;
  if (label.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
    draw_tip(i18n::tr("Settings (p)"));
  return push_width(look, label);
}

// --- Videos ---

Hit video(Page& p, std::size_t index, const Rect& r) {
  HomeView& view = p.view;
  ImGui::PushID(static_cast<int>(index));
  ImGui::SetCursorScreenPos(p.at(r.x, r.y));
  ImGui::SetNextItemAllowOverlap();
  if (ImGui::InvisibleButton("##resume", {std::max(r.w, 1.0F) * p.unit, std::max(r.h, 1.0F) * p.unit}))
    view.open_recent = index;
  const bool chosen = view.chosen_recent == index;
  if (chosen && std::exchange(view.reveal_chosen, false)) ImGui::ScrollToItem();
  const bool over = ImGui::IsItemHovered();
  if (over) {
    // Moved, the pointer takes the choice back from the arrows.
    const ImVec2 moved = ImGui::GetIO().MouseDelta;
    if (moved.x != 0.0F || moved.y != 0.0F) view.chosen_recent.reset();
    if (!view.chosen_recent && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
      draw_tip(core::to_utf8(view.recent[index].file));
  }
  forget_menu(p, index);
  ImGui::PopID();
  place(p, r);
  return {.over = over && !view.chosen_recent, .chosen = chosen};
}

void cross(Page& p, std::size_t index, float x, float y, const Hit& hit, bool dark) {
  constexpr float kSide = 26.0F;
  ImGui::PushID(static_cast<int>(index));
  ImGui::SetCursorScreenPos(p.at(x - kSide * 0.5F, y - kSide * 0.5F));
  if (ImGui::InvisibleButton("##cross", {kSide * p.unit, kSide * p.unit})) p.view.forget_recent = index;
  const bool over = ImGui::IsItemHovered();
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) draw_tip(i18n::tr("Remove from the list"));
  ImGui::PopID();
  if (!over && !hit.over) return;
  const Rect r{x - kSide * 0.5F, y - kSide * 0.5F, kSide, kSide};
  if (dark || over)
    fill(p, r, dark ? theme::rgb(0x000000, over ? 0.86F : 0.62F) : theme::rgb(0xFFFFFF, 0.14F), kSide * 0.5F);
  icon(p, Icon::Close, x, y, 14.0F, theme::rgb(0xFFFFFF, over ? 1.0F : 0.85F));
}

void still(Page& p, std::size_t index, const Rect& r, float round, ImDrawFlags corners) {
  const HomeStills::Still found = p.stills.of(p.videos()[index].file);
  if (found.image != nullptr) return cover(p, found.image, found.aspect, r, round, corners);
  const theme::Palette& c = theme::colors();
  fill(p, r, theme::mix(theme::with_alpha(c.window, 1.0F), theme::with_alpha(c.text, 1.0F), 0.12F), round,
       corners);
  const float size = std::clamp(std::min(r.w, r.h) * 0.36F, 16.0F, 64.0F);
  icon(p, Icon::Play, r.x + r.w * 0.5F, r.middle(), size, theme::with_alpha(c.text, 0.22F));
}

void blurred(Page& p, std::size_t index, const Rect& r, float round) {
  const HomeStills::Still found = p.stills.of(p.videos()[index].file);
  if (found.blurred != nullptr) cover(p, found.blurred, found.aspect, r, round, ImDrawFlags_RoundCornersAll);
}

void progress(Page& p, std::size_t index, const Rect& r, ImVec4 rest, ImVec4 watched, float round) {
  const float share = p.videos()[index].progress;
  if (share < 0.0F) return;
  fill(p, r, rest, round);
  if (share > 0.0F) fill(p, {r.x, r.y, std::max(r.w * share, r.h), r.h}, watched, round);
}

// --- The page ---

void welcome(Page& p, const Push& look, const Push& quiet) {
  const theme::Palette& c = theme::colors();
  const float x = p.room.x + p.room.w * 0.5F;
  const float side = std::clamp(p.height * 0.17F, 56.0F, 128.0F);
  float y = std::max((p.height - side - 210.0F) * 0.5F, 16.0F);
  draw_logo(p, x - side * 0.5F, y, side, side * 0.2F);
  y += side + 36.0F;
  write_centred(p, x, y, "Kirari", {.size = 34.0F, .color = c.text, .strong = true});
  y += 40.0F;
  write_centred(p, x, y,
                i18n::tr(p.view.dialog_open ? "Pick the video in the open window."
                                            : "Open a video, or drop a file on this window."),
                {.color = c.text_secondary});
  y += 34.0F;
  const std::string_view open = i18n::tr("Open a video");
  const std::string_view settings = i18n::tr("Settings");
  if (p.settings_beside) {
    open_button(p, x - push_width(look, open) * 0.5F, y, look, open);
    return;
  }
  const float total = push_width(look, open) + 12.0F + push_width(quiet, settings);
  const float left = x - total * 0.5F;
  open_button(p, left, y, look, open);
  settings_button(p, left + push_width(look, open) + 12.0F, y + (look.height - quiet.height) * 0.5F, quiet,
                  settings);
}

void draw_home_page(HomeView& view, HomeStills& stills, float scale, const std::optional<PanelSpan>& settings,
                    ImTextureData* logo) {
  const ImVec2 screen = ImGui::GetIO().DisplaySize;
  const Rect room = room_beside(screen, scale, settings, view.behind);
  stills.follow(view.recent);
  ImGui::SetNextWindowPos({0.0F, 0.0F});
  ImGui::SetNextWindowSize(screen);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0F);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0F);
  constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                      ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                      ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoBackground;
  const bool open = ImGui::Begin("##home", nullptr, kFlags);
  ImGui::PopStyleVar(3);
  // Under the scrollbar too, which the page stops at.
  ImGui::GetBackgroundDrawList()->AddRectFilled({0.0F, 0.0F}, screen,
                                                paint(theme::with_alpha(theme::colors().window, 1.0F)));
  if (open) {
    Page p{.view = view,
           .stills = stills,
           .logo = logo,
           .covered = view.behind,
           .settings_beside = settings && !view.behind,
           .unit = scale,
           .width = screen.x / scale,
           .height = screen.y / scale,
           .room = room,
           .list = ImGui::GetWindowDrawList(),
           .origin = ImGui::GetCursorScreenPos()};
    draw_page(p);
    ImGui::SetCursorScreenPos(p.at(0.0F, 0.0F));
    // A page that fits does not scroll for its last margin.
    ImGui::Dummy({1.0F, (p.bottom <= p.height ? 1.0F : p.bottom + 16.0F) * scale});
    draw_problem(p);
    if (view.behind) p.list->AddRectFilled({0.0F, 0.0F}, screen, paint(theme::rgb(0x000000, 0.38F)));
  }
  ImGui::End();
}

}  // namespace kirari::app::play::home
