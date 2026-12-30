// The strips around the page of the settings menu, in the themes that do not follow Classic's columns: the
// window's title bar where the theme draws one, the strip that holds the page's title, the button that closes
// and those that undo and redo, each where its design system puts them (theme::Close, theme::UndoAt).
#include <algorithm>
#include <cmath>
#include <string>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/ellipsis.h"
#include "app/play/ui/menu/page_list.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/menu/strip_parts.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"
#include "app/play/ui/window_tip.h"

namespace kirari::app::play {
namespace {

using panel::drag_strip;
using panel::icon_button;
using panel::TitleFont;

constexpr float kButton = 34.0F;  // a button of a strip, in points

// macOS's three lights, of which only the first one does something here; a narrow column only has that one.
// They grew with macOS 26.
bool draw_lights(ImVec2 first, float scale, bool alone, bool large) {
  const float side = (large ? 23.0F : 20.0F) * scale;
  ImDrawList* list = ImGui::GetWindowDrawList();
  ImGui::SetCursorScreenPos({first.x - side * 0.5F, first.y - side * 0.5F});
  const bool pressed = ImGui::InvisibleButton("#CLOSE", {side, side});
  const bool hovered = ImGui::IsItemHovered();
  const float radius = (large ? 7.0F : 6.0F) * scale;
  for (int i = 1; i < 3 && !alone; ++i)
    list->AddCircleFilled({first.x + side * static_cast<float>(i), first.y}, radius,
                          ImGui::GetColorU32(ImVec4(1.0F, 1.0F, 1.0F, 0.20F)));
  list->AddCircleFilled(first, radius, ImGui::GetColorU32(theme::rgb(0xFF5F57)));
  if (hovered) {
    const float arm = 3.0F * scale;
    const ImU32 ink = ImGui::GetColorU32(theme::rgb(0x4D0000, 0.75F));
    list->AddLine({first.x - arm, first.y - arm}, {first.x + arm, first.y + arm}, ink, 1.3F * scale);
    list->AddLine({first.x - arm, first.y + arm}, {first.x + arm, first.y - arm}, ink, 1.3F * scale);
  }
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) draw_tip_beside(i18n::tr("Close"));
  return pressed;
}

// Windows' caption button: a thin cross over the whole height of the title bar, red under the pointer.
bool draw_caption_cross(ImVec2 corner, float height, float round, float scale) {
  const ImVec2 min{corner.x - 46.0F * scale, corner.y};
  ImGui::SetCursorScreenPos(min);
  const bool pressed = ImGui::InvisibleButton("#CLOSE", {corner.x - min.x, height});
  ImDrawList* list = ImGui::GetWindowDrawList();
  if (ImGui::IsItemHovered())
    list->AddRectFilled(min, {corner.x, corner.y + height}, ImGui::GetColorU32(theme::rgb(0xC42B1C)), round,
                        ImDrawFlags_RoundCornersTopRight);
  const ImVec2 centre{(min.x + corner.x) * 0.5F, corner.y + height * 0.5F};
  const float arm = 5.0F * scale;
  const ImU32 ink = ImGui::GetColorU32(theme::colors().text);
  list->AddLine({centre.x - arm, centre.y - arm}, {centre.x + arm, centre.y + arm}, ink, scale);
  list->AddLine({centre.x - arm, centre.y + arm}, {centre.x + arm, centre.y - arm}, ink, scale);
  return pressed;
}

// macOS gathers the buttons of a toolbar in a capsule since its version 26.
void draw_capsule(ImVec2 min, ImVec2 max) {
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float round = (max.y - min.y) * 0.5F;
  list->AddRectFilled(min, max, ImGui::GetColorU32(ImVec4(1.0F, 1.0F, 1.0F, 0.09F)), round);
  list->AddRect(min, max, ImGui::GetColorU32(ImVec4(1.0F, 1.0F, 1.0F, 0.17F)), round);
}

// KWin's close button in Breeze: a plain cross, a red disc under the pointer.
bool draw_window_cross(ImVec2 centre, float scale) {
  const float side = 28.0F * scale;
  ImGui::SetCursorScreenPos({centre.x - side * 0.5F, centre.y - side * 0.5F});
  const bool pressed = ImGui::InvisibleButton("#CLOSE", {side, side});
  ImDrawList* list = ImGui::GetWindowDrawList();
  if (ImGui::IsItemHovered())
    list->AddCircleFilled(centre, 10.0F * scale, ImGui::GetColorU32(theme::rgb(0xDA4453)));
  const float arm = 4.0F * scale;
  const ImU32 ink = ImGui::GetColorU32(theme::colors().text);
  list->AddLine({centre.x - arm, centre.y - arm}, {centre.x + arm, centre.y + arm}, ink, 1.3F * scale);
  list->AddLine({centre.x - arm, centre.y + arm}, {centre.x + arm, centre.y - arm}, ink, 1.3F * scale);
  return pressed;
}

}  // namespace

// --- The window's title bar ---

bool SettingsPanel::draw_title_bar(const Layout& at, float scale) const {
  const theme::Palette& c = theme::colors();
  const float bottom = at.top + at.bar;
  drag_strip("##title_bar", {at.left, at.top}, {at.right, bottom});
  ImDrawList* list = ImGui::GetWindowDrawList();
  const bool caption = theme::look().close == theme::Close::Caption;
  const auto draw_logo = [&](float left, float side) {
    ImTextureData* logo = panel::state().logo;
    if (logo == nullptr) return;
    const ImVec2 min{std::round(at.left + left), std::round(at.top + (at.bar - side) * 0.5F)};
    list->AddImageRounded(logo->GetTexRef(), min, {min.x + side, min.y + side}, {0.0F, 0.0F}, {1.0F, 1.0F},
                          ImGui::GetColorU32(ImVec4(1.0F, 1.0F, 1.0F, 1.0F)), side * 0.2F);
  };
  if (caption) {
    draw_logo(16.0F * scale, 16.0F * scale);
    const TitleFont font(0.86F, false);
    list->AddText(
        {std::round(at.left + 44.0F * scale), std::round(at.top + (at.bar - ImGui::GetFontSize()) * 0.5F)},
        ImGui::GetColorU32(c.text), i18n::tr("Settings"));
    return draw_caption_cross({at.right, at.top}, std::min(at.bar, 32.0F * scale),
                              ImGui::GetStyle().WindowRounding, scale);
  }
  list->AddRectFilled({at.left, at.top}, {at.right, bottom}, ImGui::GetColorU32(c.raised),
                      ImGui::GetStyle().WindowRounding, ImDrawFlags_RoundCornersTop);
  list->AddLine({at.left, bottom - scale}, {at.right, bottom - scale}, ImGui::GetColorU32(c.line), scale);
  const std::string title = std::string(i18n::tr("Settings")) + " \u2014 Kirari";
  const ImVec2 size = ImGui::CalcTextSize(title.c_str());
  list->AddText(
      {std::round((at.left + at.right - size.x) * 0.5F), std::round(at.top + (at.bar - size.y) * 0.5F)},
      ImGui::GetColorU32(c.text), title.c_str());
  draw_logo(9.0F * scale, 20.0F * scale);
  return draw_window_cross({at.right - 20.0F * scale, at.top + at.bar * 0.5F}, scale);
}

// --- Close ---

// Where the theme closes from the column: what it draws there. False too when it closes from elsewhere.
bool SettingsPanel::draw_side_close(const Layout& at, float scale) const {
  const theme::Look& look = theme::look();
  if (look.close == theme::Close::Lights)
    return draw_lights({at.left + (look.capsules ? 26.0F : 20.0F) * scale, at.top + at.header * 0.5F}, scale,
                       at.compact, look.capsules);
  if (look.close == theme::Close::Back) {
    const float side = 44.0F * scale;
    const float x = at.compact ? (at.left + at.edge + at.side_right) * 0.5F : at.left + at.edge + side * 0.5F;
    return icon_button("#CLOSE", Icon::Left, {x, at.top + at.header * 0.5F}, side, i18n::tr("Close"));
  }
  return false;
}

// --- Undo and redo ---

// Both buttons, side by side or one over the other; each says in its tooltip the setting it takes back.
void SettingsPanel::draw_undo_pair(ImVec2 undo_at, ImVec2 redo_at, float side, ImU32 rest) {
  const auto button = [&](const char* id, Icon icon, ImVec2 centre, bool possible, const std::string& text) {
    ImGui::BeginDisabled(!possible);
    const bool pressed = icon_button(id, icon, centre, side, text.c_str(), rest);
    ImGui::EndDisabled();
    return pressed;
  };
  const std::string& undo = history_.undo_label();
  if (button("##undo", Icon::Undo, undo_at, history_.can_undo(),
             undo.empty() ? i18n::tr("Undo") : i18n::tr_format("Undo: {}", undo)))
    draft_ = history_.undo(draft_);
  const std::string& redo = history_.redo_label();
  if (button("##redo", Icon::Redo, redo_at, history_.can_redo(),
             redo.empty() ? i18n::tr("Redo") : i18n::tr_format("Redo: {}", redo)))
    draft_ = history_.redo(draft_);
}

// Back and forth through the pages seen, before the title, as in macOS's System Settings; their right end.
float SettingsPanel::draw_trail(float left, float middle, float scale) {
  if (trail_.empty() || trail_[trail_at_] != page_) {
    if (!trail_.empty()) trail_.resize(trail_at_ + 1);
    trail_.push_back(page_);
    trail_at_ = trail_.size() - 1;
  }
  const bool capsule = theme::look().capsules;
  const float side = (capsule ? 32.0F : 28.0F) * scale;
  if (capsule) {
    draw_capsule({left, middle - 17.0F * scale}, {left + 2.0F * side + 4.0F * scale, middle + 17.0F * scale});
    const float rule = std::round(left + side + 2.0F * scale);
    ImGui::GetWindowDrawList()->AddLine({rule, middle - 8.0F * scale}, {rule, middle + 8.0F * scale},
                                        ImGui::GetColorU32(theme::colors().line), scale);
  }
  const auto button = [&](const char* id, Icon icon, float x, bool possible, const char* text) {
    ImGui::BeginDisabled(!possible);
    const bool pressed = icon_button(id, icon, {x, middle}, side, text);
    ImGui::EndDisabled();
    return pressed;
  };
  const float x = left + side * 0.5F;
  const float step = side + (capsule ? 4.0F * scale : 0.0F);
  std::size_t to = trail_at_;
  if (button("##back", Icon::Left, x, trail_at_ > 0, i18n::tr("Previous page"))) --to;
  if (button("##forth", Icon::Right, x + step, trail_at_ + 1 < trail_.size(), i18n::tr("Next page"))) ++to;
  if (to != trail_at_) {
    trail_at_ = to;
    go_to(trail_[to]);
  }
  return left + side + step;
}

void SettingsPanel::draw_side_undo(const Layout& at, float scale) {
  if (at.undo != theme::UndoAt::Side) return;
  const float side = kButton * scale;
  if (theme::look().nav == theme::Nav::Rail) {
    const float x = (at.left + at.side_right) * 0.5F;
    const float low = at.bottom - 12.0F * scale - side * 0.5F;
    draw_undo_pair({x, low - side - 4.0F * scale}, {x, low}, side);
    return;
  }
  // Seen from the sofa, two discs.
  const bool discs = at.edge > 0.0F;
  const float wide = discs ? 48.0F * scale : side;
  const float x = at.left + at.edge + 8.0F * scale + wide * 0.5F;
  const float y = at.bottom - at.side_foot + (discs ? 31.0F : 25.0F) * scale;
  draw_undo_pair({x, y}, {x + wide + (discs ? 10.0F : 4.0F) * scale, y}, wide,
                 discs ? ImGui::GetColorU32(ImVec4(1.0F, 1.0F, 1.0F, 0.08F)) : 0);
}

// Breeze's row of buttons under the page, as KDE's settings end.
void SettingsPanel::draw_foot(const Layout& at, float scale) {
  const float top = at.bottom - at.foot;
  ImGui::GetWindowDrawList()->AddLine({at.page_left, top}, {at.right, top},
                                      ImGui::GetColorU32(theme::colors().line), scale);
  const ImGuiStyle& style = ImGui::GetStyle();
  const float height = ImGui::GetFrameHeight();
  const float icon = 18.0F * scale;
  const float y = std::round(top + (at.foot - height) * 0.5F);
  float right = at.right - 12.0F * scale;
  const auto button = [&](const char* id, Icon glyph, const char* name, bool possible,
                          const std::string& setting) {
    const float width = ImGui::CalcTextSize(name).x + icon + 7.0F * scale + 2.0F * style.FramePadding.x;
    right -= width;
    const ImVec2 min{std::round(right), y};
    ImGui::BeginDisabled(!possible);
    ImGui::SetCursorScreenPos(min);
    const bool pressed = ImGui::Button(id, {width, height});
    if (!setting.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) draw_tip_beside(setting);
    const ImU32 ink = ImGui::GetColorU32(ImGuiCol_Text);
    ImDrawList* list = ImGui::GetWindowDrawList();
    draw_icon(list, glyph, {min.x + style.FramePadding.x + icon * 0.5F, y + height * 0.5F}, icon, ink);
    list->AddText({min.x + style.FramePadding.x + icon + 7.0F * scale,
                   std::round(y + (height - ImGui::GetFontSize()) * 0.5F)},
                  ink, name);
    ImGui::EndDisabled();
    right -= 8.0F * scale;
    return pressed;
  };
  if (button("##redo", Icon::Redo, i18n::tr("Redo"), history_.can_redo(), history_.redo_label()))
    draft_ = history_.redo(draft_);
  if (button("##undo", Icon::Undo, i18n::tr("Undo"), history_.can_undo(), history_.undo_label()))
    draft_ = history_.undo(draft_);
  toast_slot_ = {.left = at.page_left + 16.0F * scale, .top = y, .right = right, .bottom = y + height};
}

// --- The strip over the page ---

bool SettingsPanel::draw_header(const Layout& at, float scale) {
  const theme::Look& look = theme::look();
  const float top = at.top + at.bar;
  drag_strip("##page_strip", {at.page_left, top}, {at.page_right, at.page_top});
  const float height = at.page_top - top;
  const float middle = top + height * 0.5F;
  const float side = std::min(kButton * scale, height - 4.0F * scale);
  const float margin = std::max(look.page_pad, 12.0F) * scale;
  // The room of the title, which the buttons take from both ends.
  float begin = at.page_left + margin;
  float end = at.page_right - 10.0F * scale;
  if (look.page_trail) begin = draw_trail(at.page_left + 12.0F * scale, middle, scale) + 12.0F * scale;
  bool closed = false;
  if (look.close == theme::Close::Cross || look.close == theme::Close::Disc) {
    const bool disc = look.close == theme::Close::Disc;
    const float size = !disc ? side : look.nav == theme::Nav::Rail ? 36.0F * scale : 24.0F * scale;
    closed = icon_button("#CLOSE", Icon::Close, {at.right - 10.0F * scale - side * 0.5F, middle}, size,
                         i18n::tr("Close"), disc ? ImGui::GetColorU32(theme::colors().raised) : 0);
    end = std::min(end, at.right - 12.0F * scale - side);
  }
  if (at.undo == theme::UndoAt::Start) {
    const float x = at.page_left + 8.0F * scale + side * 0.5F;
    draw_undo_pair({x, middle}, {x + side + 2.0F * scale, middle}, side);
    begin = std::max(begin, x + side * 1.5F + 8.0F * scale);
  } else if (at.undo == theme::UndoAt::Header) {
    if (look.capsules) {
      end -= 6.0F * scale;
      draw_capsule({end - 2.0F * side - 6.0F * scale, middle - 17.0F * scale}, {end, middle + 17.0F * scale});
      end -= 2.0F * scale;
    }
    const float x = end - side * 0.5F;
    draw_undo_pair({x - side - 2.0F * scale, middle}, {x, middle}, side);
    end = x - side * 1.5F - 10.0F * scale;
  }
  const float gap = 16.0F * scale;
  if (!at.titled) {
    if (at.foot <= 0.0F) toast_slot_ = {.left = begin, .top = top, .right = end - gap, .bottom = at.page_top};
    return closed;
  }

  const TitleFont font(look.title, look.title_strong);
  const std::string name = ellipsize(page_title(), end - begin);
  const float wide = ImGui::CalcTextSize(name.c_str()).x;
  float left = begin;
  if (look.title_centred) left = std::max(left, (at.page_left + at.page_right - wide) * 0.5F);
  left = std::max(std::min(left, end - wide), begin);
  ImDrawList* list = ImGui::GetWindowDrawList();
  list->AddText({std::round(left), std::round(middle - ImGui::GetFontSize() * 0.5F)},
                ImGui::GetColorU32(ImGuiCol_Text), name.c_str());
  if (look.title_rule)
    list->AddLine({at.page_left, at.page_top - scale}, {at.right, at.page_top - scale},
                  ImGui::GetColorU32(theme::colors().line), scale);
  if (at.foot > 0.0F) return closed;  // the short messages go there
  // Short messages go beside the title, on the wider side when it is centred.
  toast_slot_ = {
      .left = left + wide + gap, .top = middle - side * 0.5F, .right = end, .bottom = middle + side * 0.5F};
  if (left - gap - begin > toast_slot_.right - toast_slot_.left) {
    toast_slot_.left = begin;
    toast_slot_.right = left - gap;
  }
  return closed;
}

}  // namespace kirari::app::play
