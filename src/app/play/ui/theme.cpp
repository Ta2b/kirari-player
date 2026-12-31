// The theme in use (theme.h): what is chosen in the settings, the colour helpers, and ImGui's style made from
// it. The themes themselves are in theme_designs.cpp.
#include "app/play/ui/theme.h"

#include <algorithm>
#include <cmath>

#include "app/play/settings/settings.h"
#include "app/play/ui/hover_ink.h"

namespace kirari::app::play::theme {
namespace {

struct InUse {
  UiTheme theme = UiTheme::Classic;
  Design design = design_of(UiTheme::Classic, AccentColor::Theme);
};

// Only the interface thread reads and writes it, like ImGui's style.
InUse& in_use() {
  static InUse use;
  return use;
}

// WCAG 2's relative luminance.
float luminance(ImVec4 c) {
  const auto linear = [](float v) {
    return v <= 0.03928F ? v / 12.92F : std::pow((v + 0.055F) / 1.055F, 2.4F);
  };
  return 0.2126F * linear(c.x) + 0.7152F * linear(c.y) + 0.0722F * linear(c.z);
}

void style_shapes(ImGuiStyle& style, const Look& look) {
  style.WindowRounding = look.window_round;
  style.PopupRounding = look.popup_round;
  style.ChildRounding = 8.0F;
  style.FrameRounding = look.frame_round;
  style.GrabRounding = 6.0F;
  style.TabRounding = 6.0F;
  style.ScrollbarRounding = 8.0F;
  style.SelectableRounding = look.item_round;
  style.MenuItemRounding = look.item_round;
  style.WindowBorderSize = 0.0F;
  style.PopupBorderSize = 1.0F;
  style.FrameBorderSize = look.frame_edge;
  style.WindowPadding = look.window_pad;
  style.FramePadding = look.frame_pad;
  style.ItemSpacing = look.item_gap;
  style.ItemInnerSpacing = {8.0F, 6.0F};
}

}  // namespace

ImVec4 ink_on(ImVec4 background) {
  constexpr ImVec4 kDark = rgb(0x0A0C12);
  return luminance(background) > 0.24F ? kDark : ImVec4{1.0F, 1.0F, 1.0F, 1.0F};
}

ImVec4 deepened(ImVec4 accent) {
  constexpr float kContrast = 4.6F;
  ImVec4 out = accent;
  for (float keep = 1.0F; keep > 0.1F && 1.05F / (luminance(out) + 0.05F) < kContrast; keep -= 0.01F)
    out = {accent.x * keep, accent.y * keep, accent.z * keep, accent.w};
  return out;
}

void set_theme(UiTheme theme, AccentColor accent) {
  in_use() = {.theme = theme, .design = design_of(theme, accent)};
}
UiTheme current() {
  return in_use().theme;
}
const Palette& colors() {
  return in_use().design.palette;
}
const Look& look() {
  return in_use().design.look;
}
const ImVec4& accent() {
  return in_use().design.accent.accent;
}
const ImVec4& accent_active() {
  return in_use().design.accent.active;
}
const ImVec4& accent_deep() {
  return in_use().design.accent.deep;
}
const ImVec4& accent_text() {
  return in_use().design.accent.text;
}
const ImVec4& on_accent() {
  return in_use().design.accent.on;
}

namespace {
ImFont*& strong_in_use() {
  static ImFont* font = nullptr;
  return font;
}
}  // namespace

void set_strong_font(ImFont* font) {
  strong_in_use() = font;
}
ImFont* strong_font() {
  return strong_in_use() != nullptr ? strong_in_use() : ImGui::GetFont();
}

ImVec4 card_fill() {
  return with_alpha(colors().window, look().panel.on() ? 0.0F : 0.96F);
}

float unit() {
  return ImGui::GetStyle().FontScaleDpi;
}

float text_size(float share) {
  return std::round(ImGui::GetFontSize() * share);
}

void apply_style(ImGuiStyle& style) {
  const Palette& c = colors();
  const bool classic = current() == UiTheme::Classic;
  ImGui::StyleColorsDark(&style);
  style_shapes(style, look());
  // A greyed setting must read as greyed at a glance, text included: 0.6 (the default) left it almost as
  // bright as an active setting on the dark background.
  style.DisabledAlpha = 0.4F;
  // Classic's hover takes a touch of the accent; the other design systems lighten the control.
  const ImVec4 hover = classic ? mix(c.raised_hover, accent(), 0.14F) : c.raised_hover;
  const ImVec4 press = classic ? accent_deep() : c.raised_active;
  const ImVec4 item_hover = classic ? mix(accent_deep(), accent(), 0.25F) : c.item_hover;
  ImVec4* slots = style.Colors;
  slots[ImGuiCol_Text] = c.text;
  slots[ImGuiCol_TextDisabled] = c.text_disabled;
  slots[ImGuiCol_WindowBg] = c.window;
  slots[ImGuiCol_ChildBg] = with_alpha(c.window, 0.0F);
  slots[ImGuiCol_PopupBg] = c.popup;
  slots[ImGuiCol_Border] = c.line;
  slots[ImGuiCol_FrameBg] = c.raised;
  slots[ImGuiCol_FrameBgHovered] = hover;
  slots[ImGuiCol_FrameBgActive] = c.raised_active;
  slots[ImGuiCol_Button] = c.raised;
  slots[ImGuiCol_ButtonHovered] = hover;
  slots[ImGuiCol_ButtonActive] = press;
  slots[ImGuiCol_Header] = c.chosen;
  slots[ImGuiCol_HeaderHovered] = item_hover;
  slots[ImGuiCol_HeaderActive] = classic ? mix(accent_deep(), accent(), 0.45F) : c.chosen_hover;
  slots[ImGuiCol_CheckMark] = accent();
  slots[ImGuiCol_SliderGrab] = accent();
  slots[ImGuiCol_SliderGrabActive] = accent_active();
  slots[ImGuiCol_Separator] = c.line;
  slots[ImGuiCol_SeparatorHovered] = accent();
  slots[ImGuiCol_SeparatorActive] = accent_active();
  slots[ImGuiCol_Tab] = c.raised;
  slots[ImGuiCol_TabHovered] = item_hover;
  slots[ImGuiCol_TabSelected] = c.chosen;
  slots[ImGuiCol_TabSelectedOverline] = with_alpha(accent(), 0.0F);  // the line under the tab replaces it
  slots[ImGuiCol_TabDimmed] = c.raised;
  slots[ImGuiCol_TabDimmedSelected] = c.chosen;
  slots[ImGuiCol_TitleBg] = c.window;
  slots[ImGuiCol_TitleBgActive] = c.window;
  slots[ImGuiCol_ScrollbarBg] = with_alpha(c.window, 0.0F);
  slots[ImGuiCol_ScrollbarGrab] = c.raised_hover;
  slots[ImGuiCol_ScrollbarGrabHovered] = c.raised_active;
  slots[ImGuiCol_ScrollbarGrabActive] = accent_deep();
  slots[ImGuiCol_ResizeGrip] = with_alpha(accent(), classic ? 0.25F : 0.0F);
  slots[ImGuiCol_ResizeGripHovered] = with_alpha(accent(), 0.6F);
  slots[ImGuiCol_ResizeGripActive] = accent();
  // Material's deep tone is that of its fields: a selection would not show there.
  const bool tonal = current() == UiTheme::Material;
  slots[ImGuiCol_TextSelectedBg] =
      with_alpha(tonal ? mix(accent_deep(), accent(), 0.3F) : accent_deep(), 0.85F);
  slots[ImGuiCol_NavCursor] = accent();
  mark_hover_colors(style);
}

}  // namespace kirari::app::play::theme
