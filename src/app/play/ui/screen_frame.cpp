// The frame of a screen that has the window to itself (screen_frame.h).
#include "app/play/ui/screen_frame.h"

#include <algorithm>
#include <array>
#include <cmath>

#include <imgui.h>

#include "app/play/ui/hover_ink.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/panel_tip.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {
namespace {

constexpr float kMargin = 24.0F;  // kept free around the column
constexpr float kLeastButton = 96.0F;

float points(float value) {
  return value * theme::unit();
}

float button_width(const ScreenButton& button) {
  const float text = ImGui::CalcTextSize(button.label.c_str()).x;
  return std::max(text + 2.0F * points(18.0F), points(kLeastButton));
}

bool draw_button(const ScreenButton& button, ImVec2 size) {
  if (button.focus) ImGui::SetKeyboardFocusHere();
  ImGui::BeginDisabled(!button.enabled);
  const bool pressed =
      button.primary ? accent_button(button.label.c_str(), size) : ImGui::Button(button.label.c_str(), size);
  ImGui::EndDisabled();
  if (button.primary) ImGui::SetItemDefaultFocus();  // on the keyboard, Enter goes from the main button
  if (!button.tip.empty()) panel::tip(button.label.c_str(), button.tip);
  return pressed;
}

}  // namespace

// --- The column ---

bool begin_screen(const char* id, ScreenColumn column, float scale) {
  const ImVec2 screen = ImGui::GetIO().DisplaySize;
  const ImU32 ground = ImGui::ColorConvertFloat4ToU32(theme::with_alpha(theme::colors().window, 1.0F));
  ImGui::GetBackgroundDrawList()->AddRectFilled({0.0F, 0.0F}, screen, ground);
  const float margin = kMargin * scale;
  const float width = std::min(column.width * scale, screen.x - 2.0F * margin);
  const float most = std::max(screen.y - 2.0F * margin, 120.0F * scale);
  ImGui::SetNextWindowPos({std::round(screen.x * 0.5F), std::round(screen.y * 0.5F)}, ImGuiCond_Always,
                          {0.5F, 0.5F});
  ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoBackground |
                           ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                           ImGuiWindowFlags_NoSavedSettings;
  if (column.height > 0.0F) {
    ImGui::SetNextWindowSize({width, std::min(column.height * scale, most)}, ImGuiCond_Always);
  } else {
    // At most the window's height: a low window scrolls to the buttons.
    ImGui::SetNextWindowSizeConstraints({width, 0.0F}, {width, most});
    flags |= ImGuiWindowFlags_AlwaysAutoResize;
  }
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0.0F, 0.0F});
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0F);
  const bool open = ImGui::Begin(id, nullptr, flags);
  ImGui::PopStyleVar(2);
  return open;
}

void end_screen() {
  ImGui::End();
}

// --- The head ---

void screen_title(const std::string& title, const std::string& above, ImTextureData* logo) {
  if (logo != nullptr) {
    const float side = points(64.0F);
    ImGui::Image(logo->GetTexRef(), {side, side});
    ImGui::Dummy({0.0F, points(6.0F)});
  }
  if (!above.empty()) panel::note(above);
  ImGui::PushFont(theme::strong_font(), ImGui::GetStyle().FontSizeBase * 1.9F);
  panel::wrapped(title);
  ImGui::PopFont();
  ImGui::Dummy({0.0F, points(4.0F)});
}

void screen_steps(std::size_t seen, std::size_t count) {
  if (count == 0) return;
  const float gap = points(6.0F);
  const float tall = std::max(points(4.0F), 2.0F);
  const float full = ImGui::GetContentRegionAvail().x;
  const float each = (full - gap * static_cast<float>(count - 1)) / static_cast<float>(count);
  const ImVec2 at = ImGui::GetCursorScreenPos();
  for (std::size_t i = 0; i < count; ++i) {
    const float x = at.x + static_cast<float>(i) * (each + gap);
    ImGui::GetWindowDrawList()->AddRectFilled(
        {x, at.y}, {x + each, at.y + tall},
        ImGui::GetColorU32(i < seen ? theme::accent() : theme::with_alpha(theme::colors().text, 0.16F)),
        tall * 0.5F);
  }
  ImGui::Dummy({full, tall});
  ImGui::Dummy({0.0F, points(8.0F)});
}

void screen_bar(float fraction) {
  ImGui::PushStyleColor(ImGuiCol_PlotHistogram, theme::accent());
  ImGui::PushStyleColor(ImGuiCol_FrameBg, theme::with_alpha(theme::colors().text, 0.16F));
  ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, points(3.0F));
  ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0F);
  ImGui::ProgressBar(fraction, {-1.0F, points(6.0F)}, "");
  ImGui::PopStyleVar(2);
  ImGui::PopStyleColor(2);
}

// --- The content ---

GroupCard::GroupCard(const char* id, const char* heading) {
  if (heading != nullptr) {
    ImGui::Dummy({0.0F, points(4.0F)});
    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().heading);
    ImGui::PushFont(theme::strong_font(), 0.0F);
    ImGui::TextUnformatted(heading);
    ImGui::PopFont();
    ImGui::PopStyleColor();
  } else {
    ImGui::Dummy({0.0F, 0.0F});
  }
  const theme::Look& look = theme::look();
  const bool outlined = theme::current() == UiTheme::Classic || look.group_edge > 0.0F;
  // A theme without a ground for its groups: the content lines up with the title.
  const bool bare = !outlined && theme::colors().surface.w < 0.02F;
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,
                      bare ? ImVec2(0.0F, points(4.0F)) : ImVec2(points(16.0F), points(12.0F)));
  ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, points(look.group_round));
  ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, outlined ? 1.0F : 0.0F);
  ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors().surface);
  // NavFlattened: on the keyboard, Tab goes from a card to the next without stopping on its frame.
  ImGui::BeginChild(id, {0.0F, 0.0F},
                    ImGuiChildFlags_AlwaysUseWindowPadding | ImGuiChildFlags_AutoResizeY |
                        ImGuiChildFlags_NavFlattened | (outlined ? ImGuiChildFlags_Borders : 0),
                    ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
  ImGui::PopStyleColor();
  ImGui::PopStyleVar(3);
}

GroupCard::~GroupCard() {
  ImGui::EndChild();
}

// --- The buttons ---

float screen_button_height() {
  return std::round(ImGui::GetFrameHeight() * 1.3F);
}

float screen_foot_height() {
  return screen_button_height() + points(16.0F) + ImGui::GetStyle().ItemSpacing.y;
}

bool accent_button(const char* label, ImVec2 size) {
  ImGui::PushStyleColor(ImGuiCol_Button, theme::accent());
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                        inked(theme::mix(theme::accent(), ImVec4(1, 1, 1, 1), 0.25F)));
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::accent_active());
  ImGui::PushStyleColor(ImGuiCol_Text, theme::on_accent());
  const bool pressed = ImGui::Button(label, size);
  ImGui::PopStyleColor(4);
  return pressed;
}

int screen_buttons(std::span<const ScreenButton> buttons, std::size_t back) {
  const float gap = points(8.0F);
  const float tall = screen_button_height();
  const float left = ImGui::GetCursorPosX();
  const float room = ImGui::GetContentRegionAvail().x;
  ImGui::Dummy({0.0F, points(16.0F) - ImGui::GetStyle().ItemSpacing.y});
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {gap, gap});
  int pressed = -1;
  const auto line = [&](std::size_t from, std::size_t to, float x) {
    for (std::size_t i = from; i < to; ++i) {
      const float width = std::min(button_width(buttons[i]), room);
      ImGui::SameLine(left + x, 0.0F);
      if (draw_button(buttons[i], {width, tall})) pressed = static_cast<int>(i);
      x += width + gap;
    }
  };
  const auto wide = [&](std::size_t from, std::size_t to) {
    float total = 0.0F;
    for (std::size_t i = from; i < to; ++i) total += button_width(buttons[i]) + (i > from ? gap : 0.0F);
    return total;
  };
  const std::size_t count = buttons.size();
  if (const float all = wide(0, count); all + (back > 0 && back < count ? gap : 0.0F) <= room) {
    ImGui::Dummy({0.0F, tall});  // the line, which the buttons are placed on
    line(0, back, 0.0F);
    line(back, count, room - wide(back, count));
  } else {
    for (std::size_t i = count; i-- > 0;)  // the main one first, one under the other
      if (draw_button(buttons[i], {room, tall})) pressed = static_cast<int>(i);
  }
  ImGui::PopStyleVar();
  return pressed;
}

}  // namespace kirari::app::play
