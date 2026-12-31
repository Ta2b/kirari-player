// The real settings menu in an ImGui context without rendering: its buttons, boxes and lists pressed by their
// label, its direct settings applied as the player does, and the text it draws read back through ImGui's log.
#pragma once

#include <algorithm>
#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <imgui.h>
#include <imgui_internal.h>  // the windows, and ActivateItemByID

#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/panel_state.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/ui_fonts.h"

namespace kirari::app::play::test {

// The window behind the menu and the interface scale. A rig given one draws with the interface's own font and
// measurements (ui.cpp: apply_theme), so that a text takes the width it has on screen.
struct RigWindow {
  ImVec2 size;
  float scale = 1.0F;
};

class PanelRig {
 public:
  PanelRig(PlaySettings playing, SettingsChoices offered, std::optional<RigWindow> window = std::nullopt)
      : running(std::move(playing)), choices(std::move(offered)) {
    // The theme is the process's: an interface drawn by an earlier test may have left one whose pages are
    // elsewhere.
    theme::set_theme(UiTheme::Classic, AccentColor::Theme);
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(1920.0F, 1080.0F);
    io.DeltaTime = 1.0F / 60.0F;
    io.UserData = &state_;
    if (window) dress(*window);
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    ImGui::GetPlatformIO().Platform_SetClipboardTextFn = [](ImGuiContext*, const char* text) {
      logged() = text;
    };
    open();
  }
  ~PanelRig() { ImGui::DestroyContext(); }
  PanelRig(const PanelRig&) = delete;
  PanelRig& operator=(const PanelRig&) = delete;

  // The menu closed then opened: the choices waiting for "Apply" are given up.
  void open() {
    panel.close();
    panel.open(running);
    settle();
  }

  // Presses what carries this label, in whichever box, list or footer it is. under: the control whose
  // identifier the item takes (a row of tabs).
  void press(const char* label, const char* under = nullptr) {
    for (const ImGuiID seed : windows()) {
      const ImGuiID parent = under != nullptr ? ImHashStr(under, 0, seed) : seed;
      frame(ImHashStr(label, 0, parent));
    }
    settle();
  }
  // Another category of the left column, counted from 0 (General).
  void category(int index) {
    for (const ImGuiID seed : windows())
      frame(ImHashStr("##category", 0, ImHashData(&index, sizeof(index), seed)));
    settle();
  }
  // Opens or folds a header set on the page itself, outside its boxes (page: its row in kPages).
  void fold(const char* label, int page) {
    for (const ImGuiID seed : windows()) frame(ImHashStr(label, 0, ImHashData(&page, sizeof(page), seed)));
    settle();
  }
  // Takes a choice of the setting named label: one of its buttons, or a line of its list.
  void choose(const char* label, const char* name) {
    const std::string field = "##" + std::string(label);
    press(name, field.c_str());
    press(field.c_str());
    press(name);
  }

  // Takes the colour of this rank among the swatches of the setting named label.
  void press_swatch(const char* label, int rank) {
    const std::string field = "##" + std::string(label);
    for (const ImGuiID seed : windows())
      frame(ImHashStr("##swatch", 0, ImHashData(&rank, sizeof(rank), ImHashStr(field.c_str(), 0, seed))));
    settle();
  }
  // "Reset to default" in the right-click menu of the choice named label, when it has one. under: the grid
  // that holds it.
  void reset(const char* label, const char* under = nullptr) {
    for (const ImGuiID seed : windows()) {
      const ImGuiID parent = under != nullptr ? ImHashStr(under, 0, seed) : seed;
      context_menu_ = ImHashStr((std::string(label) + "##reset").c_str(), 0, parent);
      frame();
      context_menu_ = 0;
      settle();                       // the menu is a window of its own from the next frame
      press("", "Reset to default");  // ImGui names a menu's line by its parent
    }
  }

  // A tab, by its category (counted from 0) and its English name; null: a category without tabs.
  void page(int category_index, const char* tab) {
    category(category_index);
    if (tab != nullptr) press(i18n::tr(tab), "##tabs");
  }

  // The windows and the table cells of the menu whose content goes past their right edge, where it is cut,
  // and the tabs whose name is. A box scrolled out of the page is not drawn, hence not read: the window of
  // the rig must be tall.
  std::vector<std::string> cut() const {
    std::vector<std::string> found;
    ImGuiContext& context = *ImGui::GetCurrentContext();
    const auto note = [&](const char* where, float past) {
      if (past > 1.0F) found.push_back(std::format("{}: {:.0f} px too wide", where, past));
    };
    for (const ImGuiWindow* window : context.Windows)
      if (window->WasActive && !window->SkipItems)
        note(window->Name,
             window->ContentSize.x + 2.0F * window->WindowPadding.x - window->InnerRect.GetWidth());
    for (int i = 0; i < context.Tables.GetMapSize(); ++i) {
      const ImGuiTable* table = context.Tables.TryGetMapData(i);
      if (table == nullptr || table->LastFrameActive < context.FrameCount) continue;
      for (int column = 0; column < table->ColumnsCount; ++column)
        note(std::format("{}, table column {}", table->OuterWindow->Name, column).c_str(),
             table->Columns[column].ContentMaxXUnfrozen - table->Columns[column].WorkMaxX);
    }
    // A tab narrower than its name shows it with "…".
    for (int i = 0; i < context.TabBars.GetMapSize(); ++i) {
      ImGuiTabBar* bar = context.TabBars.TryGetMapData(i);
      if (bar == nullptr || bar->CurrFrameVisible < context.FrameCount) continue;
      for (ImGuiTabItem& tab : bar->Tabs)
        note(std::format("the tab {}", ImGui::TabBarGetTabName(bar, &tab)).c_str(),
             tab.ContentWidth - tab.Width);
    }
    return found;
  }

  // Types text in the field of this identifier, then Enter: the menu is left in the frame that takes it.
  void type(const char* field, const char* text) {
    ImGui::GetCurrentContext()->NavInputSource = ImGuiInputSource_Keyboard;  // a field only opens to a key
    press(field);
    ImGuiIO& io = ImGui::GetIO();
    io.AddInputCharactersUTF8(text);
    frame();
    io.AddKeyEvent(ImGuiKey_Enter, true);
    frame();
    io.AddKeyEvent(ImGuiKey_Enter, false);
  }

  // Drags the handle of the slider named label with the mouse, a pixel at a time, from the right end of its
  // rail to the left end or until seen, called after each step, returns false.
  template <class Seen>
  void drag_left(const char* label, Seen seen) {
    // The keyboard activation notes the control's rectangle, which ImGui keeps for its navigation highlight.
    press(("##" + std::string(label)).c_str());
    ImGuiWindow* window = ImGui::GetCurrentContext()->NavWindow;
    const ImRect rail = ImGui::WindowRectRelToAbs(window, window->NavRectRel[ImGuiNavLayer_Main]);
    ImGui::ClearActiveID();
    ImGuiIO& io = ImGui::GetIO();
    const float y = rail.GetCenter().y;
    io.AddMousePosEvent(rail.Max.x - 1.0F, y);
    frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    frame();
    for (float x = rail.Max.x - 1.0F; x >= rail.Min.x && seen(); x -= 1.0F) {
      io.AddMousePosEvent(x, y);
      frame();
    }
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    settle();
  }

  // The text of one frame of the menu.
  std::string text() {
    logged().clear();
    frame(0, true);
    return logged();
  }

  SettingsPanel panel;
  PlaySettings running;  // what plays: the direct settings go into it at once
  SettingsChoices choices;
  std::vector<Input> actions;
  std::optional<PlaySettings> reopen;   // the last "Apply (reloads the video)"
  std::optional<PlaySettings> restart;  // the last "Apply (restarts the player)"
  bool asked_frames = false;            // busy after one of the frames: drawn again even while paused

  // One round of the player: its menu, open or not.
  void round() { frame(); }

 private:
  static std::string& logged() {
    static std::string text;
    return text;
  }

  // The windows of the last frame: an item takes its identifier from the one it is in.
  static std::vector<ImGuiID> windows() {
    std::vector<ImGuiID> seeds;
    for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
      if (window->WasActive) seeds.push_back(window->ID);
    return seeds;
  }

  void settle() {
    for (int i = 0; i < 4; ++i) frame();
  }

  void dress(const RigWindow& window) {
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = window.size;
    scale_ = window.scale;
    io.Fonts->Clear();
    state_.bold = load_fonts(*io.Fonts, fallbacks_, theme_font(UiTheme::Classic)).bold;
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowPadding = {14.0F, 12.0F};
    style.FramePadding = {10.0F, 6.0F};
    style.ItemSpacing = {10.0F, 8.0F};
    style.ItemInnerSpacing = {8.0F, 6.0F};
    style.ScaleAllSizes(scale_);
    style.FontSizeBase = kUiFontSize;
    style.FontScaleDpi = scale_;
  }

  void frame(ImGuiID pressed = 0, bool log = false) {
    if (auto answered = panel.folder_answer(running)) running = std::move(*answered);
    ImGui::NewFrame();
    if (pressed != 0) ImGui::ActivateItemByID(pressed);
    if (context_menu_ != 0) ImGui::OpenPopupEx(context_menu_);
    if (log) ImGui::LogToClipboard();
    SettingsPanel::Result result = panel.draw(running, choices, scale_, actions, PanelBackdrop::Video);
    if (log) ImGui::LogFinish();
    ImGui::Render();
    asked_frames = asked_frames || panel.busy();
    if (result.live) running = std::move(*result.live);
    if (result.reopen) reopen = std::move(result.reopen);
    if (result.restart) restart = std::move(result.restart);
  }

  panel::State state_;
  ImGuiID context_menu_ = 0;  // the right-click menu the next frame opens
  float scale_ = 1.0F;
  std::vector<FontFile> fallbacks_;
};

}  // namespace kirari::app::play::test
