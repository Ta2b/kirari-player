// The menu controls drawn in a real ImGui frame: a button setting away from its default value must not make
// ImGui refuse its "Reset" menu (the button group has no id).
#include "app/play/ui/menu/panel_controls.h"

#include <array>
#include <string>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_chain_tabs.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/ui_fonts.h"

namespace kirari::app::play {
namespace {

enum class Mode { Auto, On, Off };

// An ImGui frame without rendering: context, built atlas, a window.
class Frame {
 public:
  Frame() {
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // no imgui.ini written in the current folder
    io.DisplaySize = ImVec2(800.0F, 600.0F);
    io.DeltaTime = 1.0F / 60.0F;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
  }
  ~Frame() { ImGui::DestroyContext(); }
  Frame(const Frame&) = delete;
  Frame& operator=(const Frame&) = delete;
};

// The same with the menu's fonts and layout state (panel_state.h).
class MenuFrame {
 public:
  MenuFrame() {
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->Clear();  // the interface font takes the place of ImGui's
    state_.bold = load_fonts(*io.Fonts, fallbacks_, theme_font(UiTheme::Classic)).bold;
    unsigned char* pixels = nullptr;
    int side = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &side, &side);
    io.UserData = &state_;
  }

 private:
  Frame frame_;
  std::vector<FontFile> fallbacks_;
  panel::State state_;
};

// What a window of this width draws, read back through ImGui's log.
template <class Draw>
std::string drawn(float width, Draw draw) {
  static std::string text;
  text.clear();
  ImGui::GetPlatformIO().Platform_SetClipboardTextFn = [](ImGuiContext*, const char* copied) {
    text = copied;
  };
  for (int i = 0; i < 2; ++i) {  // the first frame lays the window out
    ImGui::NewFrame();
    ImGui::SetNextWindowSize(ImVec2(width, 400.0F));
    ImGui::Begin("menu");
    ImGui::LogToClipboard();
    draw();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
  }
  return text;
}

}  // namespace

TEST_CASE("A button choice away from its default is drawn with its reset menu", "[app][panel]") {
  const Frame frame;
  constexpr std::array<panel::Option<Mode>, 3> kOptions{{{.value = Mode::Auto, .name = "Auto"},
                                                         {.value = Mode::On, .name = "On"},
                                                         {.value = Mode::Off, .name = "Off"}}};
  Mode mode = Mode::On;
  for (int i = 0; i < 3; ++i) {
    ImGui::NewFrame();
    ImGui::SetNextWindowSize(ImVec2(700.0F, 400.0F));
    ImGui::Begin("menu");
    panel::choice<Mode>("HDR", mode, Mode::Auto, kOptions, {});
    // A second setting of the same kind in the same window: each has its own menu.
    Mode other = Mode::Off;
    panel::choice<Mode>("Other", other, Mode::Auto, kOptions, {});
    ImGui::End();
    ImGui::Render();
  }
  CHECK(mode == Mode::On);
}

// Right-clicking the buttons opens the setting's menu, whose entry restores the default.
TEST_CASE("A button choice away from its default is reset by right-click", "[app][panel]") {
  const Frame frame;
  constexpr std::array<panel::Option<Mode>, 3> kOptions{{{.value = Mode::Auto, .name = "Auto"},
                                                         {.value = Mode::On, .name = "On"},
                                                         {.value = Mode::Off, .name = "Off"}}};
  Mode mode = Mode::On;
  ImVec2 center;
  bool changed = false;
  bool open = false;
  const auto draw = [&] {
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.0F, 0.0F));
    ImGui::SetNextWindowSize(ImVec2(700.0F, 400.0F));
    ImGui::Begin("menu");
    changed = panel::choice<Mode>("HDR", mode, Mode::Auto, kOptions, {}) || changed;
    const ImVec2 lo = ImGui::GetItemRectMin();
    const ImVec2 hi = ImGui::GetItemRectMax();
    center = ImVec2((lo.x + hi.x) / 2.0F, (lo.y + hi.y) / 2.0F);
    open = ImGui::IsPopupOpen("HDR##reset");
    ImGui::End();
    ImGui::Render();
  };
  ImGuiIO& io = ImGui::GetIO();
  draw();
  draw();
  // The right click, pressed then released on the buttons: the menu opens, the value stays.
  io.AddMousePosEvent(center.x, center.y);
  draw();
  io.AddMouseButtonEvent(1, true);
  draw();
  io.AddMouseButtonEvent(1, false);
  draw();
  draw();
  REQUIRE(open);
  CHECK(mode == Mode::On);
  CHECK_FALSE(changed);
  // The menu entry, under the pointer: "Reset to default".
  const ImGuiStyle& style = ImGui::GetStyle();
  io.AddMousePosEvent(center.x + 20.0F, center.y + style.WindowPadding.y + ImGui::GetFontSize() / 2.0F);
  draw();
  io.AddMouseButtonEvent(0, true);
  draw();
  io.AddMouseButtonEvent(0, false);
  draw();
  CHECK(mode == Mode::Auto);
  CHECK(changed);
  draw();
  CHECK_FALSE(open);
}

// Three buttons are one control: Tab goes from it to the next one, a checkbox here, whatever the choice. The
// assistant is walked through that way.
TEST_CASE("The Tab key stops once on a button choice, on the current one", "[app][panel]") {
  const MenuFrame frame;
  constexpr std::array<panel::Option<Mode>, 3> kOptions{{{.value = Mode::Auto, .name = "Auto"},
                                                         {.value = Mode::On, .name = "On"},
                                                         {.value = Mode::Off, .name = "Off"}}};
  Mode mode = Mode::On;
  bool after = false;
  ImGuiIO& io = ImGui::GetIO();
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
  const auto draw = [&] {
    ImGui::NewFrame();
    ImGui::SetNextWindowSize(ImVec2(700.0F, 400.0F));
    ImGui::Begin("menu");
    panel::choice<Mode>("HDR", mode, Mode::Auto, kOptions, {});
    panel::toggle("after", after);
    ImGui::End();
    ImGui::Render();
  };
  const auto press = [&](ImGuiKey key) {
    for (const bool down : {true, false}) {
      io.AddKeyEvent(key, down);
      for (int i = 0; i < 3; ++i) draw();
    }
  };
  for (int i = 0; i < 3; ++i) draw();
  press(ImGuiKey_Tab);
  press(ImGuiKey_Space);
  CHECK(mode == Mode::On);
  press(ImGuiKey_Tab);
  press(ImGuiKey_Space);
  CHECK(mode == Mode::On);
  CHECK(after);
}

TEST_CASE("A choice whose names do not fit in buttons becomes a list", "[app][panel]") {
  const Frame frame;
  constexpr std::array<panel::Option<Mode>, 3> kOptions{{{.value = Mode::Auto, .name = "Performance"},
                                                         {.value = Mode::On, .name = "Balanced"},
                                                         {.value = Mode::Off, .name = "Quality"}}};
  Mode mode = Mode::On;
  const auto variant = [&] { panel::choice<Mode>("Variant", mode, Mode::Auto, kOptions, {}); };
  CHECK(drawn(700.0F, variant).contains("Performance"));
  const std::string narrow = drawn(180.0F, variant);
  CHECK_FALSE(narrow.contains("Performance"));  // a closed list only shows its choice
  CHECK(narrow.contains("Balanced"));
}

TEST_CASE("A list narrower than its choice cuts it with an ellipsis", "[app][panel]") {
  const Frame frame;
  const auto list = [](const char* preview) {
    return [preview] {
      ImGui::SetNextItemWidth(-1.0F);
      if (panel::begin_combo("##model", preview)) ImGui::EndCombo();
    };
  };
  CHECK(drawn(400.0F, list("RIFE 4.22 lite (recommended)")).contains("RIFE 4.22 lite (recommended)"));
  const std::string narrow = drawn(160.0F, list("RIFE 4.22 lite (recommended)"));
  CHECK(narrow.contains("RIFE 4.22"));
  CHECK(narrow.contains("…"));
  // What follows "##" is not on screen: it takes no room.
  CHECK(drawn(160.0F, list("Off##a_long_identifier_that_is_never_shown")).contains("{ Off }"));
}

TEST_CASE("A text wider than its box is broken into lines", "[app][panel]") {
  const Frame frame;
  const auto height = [](float width) {
    float tall = 0.0F;
    std::ignore = drawn(width, [&] {
      panel::button("Copy the report and open the page");
      tall = ImGui::GetItemRectSize().y;
      CHECK(ImGui::GetItemRectMax().x <= ImGui::GetWindowPos().x + ImGui::GetWindowWidth());
      bool on = false;
      panel::checkbox("Shift the audio by the playback delay", &on);
      CHECK(ImGui::GetItemRectMax().x <= ImGui::GetWindowPos().x + ImGui::GetWindowWidth());
    });
    return tall;
  };
  CHECK(height(170.0F) > height(500.0F));
}

TEST_CASE("A greyed button choice still shows which one is chosen", "[app][panel]") {
  const Frame frame;
  ImGui::GetStyle().Colors[ImGuiCol_Button] = theme::colors().raised;
  constexpr std::array<panel::Choice, 2> kNames{{{.name = "Steady"}, {.name = "Highest rate"}}};
  const auto colors = [&](int chosen) {
    std::vector<ImU32> seen;
    for (int i = 0; i < 2; ++i) {  // the first frame lays the window out
      ImGui::NewFrame();
      ImGui::SetNextWindowSize(ImVec2(700.0F, 400.0F));
      ImGui::Begin("menu");
      ImGui::BeginDisabled();
      panel::segments("##pacing", chosen, kNames, 400.0F, false);
      ImGui::EndDisabled();
      seen.clear();
      for (const ImDrawVert& vertex : ImGui::GetWindowDrawList()->VtxBuffer) seen.push_back(vertex.col);
      ImGui::End();
      ImGui::Render();
    }
    return seen;
  };
  CHECK(colors(0) != colors(1));
}

TEST_CASE("The frame pacing stays shown, greyed, with the interpolation off", "[app][panel]") {
  const MenuFrame frame;
  i18n::set_language(i18n::Language::English);
  SettingsChoices choices;
  choices.rife_available = true;
  PlaySettings settings;
  const auto tab = [&] { return drawn(1'000.0F, [&] { fluidity_tab(settings, choices); }); };
  REQUIRE(settings.rife_auto);
  CHECK(tab().contains("Highest rate"));

  settings.rife_auto = false;  // as the list's "Off" writes it
  settings.rife_factor = 0;
  const std::string off = tab();
  CHECK(off.contains("Highest rate"));
  CHECK_FALSE(off.contains("Fixed"));

  settings.rife_factor = 2;  // --rife=2
  const std::string fixed = tab();
  CHECK(fixed.contains("Fixed (×2)"));
  CHECK_FALSE(fixed.contains("Highest rate"));
}

// The rail would slide under the pointer that drags its handle: "Max (144 fps)" is longer than "143 fps", and
// the value turns bold when it leaves its default.
TEST_CASE("A slider whose longest text is known keeps its rail when the value changes", "[app][panel]") {
  const MenuFrame frame;
  const auto rail = [](const std::string& value, bool modified) {
    ImGui::NewFrame();
    ImGui::SetNextWindowSize(ImVec2(400.0F, 200.0F));
    ImGui::Begin("menu");
    int at = 1;
    {
      const panel::BoldIf bold(modified);
      panel::slider_int("##limit", &at, 0, 2, value, ImGuiSliderFlags_AlwaysClamp, "Max (144 fps)");
    }
    const float width = ImGui::GetItemRectSize().x;
    ImGui::End();
    ImGui::Render();
    return width;
  };
  rail("Max (144 fps)", false);  // the first frame lays the window out
  const float at_most = rail("Max (144 fps)", false);
  CHECK(at_most > 0.0F);
  CHECK(rail("143 fps", true) == at_most);
  CHECK(rail("30 fps", true) == at_most);
  CHECK(rail("Max (144 fps)", true) == at_most);
}

}  // namespace kirari::app::play
