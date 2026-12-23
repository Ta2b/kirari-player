// The menu controls drawn in a real ImGui frame: a button setting away from its default value must not make
// ImGui refuse its "Reset" menu (the button group has no id).
#include "app/play/ui/menu/panel_controls.h"

#include <array>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <imgui.h>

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

// The rail would slide under the pointer that drags its handle: "Max (144 fps)" is longer than "143 fps", and
// the value turns bold when it leaves its default.
TEST_CASE("A slider whose longest text is known keeps its rail when the value changes", "[app][panel]") {
  const Frame frame;
  std::vector<FontFile> fallbacks;
  panel::State state;
  ImGuiIO& io = ImGui::GetIO();
  io.Fonts->Clear();  // the interface font takes the place of ImGui's
  load_fonts(*io.Fonts, fallbacks, state.bold);
  unsigned char* pixels = nullptr;
  int side = 0;
  io.Fonts->GetTexDataAsRGBA32(&pixels, &side, &side);
  io.UserData = &state;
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
