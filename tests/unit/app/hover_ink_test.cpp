// The spreading hover (hover_ink.h), in a real ImGui frame without rendering: the hovered button takes back
// its idle colour, then the hover colour wins it over from the pointer's entry point.
#include "app/play/ui/hover_ink.h"

#include <algorithm>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>
#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/ui/motion.h"

namespace kirari::app::play {
namespace {

class Frame {
 public:
  Frame() {
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(800.0F, 600.0F);
    io.DeltaTime = 1.0F / 60.0F;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    ImGui::StyleColorsDark();
    mark_hover_colors(ImGui::GetStyle());
  }
  ~Frame() { ImGui::DestroyContext(); }
  Frame(const Frame&) = delete;
  Frame& operator=(const Frame&) = delete;
};

struct Seen {
  int hovered = 0;  // vertices in the hover colour (marked or drawn by the circle)
  int rest = 0;     // vertices in the idle colour
  float ink_right = 0.0F;
};

// A frame: a 300 × 60 button at (100, 100), the pointer at mouse; what the window's list carries.
Seen draw(ImVec2 mouse, std::int64_t now_us) {
  ImGui::GetIO().MousePos = mouse;
  ImGui::NewFrame();
  ImGui::SetNextWindowPos(ImVec2(0.0F, 0.0F));
  ImGui::SetNextWindowSize(ImVec2(600.0F, 400.0F));
  ImGui::Begin("fenêtre", nullptr, ImGuiWindowFlags_NoDecoration);
  ImGui::SetCursorScreenPos(ImVec2(100.0F, 100.0F));
  ImGui::Button("bouton", ImVec2(300.0F, 60.0F));
  const ImDrawList* list = ImGui::GetWindowDrawList();
  ImGui::End();
  spread_hover_ink(now_us);
  const ImGuiStyle& style = ImGui::GetStyle();
  const ImU32 mark = ImGui::ColorConvertFloat4ToU32(style.Colors[ImGuiCol_ButtonHovered]);
  const ImU32 real = mark ^ (1U << IM_COL32_R_SHIFT);
  const ImU32 rest = ImGui::ColorConvertFloat4ToU32(style.Colors[ImGuiCol_Button]);
  Seen seen;
  for (const ImDrawVert& v : list->VtxBuffer) {
    if (v.col == mark || v.col == real) {
      ++seen.hovered;
      seen.ink_right = std::max(seen.ink_right, v.pos.x);
    }
    if (v.col == rest) ++seen.rest;
  }
  ImGui::Render();
  return seen;
}

}  // namespace

TEST_CASE("Le survol d'un bouton s'étale depuis le point d'entrée du pointeur", "[app][motion]") {
  set_reduced_motion(false);
  const Frame frame;
  draw(ImVec2(-10.0F, -10.0F), 0);
  draw(ImVec2(105.0F, 130.0F), 16'000);  // ImGui sees the window hovered at the next frame
  const Seen entering = draw(ImVec2(105.0F, 130.0F), 32'000);
  CHECK(entering.rest > 0);  // the background starts again from its idle colour
  const Seen spreading = draw(ImVec2(105.0F, 130.0F), 60'000);
  CHECK(spreading.hovered > 0);
  CHECK(spreading.ink_right < 400.0F);  // starting from the left, it has not yet reached the right edge
  const Seen covered = draw(ImVec2(105.0F, 130.0F), 1'000'000);
  CHECK(covered.hovered > 0);
  CHECK(covered.rest == 0);
}

TEST_CASE("Le survol s'étale aussi sur un bouton aux coins arrondis en texture", "[app][motion]") {
  // ImGui's rounded corners come from a texture: the background is a grid of tiles, plus an outline; the
  // circle must still be drawn on it while it grows, without waiting for the end to show the hover.
  set_reduced_motion(false);
  const Frame frame;
  ImGui::GetStyle().FrameRounding = 8.0F;
  draw(ImVec2(-10.0F, -10.0F), 0);
  draw(ImVec2(105.0F, 130.0F), 16'000);
  draw(ImVec2(105.0F, 130.0F), 32'000);
  const Seen spreading = draw(ImVec2(105.0F, 130.0F), 60'000);
  CHECK(spreading.hovered > 0);
  CHECK(spreading.rest > 0);
  CHECK(spreading.ink_right < 400.0F);
}

}  // namespace kirari::app::play
