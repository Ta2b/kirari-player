// Le survol qui s'étale (hover_ink.h), dans une vraie image ImGui sans rendu : le bouton survolé reprend sa
// couleur de repos, puis la couleur de survol le gagne depuis le point d'entrée du pointeur.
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
  int hovered = 0;  // sommets à la couleur de survol (marquée ou tracée par le cercle)
  int rest = 0;     // sommets à la couleur de repos
  float ink_right = 0.0F;
};

// Une image : un bouton de 300 × 60 en (100, 100), le pointeur en mouse ; ce que la liste de la fenêtre
// porte.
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
  draw(ImVec2(105.0F, 130.0F), 16'000);  // ImGui voit la fenêtre survolée à l'image suivante
  const Seen entering = draw(ImVec2(105.0F, 130.0F), 32'000);
  CHECK(entering.rest > 0);  // le fond repart de sa couleur de repos
  const Seen spreading = draw(ImVec2(105.0F, 130.0F), 60'000);
  CHECK(spreading.hovered > 0);
  CHECK(spreading.ink_right < 400.0F);  // parti de la gauche, il n'a pas encore gagné le bord droit
  const Seen covered = draw(ImVec2(105.0F, 130.0F), 1'000'000);
  CHECK(covered.hovered > 0);
  CHECK(covered.rest == 0);
}

TEST_CASE("Le survol s'étale aussi sur un bouton aux coins arrondis en texture", "[app][motion]") {
  // Les coins arrondis d'ImGui viennent d'une texture : le fond est une grille de pavés, plus un contour ; le
  // cercle doit pourtant s'y tracer pendant qu'il grandit, sans attendre la fin pour montrer le survol.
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
