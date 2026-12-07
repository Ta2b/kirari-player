// Les commandes du menu dessinées dans une vraie image ImGui : un réglage à boutons hors de sa valeur par
// défaut ne doit pas faire refuser à ImGui son menu « Rétablir » (le groupe de boutons n'a pas
// d'identifiant).
#include "app/play/ui/menu/panel_controls.h"

#include <array>

#include <catch2/catch_test_macros.hpp>
#include <imgui.h>

namespace kirari::app::play {
namespace {

enum class Mode { Auto, On, Off };

// Une image ImGui sans rendu : contexte, atlas construit, une fenêtre.
class Frame {
 public:
  Frame() {
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // aucun imgui.ini écrit dans le dossier courant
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

TEST_CASE("Un choix à boutons hors de son défaut se dessine avec son menu de rétablissement",
          "[app][panel]") {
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
    // Un second réglage du même genre dans la même fenêtre : chacun son menu.
    Mode other = Mode::Off;
    panel::choice<Mode>("Other", other, Mode::Auto, kOptions, {});
    ImGui::End();
    ImGui::Render();
  }
  CHECK(mode == Mode::On);
}

// C2-08 : le clic droit sur les boutons ouvre le menu du réglage, dont l'entrée rétablit le défaut.
TEST_CASE("Un choix à boutons hors de son défaut se rétablit au clic droit", "[app][panel]") {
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
  // Le clic droit, pressé puis relâché sur les boutons : le menu s'ouvre, la valeur reste.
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
  // L'entrée du menu, sous le pointeur : « Rétablir la valeur par défaut ».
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

}  // namespace kirari::app::play
