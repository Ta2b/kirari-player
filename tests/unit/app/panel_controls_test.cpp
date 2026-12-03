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

}  // namespace kirari::app::play
