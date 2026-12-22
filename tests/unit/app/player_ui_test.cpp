// The interface's screens without a GPU: a hidden SDL window, the frames composed by ImGui and never drawn.
#include <variant>
#include <vector>

#include <SDL3/SDL.h>
#include <catch2/catch_test_macros.hpp>
#include <imgui.h>

#include "app/play/ui/ui.h"
#include "core/clock.h"

namespace kirari::app::play {
namespace {

TEST_CASE("F37-03: the wheel scrolls the menu during a preparation, not the volume", "[app][ui]") {
  SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");
  REQUIRE(SDL_InitSubSystem(SDL_INIT_VIDEO));
  SDL_Window* window = SDL_CreateWindow("ui", 1280, 720, SDL_WINDOW_HIDDEN);
  REQUIRE(window != nullptr);
  {
    FontSearch fonts = FontSearch::start();
    auto ui = PlayerUi::create(window, "ui", fonts);
    REQUIRE(ui);
    std::vector<Input> actions;
    (*ui)->open_settings();
    const auto compose = [&] {
      PrepareView view;
      static_cast<void>((*ui)->preparation(host_now_us(), view, &actions));
    };
    compose();
    compose();
    SDL_Event move{};
    move.type = SDL_EVENT_MOUSE_MOTION;
    move.motion.windowID = SDL_GetWindowID(window);
    move.motion.x = 800.0F;  // over the panel
    move.motion.y = 300.0F;
    (*ui)->handle(move, host_now_us(), actions);
    compose();
    compose();
    REQUIRE(ImGui::GetIO().WantCaptureMouse);
    SDL_Event wheel{};
    wheel.type = SDL_EVENT_MOUSE_WHEEL;
    wheel.wheel.windowID = SDL_GetWindowID(window);
    wheel.wheel.y = -1.0F;
    (*ui)->handle(wheel, host_now_us(), actions);
    for (const Input& input : actions) CHECK_FALSE(std::holds_alternative<VolumeStep>(input));
  }
  SDL_DestroyWindow(window);
  SDL_QuitSubSystem(SDL_INIT_VIDEO);
  SDL_ResetHint(SDL_HINT_VIDEO_DRIVER);
}

}  // namespace
}  // namespace kirari::app::play
