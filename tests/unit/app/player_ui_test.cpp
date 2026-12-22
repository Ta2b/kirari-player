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

// A hidden window of SDL's dummy driver, for the length of a test.
class HiddenWindow {
 public:
  HiddenWindow() {
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");
    REQUIRE(SDL_InitSubSystem(SDL_INIT_VIDEO));
    window_ = SDL_CreateWindow("ui", 1280, 720, SDL_WINDOW_HIDDEN);
    REQUIRE(window_ != nullptr);
  }
  ~HiddenWindow() {
    SDL_DestroyWindow(window_);
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
    SDL_ResetHint(SDL_HINT_VIDEO_DRIVER);
  }
  HiddenWindow(const HiddenWindow&) = delete;
  HiddenWindow& operator=(const HiddenWindow&) = delete;
  SDL_Window* get() const { return window_; }

 private:
  SDL_Window* window_ = nullptr;
};

TEST_CASE("F37-03: the wheel scrolls the menu during a preparation, not the volume", "[app][ui]") {
  const HiddenWindow hidden;
  SDL_Window* window = hidden.get();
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
}

TEST_CASE("OLED care: a long pause leaves nothing of the next episode card on screen", "[app][ui]") {
  constexpr std::int64_t kS = 1'000'000;
  const HiddenWindow hidden;
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  (*ui)->controls().set_oled_care(true);
  (*ui)->set_episodes("", "Episode 2");
  const ControlsView view{.position_us = 1430 * kS, .duration_us = 1440 * kS, .paused = true};
  std::vector<Input> actions;
  std::int64_t now = 100 * kS;
  (*ui)->controls().activity(now);
  UiFrame frame = (*ui)->frame(now, view, actions);
  const auto play_until = [&](std::int64_t end) {
    while (now < end) frame = (*ui)->frame(now += kUiFrameUs, view, actions);
  };
  play_until(102 * kS);
  REQUIRE(frame.draw != nullptr);  // paused in the last seconds: the bar and the card
  play_until(100 * kS + kPausedHideUs + kS);
  CHECK(frame.draw == nullptr);
}

}  // namespace
}  // namespace kirari::app::play
