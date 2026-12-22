// The interface's screens without a GPU: a hidden SDL window, the frames composed by ImGui and never drawn.
#include <algorithm>
#include <cstdint>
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
  explicit HiddenWindow(int width = 1280, int height = 720) {
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");
    REQUIRE(SDL_InitSubSystem(SDL_INIT_VIDEO));
    window_ = SDL_CreateWindow("ui", width, height, SDL_WINDOW_HIDDEN);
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

void point_at(PlayerUi& ui, float x, float y, std::int64_t now_us, std::vector<Input>& actions) {
  SDL_Event move{};
  move.type = SDL_EVENT_MOUSE_MOTION;
  move.motion.x = x;
  move.motion.y = y;
  ui.handle(move, now_us, actions);
}

void turn_wheel(PlayerUi& ui, float notches, std::int64_t now_us, std::vector<Input>& actions) {
  SDL_Event wheel{};
  wheel.type = SDL_EVENT_MOUSE_WHEEL;
  wheel.wheel.y = notches;
  ui.handle(wheel, now_us, actions);
}

bool changes_volume(const Input& input) {
  if (std::holds_alternative<VolumeStep>(input)) return true;
  const auto* command = std::get_if<Command>(&input);
  return command != nullptr && std::holds_alternative<cmd::SetVolume>(*command);
}

TEST_CASE("The wheel beside the home screen's cards does not touch the volume", "[app][ui]") {
  const HiddenWindow hidden;
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  std::vector<Input> actions;
  HomeView view;
  const auto compose = [&] {
    for (int i = 0; i < 2; ++i) static_cast<void>((*ui)->home(host_now_us(), view, actions));
  };
  compose();
  point_at(**ui, 100.0F, 40.0F, host_now_us(), actions);  // the black above the card
  compose();
  REQUIRE_FALSE(ImGui::GetIO().WantCaptureMouse);
  turn_wheel(**ui, -1.0F, host_now_us(), actions);
  compose();
  CHECK(std::ranges::none_of(actions, changes_volume));
}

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
    point_at(**ui, 800.0F, 300.0F, host_now_us(), actions);  // over the panel
    compose();
    compose();
    REQUIRE(ImGui::GetIO().WantCaptureMouse);
    turn_wheel(**ui, -1.0F, host_now_us(), actions);
    CHECK(std::ranges::none_of(actions, changes_volume));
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

// A double click on a line of the home screen: its second press waits in SDL's queue while the video loads.
TEST_CASE("A click made before the video opened does not pause it", "[app][ui]") {
  constexpr Uint64 kOpenedNs = 10'000'000'000;
  constexpr Uint64 kMsNs = 1'000'000;
  const HiddenWindow hidden;
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  const ControlsView view{.position_us = 60'000'000, .duration_us = 1'440'000'000};
  std::int64_t now = 100'000'000;
  std::vector<Input> actions;
  const auto click = [&](Uint64 at_ns, Uint8 clicks) {
    for (const SDL_EventType type : {SDL_EVENT_MOUSE_BUTTON_DOWN, SDL_EVENT_MOUSE_BUTTON_UP}) {
      SDL_Event event{};
      event.type = type;
      event.common.timestamp = at_ns;
      event.button.windowID = SDL_GetWindowID(hidden.get());
      event.button.button = SDL_BUTTON_LEFT;
      event.button.clicks = clicks;
      event.button.x = 640.0F;
      event.button.y = 200.0F;
      (*ui)->handle(event, now, actions);
    }
  };
  // What the clicks did after half a second of playback, past the double click's interval.
  const auto played = [&] {
    for (const std::int64_t end = now + 500'000; now < end; now += kUiFrameUs)
      static_cast<void>((*ui)->frame(now, view, actions));
    std::vector<Input> done;
    std::swap(done, actions);
    return done;
  };
  const auto pauses = [](const std::vector<Input>& done) {
    return done.size() == 1 && std::holds_alternative<Command>(done[0]) &&
           std::holds_alternative<cmd::TogglePause>(std::get<Command>(done[0]));
  };

  click(kOpenedNs - (900 * kMsNs), 1);  // read during the preparation
  (*ui)->ignore_earlier_clicks(kOpenedNs);
  click(kOpenedNs - (500 * kMsNs), 2);
  CHECK(played().empty());
  // The end of a double click that began before; a click of its own pauses.
  click(kOpenedNs + (10 * kMsNs), 2);
  CHECK(played().empty());
  click(kOpenedNs + (2000 * kMsNs), 1);
  CHECK(pauses(played()));
}

}  // namespace
}  // namespace kirari::app::play
