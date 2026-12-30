// The console in the player's interface: opened over the video and the home screen, fed as the log goes,
// copied and closed.
#include "app/play/ui/log_console.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <SDL3/SDL.h>
#include <catch2/catch_test_macros.hpp>
#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/ui/ui.h"
#include "core/log_history.h"

namespace kirari::app::play {
namespace {

LogLine line_of(std::string text, spdlog::level::level_enum level = spdlog::level::info) {
  return {.time = "18:42:10", .module = "app", .text = std::move(text), .level = level};
}

// The interface in a hidden window, over a video that plays with its bar hidden.
class ConsoleRig {
 public:
  explicit ConsoleRig(int width = 1280, int height = 720, int scale_percent = 100) {
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");
    REQUIRE(SDL_InitSubSystem(SDL_INIT_VIDEO));
    window_ = SDL_CreateWindow("ui", width, height, SDL_WINDOW_HIDDEN);
    REQUIRE(window_ != nullptr);
    FontSearch fonts = FontSearch::start();
    auto made = PlayerUi::create(window_, "ui", fonts);
    REQUIRE(made);
    ui = std::move(*made);
    PlaySettings settings;
    settings.ui_scale = scale_percent;
    ui->set_running(settings);
  }
  ~ConsoleRig() {
    ui.reset();
    SDL_DestroyWindow(window_);
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
    SDL_ResetHint(SDL_HINT_VIDEO_DRIVER);
  }
  ConsoleRig(const ConsoleRig&) = delete;
  ConsoleRig& operator=(const ConsoleRig&) = delete;

  void play(int frames = 12) {
    for (int i = 0; i < frames; ++i) static_cast<void>(ui->frame(now += kUiFrameUs, view, actions));
  }
  static const ImGuiWindow* shown(const char* part = "##console") {
    for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
      if (window->Active && std::string_view(window->Name).starts_with(part)) return window;
    return nullptr;
  }
  static const ImGuiWindow* lines() { return shown("##console/##lines"); }
  bool press(SDL_Keycode key) {
    SDL_Event down{};
    down.type = SDL_EVENT_KEY_DOWN;
    down.key.key = key;
    return ui->handle(down, now, actions);
  }

  std::unique_ptr<PlayerUi> ui;
  std::vector<Input> actions;
  std::int64_t now = 100'000'000;
  ControlsView view{.position_us = 10'000'000, .duration_us = 60'000'000};

 private:
  SDL_Window* window_ = nullptr;
};

TEST_CASE("Console: opened over a video whose bar is hidden, Escape closes it", "[app][console]") {
  ConsoleRig rig;
  rig.play();
  CHECK_FALSE(rig.press(SDLK_ESCAPE));  // closed: Escape stays the player's
  rig.ui->toggle_console();
  rig.play();
  CHECK(ConsoleRig::shown() != nullptr);
  CHECK(rig.press(SDLK_ESCAPE));
  rig.play();
  CHECK(ConsoleRig::shown() == nullptr);
  CHECK(rig.ui->frame(rig.now += kUiFrameUs, rig.view, rig.actions).draw == nullptr);
}

TEST_CASE("Console: it follows the last line, and leaves a reader where they scrolled", "[app][console]") {
  ConsoleRig rig;
  for (int i = 0; i < 200; ++i) log_history().add(line_of("line " + std::to_string(i)));
  rig.ui->toggle_console();
  rig.play();
  const ImGuiWindow* lines = ConsoleRig::lines();
  REQUIRE(lines != nullptr);
  REQUIRE(lines->ScrollMax.y > 0.0F);
  CHECK(lines->Scroll.y == lines->ScrollMax.y);
  const float before = lines->ScrollMax.y;
  log_history().add(line_of("one more"));
  rig.play();
  CHECK(lines->ScrollMax.y > before);
  CHECK(lines->Scroll.y == lines->ScrollMax.y);

  SDL_Event event{};
  event.type = SDL_EVENT_MOUSE_MOTION;
  event.motion.x = lines->Pos.x + 50.0F;
  event.motion.y = lines->Pos.y + 50.0F;
  rig.ui->handle(event, rig.now, rig.actions);
  rig.play();
  event = {};
  event.type = SDL_EVENT_MOUSE_WHEEL;
  event.wheel.y = 3.0F;
  rig.actions.clear();
  rig.ui->handle(event, rig.now, rig.actions);
  rig.play();
  CHECK(rig.actions.empty());  // the volume does not move
  const float read_at = lines->Scroll.y;
  CHECK(read_at < lines->ScrollMax.y);
  log_history().add(line_of("another"));
  rig.play();
  CHECK(lines->Scroll.y == read_at);
}

TEST_CASE("Console: it stays inside a small window at a large scale", "[app][console]") {
  ConsoleRig rig(640, 360, 200);
  rig.ui->toggle_console();
  rig.play();
  const ImGuiWindow* console = ConsoleRig::shown();
  REQUIRE(console != nullptr);
  CHECK(console->Pos.x + console->Size.x <= 640.0F);
  CHECK(console->Pos.y + console->Size.y <= 360.0F);
}

TEST_CASE("Console: the home screen shows it too", "[app][console]") {
  ConsoleRig rig;
  rig.ui->toggle_console();
  HomeView home;
  for (int i = 0; i < 4; ++i) static_cast<void>(rig.ui->home(rig.now += kUiFrameUs, home, rig.actions));
  CHECK(ConsoleRig::shown() != nullptr);
}

TEST_CASE("Console: \"Copy\" gives the lines shown", "[app][console]") {
  ConsoleRig rig;  // the ImGui context
  ImGui::GetIO().DisplaySize = {1280.0F, 720.0F};
  LogHistory history;
  history.add(line_of("log: kirari.log"));
  history.add(line_of("GPU lost", spdlog::level::err));
  LogConsole console(history);
  console.toggle();
  for (int i = 0; i < 2; ++i) {
    ImGui::NewFrame();
    console.draw(1.0F);
    ImGui::EndFrame();
  }
  CHECK_FALSE(console.due());
  CHECK(console.text() == "18:42:10 [info] app: log: kirari.log\n18:42:10 [error] app: GPU lost\n");
  console.show_problems_only(true);
  CHECK(console.text() == "18:42:10 [error] app: GPU lost\n");
  history.add(line_of("one more"));
  CHECK(console.due());
}

}  // namespace
}  // namespace kirari::app::play
