// The console in the player's interface: opened over the video and the home screen, fed as the log goes,
// copied and closed.
#include "app/play/ui/log_console.h"

#include <cmath>
#include <cstddef>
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
  void resize(int width, int height) {
    REQUIRE(SDL_SetWindowSize(window_, width, height));
    REQUIRE(SDL_SyncWindow(window_));
    SDL_Event event{};
    event.type = SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED;
    ui->handle(event, now, actions);
  }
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

  rig.resize(700, 420);  // lines wrapped again, in a lower window
  rig.play();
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

TEST_CASE("Console: a full history drops its oldest lines without moving the reader", "[app][console]") {
  ConsoleRig rig;  // the ImGui context
  ImGui::GetIO().DisplaySize = {1280.0F, 720.0F};
  LogHistory history;
  for (std::size_t i = 0; i < LogHistory::kKept; ++i) history.add(line_of("a line"));
  LogConsole console(history);
  console.toggle();
  const auto draw = [&] {
    for (int i = 0; i < 3; ++i) {
      ImGui::NewFrame();
      console.draw(1.0F);
      ImGui::EndFrame();
    }
  };
  draw();
  ImGuiWindow* lines = ImGui::FindWindowByID(ConsoleRig::lines()->ID);
  ImGui::SetScrollY(lines, 5000.0F);
  draw();
  REQUIRE(lines->Scroll.y == 5000.0F);
  for (int i = 0; i < 100; ++i) history.add(line_of("a line"));
  draw();
  const float row = lines->ContentSize.y / static_cast<float>(LogHistory::kKept);
  CHECK(std::abs(5000.0F - 100.0F * row - lines->Scroll.y) <= 2.0F);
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

TEST_CASE("Console: it leaves the playback bar in view", "[app][console]") {
  ConsoleRig rig(1280, 720, 200);
  PlaySettings settings;
  settings.ui_scale = 200;
  settings.theme = UiTheme::Minimal;  // its volume stands along the right edge
  rig.ui->set_running(settings);
  rig.ui->toggle_console();
  rig.play();
  const ImGuiWindow* console = ConsoleRig::shown();
  REQUIRE(console != nullptr);
  CHECK(console->Pos.x + console->Size.x <= 1280.0F - controls_side(2.0F));
  CHECK(console->Pos.y + console->Size.y <= 720.0F - controls_height({1280.0F, 720.0F}, 2.0F));
}

TEST_CASE("Console: the home screen and a preparation show it too", "[app][console]") {
  ConsoleRig rig;
  rig.ui->toggle_console();
  HomeView home;
  for (int i = 0; i < 4; ++i) static_cast<void>(rig.ui->home(rig.now += kUiFrameUs, home, rig.actions));
  CHECK(ConsoleRig::shown() != nullptr);
  CHECK(home.behind);  // the arrows do not go through the videos under it
  // The next video prepares its engine: the console stays, and Escape still closes it.
  static_cast<void>(rig.ui->preparation(rig.now += kUiFrameUs, PrepareView{}, &rig.actions));
  CHECK(ConsoleRig::shown() != nullptr);
  CHECK(rig.press(SDLK_ESCAPE));
  static_cast<void>(rig.ui->preparation(rig.now += kUiFrameUs, PrepareView{}, &rig.actions));
  CHECK(ConsoleRig::shown() == nullptr);
}

TEST_CASE("Console: a click on \"Copy\" fills the clipboard and says so on the button", "[app][console]") {
  ConsoleRig rig;
  log_history().add(line_of("GPU lost", spdlog::level::err));
  rig.ui->toggle_console();
  rig.play();
  const ImGuiWindow* console = ConsoleRig::shown();
  REQUIRE(console != nullptr);
  // The third of four equal buttons, above the lines.
  const float x = console->Pos.x + console->Size.x * 0.625F;
  const float y = ConsoleRig::lines()->Pos.y - 20.0F;
  for (const SDL_EventType type :
       {SDL_EVENT_MOUSE_MOTION, SDL_EVENT_MOUSE_BUTTON_DOWN, SDL_EVENT_MOUSE_BUTTON_UP}) {
    SDL_Event event{};
    event.type = type;
    event.common.timestamp = SDL_GetTicksNS();
    if (type == SDL_EVENT_MOUSE_MOTION) {
      event.motion.x = x;
      event.motion.y = y;
    } else {
      event.button.button = SDL_BUTTON_LEFT;
      event.button.clicks = 1;
      event.button.x = x;
      event.button.y = y;
    }
    rig.ui->handle(event, rig.now, rig.actions);
    rig.play();
  }
  CHECK(std::string_view(ImGui::GetClipboardText()).ends_with("[error] app: GPU lost\n"));
  rig.play(60);
  CHECK(rig.actions.empty());  // no pause under the console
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
