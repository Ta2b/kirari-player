// The interface's screens without a GPU: a hidden SDL window, the frames composed by ImGui and never drawn.
#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <SDL3/SDL.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <imgui.h>
#include <imgui_internal.h>

#include "../../support/scratch_dir.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/i18n/i18n.h"
#include "app/play/player/latest_writer.h"
#include "app/play/session/list_tracker.h"
#include "app/play/settings/save_failure.h"
#include "app/play/ui/bar_layout.h"
#include "app/play/ui/calibration_run.h"
#include "app/play/ui/calibration_view.h"
#include "app/play/ui/card_button.h"
#include "app/play/ui/controls_draw.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/next_card.h"
#include "app/play/ui/ui.h"
#include "app/play/ui/ui_scale.h"
#include "app/play/ui/wizard.h"
#include "core/clock.h"
#include "cut_text.h"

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

struct WindowCase {
  int width, height, scale;  // in pixels, and the interface's scale in percent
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

void click_at(PlayerUi& ui, float x, float y, std::int64_t now_us, std::vector<Input>& actions) {
  for (const SDL_EventType type : {SDL_EVENT_MOUSE_BUTTON_DOWN, SDL_EVENT_MOUSE_BUTTON_UP}) {
    SDL_Event event{};
    event.type = type;
    event.common.timestamp = SDL_GetTicksNS();
    event.button.button = SDL_BUTTON_LEFT;
    event.button.clicks = 1;
    event.button.x = x;
    event.button.y = y;
    ui.handle(event, now_us, actions);
  }
}

// An episode between two others, with chapters and tracks, played in a window of this size.
class PlayedEpisode {
 public:
  PlayedEpisode(int width, int height, int scale_percent, int subtitles)
      : hidden_(width, height),
        width_(width),
        height_(height),
        scale_(scale_in_window(static_cast<float>(scale_percent) / 100, width, height)) {
    auto ui = PlayerUi::create(hidden_.get(), "ui", fonts_);
    REQUIRE(ui);
    ui_ = std::move(*ui);
    PlaySettings settings;
    settings.ui_scale = scale_percent;
    ui_->set_running(settings);
    ui_->set_episodes("Episode 1", "Episode 3", true);
    TrackMenu tracks{.audio = {{.index = 1, .label = "Japanese"}, {.index = 2, .label = "English"}},
                     .audio_selected = 1,
                     .subtitle_selected = 2 + subtitles};
    for (int i = 0; i < subtitles; ++i)
      tracks.subtitles.push_back({.index = 3 + i, .label = "Subtitles " + std::to_string(i + 1)});
    ui_->set_tracks(std::move(tracks));
  }
  // The bar shown and settled after what the mouse did.
  void play() {
    for (int i = 0; i < 20; ++i) static_cast<void>(ui_->frame(now_ += kUiFrameUs, view_, actions));
  }
  // A button of the row, by its place from the right: 0 is full screen.
  void click_button(int from_right) {
    const float x =
        static_cast<float>(width_) - (kBarPad + kBarRow * (static_cast<float>(from_right) + 0.5F)) * scale_;
    const float y = static_cast<float>(height_) - (kBarPad + kBarRow * 0.5F) * scale_;
    point_at(*ui_, x, y, now_, actions);
    play();
    click_at(*ui_, x, y, now_, actions);
    play();
  }

  // The pointer still at x points from the left (from the right if negative) and y from the bottom, for the
  // time a tooltip takes.
  void hover(float x, float y) {
    point_at(*ui_, (x < 0.0F ? static_cast<float>(width_) : 0.0F) + x * scale_,
             static_cast<float>(height_) - y * scale_, now_, actions);
    for (int i = 0; i < 40; ++i) static_cast<void>(ui_->frame(now_ += kUiFrameUs, view_, actions));
  }
  // The settings menu, opened and settled.
  const ImGuiWindow& open_settings() {
    ui_->open_settings();
    settle_settings();
    const ImGuiWindow* menu = ImGui::FindWindowByName("###settings");
    REQUIRE(menu != nullptr);
    REQUIRE(menu->WasActive);
    return *menu;
  }
  // The left button held from one point to the other; seen is called after each frame.
  template <class Seen>
  void drag(ImVec2 from, ImVec2 to, Seen seen) {
    point_at(*ui_, from.x, from.y, now_, actions);
    settle_settings();
    button(SDL_EVENT_MOUSE_BUTTON_DOWN, from);
    constexpr int kSteps = 12;
    for (int i = 0; i <= kSteps; ++i) {
      const float t = static_cast<float>(i) / kSteps;
      point_at(*ui_, from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t, now_, actions);
      draw_once();
      seen();
    }
    button(SDL_EVENT_MOUSE_BUTTON_UP, to);
    settle_settings();
  }
  void resize_window(int width, int height) {
    REQUIRE(SDL_SetWindowSize(hidden_.get(), width, height));
    REQUIRE(SDL_SyncWindow(hidden_.get()));
  }
  void draw_once() { static_cast<void>(ui_->frame(now_ += kUiFrameUs, view_, actions)); }
  void set_next(const std::string& title, bool goes_on = true) {
    ui_->set_episodes("Episode 1", title, goes_on);
  }
  void set_chapter(std::string title) { chapters_[1].title = std::move(title); }

  // The last seconds, the next episode card settled, with this message; the bar held on screen by a pause.
  // Returns the card.
  const ImGuiWindow& play_to_card(const std::string& message, bool bar_shown) {
    view_.position_us = view_.duration_us - 10'000'000;
    view_.paused = bar_shown;
    for (int i = 0; i < 60; ++i) static_cast<void>(ui_->frame(now_ += kUiFrameUs, view_, actions));
    if (!message.empty()) ui_->controls().notify(i18n::ui_tr_format("{}", message), now_);
    play();
    const ImGuiWindow* card = ImGui::FindWindowByName("##next-episode");
    REQUIRE(card != nullptr);
    REQUIRE(card->WasActive);
    return *card;
  }

  std::vector<Input> actions;

 private:
  void settle_settings() {
    for (int i = 0; i < 4; ++i) draw_once();
  }
  void button(SDL_EventType type, ImVec2 at) {
    SDL_Event event{};
    event.type = type;
    event.common.timestamp = SDL_GetTicksNS();
    event.button.button = SDL_BUTTON_LEFT;
    event.button.clicks = 1;
    event.button.x = at.x;
    event.button.y = at.y;
    ui_->handle(event, now_, actions);
    draw_once();
  }

  HiddenWindow hidden_;
  FontSearch fonts_ = FontSearch::start();
  std::unique_ptr<PlayerUi> ui_;
  std::vector<ChapterMark> chapters_{{.start_us = 0, .title = "Prologue"},
                                     {.start_us = 60'000'000, .title = "Part A"}};
  ControlsView view_{.position_us = 100'000'000, .duration_us = 1'420'000'000, .chapters = chapters_};
  int width_;
  int height_;
  float scale_;
  std::int64_t now_ = 100'000'000;
};

const ImGuiWindow* open_popup() {
  const ImGuiContext& context = *ImGui::GetCurrentContext();
  return context.OpenPopupStack.empty() ? nullptr : context.OpenPopupStack.back().Window;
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
  point_at(**ui, 100.0F, 40.0F, host_now_us(), actions);  // the ground above the videos
  compose();
  turn_wheel(**ui, -1.0F, host_now_us(), actions);
  compose();
  CHECK(std::ranges::none_of(actions, changes_volume));
}

TEST_CASE("Home: the pointer takes the choice of a video back from the arrows when it moves", "[app][ui]") {
  const HiddenWindow hidden;
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  std::vector<Input> actions;
  HomeView view;
  view.recent = {RecentRow{.file = "/a/1.mkv", .title = "One"},
                 RecentRow{.file = "/a/2.mkv", .title = "Two"}};
  const auto compose = [&](int frames = 2) {
    for (int i = 0; i < frames; ++i) static_cast<void>((*ui)->home(host_now_us(), view, actions));
  };
  compose();
  const ImGuiWindow* card = ImGui::FindWindowByName("##home");
  REQUIRE(card != nullptr);
  // From the bottom of the card, the pointer goes up to the first line it lights.
  const float x = card->Pos.x + (card->Size.x * 0.4F);
  float y = card->Pos.y + card->Size.y - 1.0F;
  const ImGuiID line = ImHashStr("##resume", 0, ImHashData(std::array{1}.data(), sizeof(int), card->ID));
  for (; y > card->Pos.y; y -= 4.0F) {
    point_at(**ui, x, y, host_now_us(), actions);
    compose();
    if (ImGui::GetHoveredID() == line) break;
  }
  REQUIRE(ImGui::GetHoveredID() == line);
  view.chosen_recent = 0;
  view.reveal_chosen = true;
  compose();
  CHECK(view.chosen_recent == 0U);  // it has not moved
  CHECK_FALSE(view.reveal_chosen);
  point_at(**ui, x + 3.0F, y, host_now_us(), actions);
  compose();
  CHECK_FALSE(view.chosen_recent);
}

TEST_CASE("Home: the arrows leave the videos to resume alone behind an open list or the menu", "[app][ui]") {
  const auto [width, beside] = GENERATE(std::pair{1280, true}, std::pair{560, false});
  CAPTURE(width);
  const HiddenWindow hidden(width, 720);
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  std::vector<Input> actions;
  HomeView view;
  view.recent = {RecentRow{.file = "/a/1.mkv", .title = "One"}};
  const auto compose = [&] {
    for (int i = 0; i < 3; ++i) static_cast<void>((*ui)->home(host_now_us(), view, actions));
  };
  compose();
  CHECK_FALSE(view.behind);
  (*ui)->open_settings();
  compose();
  CHECK(view.behind == !beside);
  if (!beside) return;
  (*ui)->toggle_settings({.at = SettingsSpot::Subtitles});
  compose();
  // Down the menu's right column, under its tabs, the first of its lists that a click opens.
  const float x = 0.854F * static_cast<float>(width);
  for (float y = 108.0F; y < 600.0F && open_popup() == nullptr; y += 12.0F) {
    point_at(**ui, x, y, host_now_us(), actions);
    compose();
    click_at(**ui, x, y, host_now_us(), actions);
    compose();
  }
  REQUIRE(open_popup() != nullptr);
  CHECK(view.behind);
  SDL_Event escape{};
  escape.type = SDL_EVENT_KEY_DOWN;
  escape.key.key = SDLK_ESCAPE;
  (*ui)->handle(escape, host_now_us(), actions);
  compose();
  CHECK_FALSE(view.behind);
}

// The whole menu within the player's window, whose size ImGui took at the last frame.
bool in_view(const ImGuiWindow& menu) {
  const ImVec2 room = ImGui::GetIO().DisplaySize;
  return menu.Pos.x >= 0.0F && menu.Pos.y >= 0.0F && menu.Pos.x + menu.Size.x <= room.x &&
         menu.Pos.y + menu.Size.y <= room.y;
}

TEST_CASE("The settings menu, dragged by its title, stops at the window's edges", "[app][ui]") {
  PlayedEpisode played(1600, 900, 100, 1);
  const ImGuiWindow& menu = played.open_settings();
  const ImVec2 size = menu.Size;
  const auto title = [&] { return ImVec2(menu.Pos.x + size.x * 0.5F, menu.Pos.y + 10.0F); };
  const auto check = [&] {
    CHECK(in_view(menu));
    CHECK(menu.Size.x == size.x);
    CHECK(menu.Size.y == size.y);
  };
  const float before = menu.Pos.x;
  played.drag(title(), {-300.0F, -300.0F}, check);
  CHECK(menu.Pos.x < before);
  const ImVec2 corner = menu.Pos;
  played.drag(title(), {1900.0F, 1200.0F}, check);
  CHECK(menu.Pos.x > corner.x);
  CHECK(menu.Pos.y > corner.y);
  // The player's window made smaller, the menu against its bottom right corner.
  played.resize_window(800, 500);
  for (int i = 0; i < 3; ++i) {
    played.draw_once();
    REQUIRE(ImGui::GetIO().DisplaySize.x == 800.0F);
    CHECK(in_view(menu));
  }
}

TEST_CASE("An edge of the settings menu, dragged, stops at the window's and leaves the other one",
          "[app][ui]") {
  PlayedEpisode played(1600, 900, 100, 1);
  const ImGuiWindow& menu = played.open_settings();
  played.drag({menu.Pos.x + menu.Size.x * 0.5F, menu.Pos.y + 10.0F}, {800.0F, 60.0F}, [] {});
  const float left = menu.Pos.x;
  const float width = menu.Size.x;
  played.drag({left + width - 1.0F, menu.Pos.y + 300.0F}, {1900.0F, menu.Pos.y + 300.0F}, [&] {
    CHECK(in_view(menu));
    CHECK(menu.Pos.x == left);
  });
  CHECK(menu.Size.x > width);
  const float right = menu.Pos.x + menu.Size.x;
  played.drag({left + 1.0F, menu.Pos.y + 300.0F}, {-300.0F, menu.Pos.y + 300.0F}, [&] {
    CHECK(in_view(menu));
    CHECK(menu.Pos.x + menu.Size.x == right);
  });
  CHECK(menu.Pos.x < left);
}

TEST_CASE("A drag on an empty part of the settings menu does not move it", "[app][ui]") {
  PlayedEpisode played(1600, 900, 100, 1);
  const ImGuiWindow& menu = played.open_settings();
  const ImVec2 at = menu.Pos;
  // The footer, to the right of Undo and Redo.
  const ImVec2 empty(menu.Pos.x + menu.Size.x - 120.0F, menu.Pos.y + menu.Size.y - 25.0F);
  played.drag(empty, {empty.x - 300.0F, empty.y - 200.0F}, [&] {
    CHECK(menu.Pos.x == at.x);
    CHECK(menu.Pos.y == at.y);
  });
}

// Whether this frame draws over the windows, where the short messages and the notices go.
bool drawn_over(const ImDrawData* data) {
  const ImDrawList* over = ImGui::GetForegroundDrawList();
  return data != nullptr && std::ranges::find(data->CmdLists, over) != data->CmdLists.end() &&
         over->VtxBuffer.Size > 0;
}

// The player joins the lists' thread under a guard as it leaves, which only its last reference does.
TEST_CASE("The interface gives back the lists it was following, the menu's hold included", "[app][ui]") {
  const HiddenWindow hidden;
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  const auto lists = std::make_shared<ListTracker>(kirari::test::scratch_root() / "kirari-ui-lists");
  (*ui)->set_lists(lists);
  (*ui)->toggle_settings();
  std::vector<Input> actions;
  std::int64_t now = 100'000'000;
  for (int i = 0; i < 5; ++i) static_cast<void>((*ui)->frame(now += kUiFrameUs, ControlsView{}, actions));
  CHECK(lists.use_count() > 1);
  (*ui)->set_lists(nullptr);
  CHECK(lists.use_count() == 1);
}

TEST_CASE("The home screen shows the notice of settings that cannot be saved", "[app][ui]") {
  for (const bool menu : {false, true}) {
    INFO("menu open: " << menu);
    const HiddenWindow hidden(1920, 1080);
    FontSearch fonts = FontSearch::start();
    auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
    REQUIRE(ui);
    if (menu) (*ui)->open_settings();
    std::vector<Input> actions;
    HomeView view;
    std::int64_t now = 100'000'000;
    const auto compose = [&] {
      const ImDrawData* data = nullptr;
      for (int i = 0; i < 3; ++i) data = (*ui)->home(now += kUiFrameUs, view, actions);
      return drawn_over(data);
    };
    CHECK_FALSE(compose());
    (*ui)->controls().warn(i18n::ui_tr("Settings cannot be saved: {}"), now);
    CHECK(compose());
    now += kNoticeMaxUs;
    CHECK_FALSE(compose());
  }
}

TEST_CASE("A message that waits for the user is read from the first gesture", "[app][ui]") {
  const HiddenWindow hidden;
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  Controls& controls = (*ui)->controls();
  controls.defer(i18n::Translated::data("Export done"), true);
  controls.show_deferred(1'000'000);
  const std::int64_t back = 3'600'000'000;
  SDL_Event resized{};  // not a gesture
  resized.type = SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED;
  std::vector<Input> actions;
  (*ui)->handle(resized, back, actions);
  CHECK(controls.toast(back + kNoticeMaxUs) == "Export done");
  point_at(**ui, 200.0F, 200.0F, back, actions);
  CHECK(controls.toast(back) == "Export done");
  CHECK_FALSE(controls.toast(back + kNoticeMaxUs));
}

TEST_CASE("A setting play.toml refuses is named, and its write is not tried again", "[app][ui][settings]") {
  const HiddenWindow hidden;
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  LatestWriter writer;
  const auto fail = [&writer](Refusal refusal) {
    writer.post("play.toml",
                [refusal]() -> std::expected<void, Refusal> { return std::unexpected(refusal); });
    REQUIRE(writer.flush());
  };
  bool dirty = false;
  std::int64_t saved_at = 0;
  std::int64_t now = 100'000'000;
  fail({.code = RefusalCode::FieldOutOfRange, .detail = "481", .key = "interpolation.fps_limit"});
  CHECK_FALSE(settings_save_due(writer, **ui, dirty, saved_at, now));
  CHECK_FALSE(dirty);  // the same value would be refused again, the others are written
  const auto notice = (*ui)->controls().toast(now);
  REQUIRE(notice);
  CHECK(notice->contains("interpolation.fps_limit"));
  // A full disk after it: said too, and tried again.
  now += kNoticeMaxUs;
  fail({.code = RefusalCode::InsufficientSpace, .detail = "disk full"});
  CHECK_FALSE(settings_save_due(writer, **ui, dirty, saved_at, now));
  CHECK(dirty);
  CHECK((*ui)->controls().toast(now) != std::nullopt);
  CHECK(settings_save_due(writer, **ui, dirty, saved_at, now + kSettingsRetryUs));
}

TEST_CASE("The next episode card leaves two lines of subtitles in view, the bar shown or not", "[app][ui]") {
  for (const WindowCase& size :
       {WindowCase{1280, 720, 100}, WindowCase{1920, 1080, 100}, WindowCase{800, 450, 100},
        WindowCase{1280, 720, 200}, WindowCase{640, 360, 100}}) {
    INFO(size.width << " x " << size.height << " at " << size.scale << " %");
    const auto height = static_cast<float>(size.height);
    // A text track (subs/srt.cpp): two lines of 22 above a margin of 25, on 360, raised above the bar.
    const float lines = height * (2.0F * 22.0F + 25.0F) / 360.0F;
    const float bar =
        controls_height({static_cast<float>(size.width), height}, static_cast<float>(size.scale) / 100.0F);
    float still = 0.0F;
    for (const bool bar_shown : {false, true}) {
      PlayedEpisode episode(size.width, size.height, size.scale, 2);
      const ImGuiWindow& card = episode.play_to_card("", bar_shown);
      CHECK(card.Pos.y >= 0.0F);
      CHECK(card.Pos.y + card.Size.y <= height - bar - lines);
      if (bar_shown) CHECK(card.Pos.y == still);  // its buttons do not move under the pointer
      still = card.Pos.y;
    }
  }
}

TEST_CASE("A short message does not cover the next episode card", "[app][ui]") {
  for (const WindowCase& size : {WindowCase{1280, 720, 100}, WindowCase{800, 450, 100},
                                 WindowCase{1280, 720, 200}, WindowCase{640, 360, 100}}) {
    for (const bool bar_shown : {false, true}) {
      INFO(size.width << " x " << size.height << " at " << size.scale << " %, bar " << bar_shown);
      PlayedEpisode episode(size.width, size.height, size.scale, 2);
      const ImRect card = episode.play_to_card("Subtitle delay: -100 ms", bar_shown).Rect();
      const ImDrawList& over = *ImGui::GetForegroundDrawList();
      REQUIRE(over.VtxBuffer.Size > 0);
      CHECK(
          std::ranges::none_of(over.VtxBuffer, [&](const ImDrawVert& at) { return card.Contains(at.pos); }));
      // The message is wider than the gap between its corners: neither rectangle may hold the other's.
      float top = static_cast<float>(size.height);
      for (const ImDrawVert& at : over.VtxBuffer) top = std::min(top, at.pos.y);
      CHECK(top >= card.Max.y);
    }
  }
}

TEST_CASE("The next episode's image goes when the window is too short for it", "[app][next_card]") {
  const HiddenWindow hidden;
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  std::vector<Input> actions;
  ImTextureData picture;
  picture.Create(ImTextureFormat_RGBA32, 4, 4);
  const NextCardView card{.title = "Episode 2",
                          .image = PreviewTile{.texture = &picture, .width = 320.0F, .height = 180.0F},
                          .clock = "Starts in 0:12"};
  const auto drawn = [&](float bottom) {
    ImRect rect;
    static_cast<void>((*ui)->dialog(host_now_us(), [&](float) {
      static_cast<void>(draw_next_card(card, {.right = 1262.0F, .bottom = bottom, .top = 50.0F}, actions));
      rect = ImGui::FindWindowByName("##next-episode")->Rect();
    }));
    return rect;
  };
  const ImRect whole = drawn(600.0F);
  const ImRect without = drawn(260.0F);
  CHECK(whole.GetHeight() > without.GetHeight() + 100.0F);  // with its image, then without
  CHECK(without.Min.y >= 50.0F);
  CHECK(without.Max.y == 260.0F);
}

// A title of about 130 characters, whose end names the episode.
constexpr std::string_view kLongTitle =
    "A Very Long Series Title That Goes On and On Until It No Longer Fits in a Small Window, Whatever the "
    "Interface Does With It - S02E11";

TEST_CASE("While an engine is prepared, the title stops before the Settings button", "[app][ui]") {
  for (const WindowCase& size : {WindowCase{640, 360, 100}, WindowCase{1280, 720, 100},
                                 WindowCase{1280, 720, 200}, WindowCase{480, 270, 100}}) {
    INFO(size.width << " x " << size.height << " at " << size.scale << " %");
    const HiddenWindow hidden(size.width, size.height);
    FontSearch fonts = FontSearch::start();
    auto ui = PlayerUi::create(hidden.get(), std::string(kLongTitle), fonts);
    REQUIRE(ui);
    PlaySettings settings;
    settings.ui_scale = size.scale;
    (*ui)->set_running(settings);
    bool open_settings = false;
    const PrepareView view{.open_settings = &open_settings};
    for (int i = 0; i < 3; ++i) static_cast<void>((*ui)->preparation(host_now_us(), view, nullptr));
    const ImGuiWindow* button = ImGui::FindWindowByName("##settings_button");
    REQUIRE(button != nullptr);
    float right = 0.0F;
    for (const ImDrawVert& at : ImGui::GetBackgroundDrawList()->VtxBuffer)
      if (at.pos.y < button->Rect().Max.y) right = std::max(right, at.pos.x);
    CHECK(right > 0.0F);
    CHECK(right < button->Pos.x);
  }
}

TEST_CASE("While an engine is prepared, no text is cut and the percentage stays", "[app][ui]") {
  const i18n::Language language = GENERATE(i18n::Language::English, i18n::Language::French);
  i18n::set_language(language);
  const std::string label(kLongTitle);
  for (const WindowCase& size : {WindowCase{640, 360, 100}, WindowCase{960, 540, 150},
                                 WindowCase{1280, 720, 100}, WindowCase{480, 270, 100}}) {
    INFO(size.width << " x " << size.height << " at " << size.scale << " %");
    const HiddenWindow hidden(size.width, size.height);
    FontSearch fonts = FontSearch::start();
    auto ui = PlayerUi::create(hidden.get(), "Episode 1", fonts);
    REQUIRE(ui);
    PlaySettings settings;
    settings.ui_scale = size.scale;
    (*ui)->set_running(settings);
    test::draw_plain_lines();
    bool watch_now = false;
    PrepareView view{.label = i18n::Translated::data(label),
                     .fraction = 0.42F,
                     .steps = label,
                     .details = {label},
                     .show_details = true,
                     .watch_now = &watch_now};
    for (int i = 0; i < 3; ++i) static_cast<void>((*ui)->preparation(host_now_us(), view, nullptr));
    CHECK(test::cut_text() <= test::kWholeText);
  }
  i18n::set_language(i18n::Language::English);
}

// Whatever the video's titles and the window: what the pointer brings up on the bar stays in the window.
TEST_CASE("The bar's tooltips stay whole in the window", "[app][ui]") {
  const i18n::Language language = GENERATE(i18n::Language::English, i18n::Language::French);
  i18n::set_language(language);
  for (const WindowCase& size :
       {WindowCase{960, 540, 100}, WindowCase{1250, 700, 100}, WindowCase{640, 360, 100},
        WindowCase{1280, 720, 150}, WindowCase{480, 270, 100}, WindowCase{960, 540, 200}}) {
    for (const std::string_view title : {std::string_view("Show - 05"), kLongTitle}) {
      PlayedEpisode episode(size.width, size.height, size.scale, 2);
      test::draw_plain_lines();
      episode.set_next(std::string(title));
      episode.set_chapter(std::string(title));
      const float points = static_cast<float>(size.width) * 100.0F / static_cast<float>(size.scale);
      const float row = kBarPad + kBarRow * 0.5F;
      const float progress = kBarPad + kBarRow + 11.0F;
      int tooltips = 0;
      const auto check = [&](float x, float y) {
        episode.hover(x, y);
        INFO(size.width << " x " << size.height << " at " << size.scale << " %, pointer " << x << ", " << y);
        CHECK(test::cut_text() <= test::kWholeText);
        for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows) {
          if (!window->WasActive || (window->Flags & ImGuiWindowFlags_Tooltip) == 0) continue;
          ++tooltips;
          CHECK(window->Pos.x >= 0.0F);
          CHECK(window->Pos.y >= 0.0F);
          CHECK(window->Pos.x + window->Size.x <= static_cast<float>(size.width));
        }
      };
      for (int button = 0; button < 7; ++button)
        check(kBarPad + kBarRow * (static_cast<float>(button) + 0.5F), row);
      for (int button = 0; button < 4; ++button)
        check(-(kBarPad + kBarRow * (static_cast<float>(button) + 0.5F)), row);
      CHECK(tooltips >= 6);
      for (const float share : {0.02F, 0.3F, 0.5F, 0.7F, 0.98F}) check(points * share, progress);
    }
  }
  i18n::set_language(i18n::Language::English);
}

TEST_CASE("The path of a video to resume stays whole in the window", "[app][ui]") {
  const HiddenWindow hidden(640, 480);
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  test::draw_plain_lines();
  const std::filesystem::path file = std::filesystem::path("/videos") / kLongTitle / kLongTitle;
  HomeView view{.recent = {{.file = file, .title = std::string(kLongTitle), .remaining = "12 min left"}}};
  std::vector<Input> actions;
  std::int64_t now = 100'000'000;
  const auto compose = [&] {
    for (int i = 0; i < 40; ++i) static_cast<void>((*ui)->home(now += kUiFrameUs, view, actions));
  };
  compose();
  const ImGuiWindow* card = ImGui::FindWindowByName("##home");
  REQUIRE(card != nullptr);
  int tooltips = 0;
  for (float y = card->InnerRect.Max.y; y > card->InnerRect.Min.y; y -= 12.0F) {
    point_at(**ui, card->InnerRect.GetCenter().x, y, now, actions);
    compose();
    for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
      if (window->WasActive && (window->Flags & ImGuiWindowFlags_Tooltip) != 0) ++tooltips;
    CHECK(test::cut_text() <= test::kWholeText);
  }
  CHECK(tooltips > 0);
}

TEST_CASE("In a narrow window, the subtitle button opens its menu", "[app][ui]") {
  for (const WindowCase& size :
       {WindowCase{640, 360, 100}, WindowCase{480, 270, 100}, WindowCase{960, 540, 200},
        WindowCase{800, 450, 125}, WindowCase{1280, 720, 100}}) {
    INFO(size.width << " x " << size.height << " at " << size.scale << " %");
    PlayedEpisode episode(size.width, size.height, size.scale, 2);
    episode.click_button(3);
    CHECK(open_popup() != nullptr);
    CHECK(episode.actions.empty());  // neither the volume nor another button under it
  }
}

// The drawing kept from the previous frame names the textures of the font it was made with.
TEST_CASE("The interface font changes between two frames, a menu open, and comes back", "[app][ui]") {
  HiddenWindow hidden(1280, 720);
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  const std::vector<std::string> families = installed_families();
  std::vector<std::string> tried{"", "No Such Family 7F3A", ""};
  if (!families.empty()) tried.insert(tried.begin(), {families.front(), families.back()});
  (*ui)->open_settings();
  std::vector<Input> actions;
  std::int64_t now = 0;
  const ControlsView view{.duration_us = 60'000'000};
  for (const std::string& family : tried) {
    INFO(family);
    PlaySettings settings;
    settings.ui_font = family;
    (*ui)->set_running(settings);
    for (int i = 0; i < 3; ++i) static_cast<void>((*ui)->frame(now += kUiFrameUs, view, actions));
    CHECK(ImGui::GetIO().Fonts->Fonts.Size >= 1);
    CHECK(ImGui::GetFont() != nullptr);
  }
}

TEST_CASE("The subtitle list of the bar leads to the subtitles' page", "[app][ui]") {
  HiddenWindow hidden(1280, 720);
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  std::vector<Input> actions;
  std::int64_t now = 0;
  const ControlsView view{.duration_us = 60'000'000};
  const auto shows_page = [&] {
    for (int i = 0; i < 4; ++i) static_cast<void>((*ui)->frame(now += kUiFrameUs, view, actions));
    return std::ranges::any_of(ImGui::GetCurrentContext()->Windows, [](const ImGuiWindow* window) {
      return window->WasActive && std::string_view(window->Name).contains("/Placement_");
    });
  };
  (*ui)->toggle_settings(ToggleSettings{});
  CHECK_FALSE(shows_page());
  // The menu already open: it changes page, it does not close.
  (*ui)->toggle_settings(ToggleSettings{.at = SettingsSpot::Subtitles});
  CHECK(shows_page());
  (*ui)->toggle_settings(ToggleSettings{});
  (*ui)->toggle_settings(ToggleSettings{.at = SettingsSpot::Subtitles});
  CHECK(shows_page());
}

TEST_CASE("The track menu stays inside the window and opens on the chosen track", "[app][ui]") {
  for (const WindowCase& size :
       {WindowCase{1280, 720, 125}, WindowCase{960, 540, 100}, WindowCase{640, 360, 100},
        WindowCase{480, 270, 100}, WindowCase{960, 540, 200}, WindowCase{1920, 1080, 150}}) {
    INFO(size.width << " x " << size.height << " at " << size.scale << " %");
    PlayedEpisode episode(size.width, size.height, size.scale, 40);
    episode.click_button(3);
    const ImGuiWindow* menu = open_popup();
    REQUIRE(menu != nullptr);
    CHECK(menu->Pos.x >= 0.0F);
    CHECK(menu->Pos.y >= 0.0F);
    CHECK(menu->Pos.y + menu->Size.y <= static_cast<float>(size.height));
    CHECK(menu->ScrollMax.y > 0.0F);
    // The last of the 40 tracks is the chosen one: only the three lines under it may be left to scroll to.
    CHECK(menu->ScrollMax.y - menu->Scroll.y <= 3.0F * ImGui::GetTextLineHeight());
  }
}

// The home screen with a full "Continue watching" list, in a window of this size.
class HomeFrames {
 public:
  HomeFrames(int width, int height, int scale_percent) : hidden_(width, height) {
    auto ui = PlayerUi::create(hidden_.get(), "ui", fonts_);
    REQUIRE(ui);
    ui_ = std::move(*ui);
    PlaySettings settings;
    settings.ui_scale = scale_percent;
    ui_->set_running(settings);
    for (int i = 0; i < 6; ++i)
      view_.recent.push_back(
          {.file = "/a/b.mkv", .title = "Show - 05", .remaining = "12 min left", .progress = 0.5F});
  }
  PlayerUi& ui() { return *ui_; }
  // The card, after the frames that measure it.
  const ImGuiWindow& card() {
    for (int i = 0; i < 4; ++i) static_cast<void>(ui_->home(now_ += kUiFrameUs, view_, actions_));
    const ImGuiWindow* card = ImGui::FindWindowByName("##home");
    REQUIRE(card != nullptr);
    return *card;
  }

 private:
  HiddenWindow hidden_;
  FontSearch fonts_ = FontSearch::start();
  std::unique_ptr<PlayerUi> ui_;
  HomeView view_;
  std::vector<Input> actions_;
  std::int64_t now_ = 100'000'000;
};

constexpr std::array kWindows{
    WindowCase{1280, 720, 100},  WindowCase{1280, 720, 125},  WindowCase{1280, 720, 150},
    WindowCase{1920, 1080, 150}, WindowCase{2304, 1296, 200}, WindowCase{960, 540, 100},
    WindowCase{640, 360, 100},   WindowCase{480, 270, 100},   WindowCase{1920, 1080, 100}};

TEST_CASE("The home screen's card stays in the window and scrolls when it is taller", "[app][ui]") {
  for (const WindowCase& at : kWindows) {
    INFO(at.width << " x " << at.height << " at " << at.scale << " %");
    HomeFrames home(at.width, at.height, at.scale);
    const ImGuiWindow& card = home.card();
    CHECK(card.Pos.x >= 0.0F);
    CHECK(card.Pos.y >= 0.0F);
    CHECK(card.Pos.x + card.Size.x <= static_cast<float>(at.width));
    CHECK(card.Pos.y + card.Size.y <= static_cast<float>(at.height));
    CHECK(card.ScrollbarY == (card.ScrollMax.y > 0.0F));
  }
}

// The menu opens beside the card from this width on.
bool room_beside_card(const WindowCase& at) {
  return static_cast<float>(at.width) / static_cast<float>(at.scale) >= 9.6F;
}

TEST_CASE("The menu that opens with the home screen leaves its card in view", "[app][ui]") {
  for (const WindowCase& at : kWindows) {
    INFO(at.width << " x " << at.height << " at " << at.scale << " %");
    HomeFrames home(at.width, at.height, at.scale);
    home.ui().open_beside_home();
    const ImGuiWindow& card = home.card();
    const ImGuiWindow* menu = ImGui::FindWindowByName("###settings");
    CHECK(home.ui().settings_open() == room_beside_card(at));
    if (home.ui().settings_open()) CHECK(menu != nullptr);
    // The page covers the window: what it draws stays beside the menu.
    if (menu != nullptr)
      CHECK(std::ranges::none_of(card.DrawList->VtxBuffer,
                                 [&](const ImDrawVert& drawn) { return menu->Rect().Contains(drawn.pos); }));
  }
}

// The windows drawn in the last frame inside the one whose name holds `parent`: a page of the menu holds its
// boxes.
std::vector<const ImGuiWindow*> drawn_inside(std::string_view parent) {
  std::vector<const ImGuiWindow*> out;
  for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
    if (window->WasActive && window->ParentWindow != nullptr &&
        std::string_view(window->ParentWindow->Name).contains(parent))
      out.push_back(window);
  return out;
}

// The window of the menu whose name holds `name`.
ImGuiWindow& menu_window(std::string_view name) {
  ImGuiWindow* found = nullptr;
  // The outermost one: the windows it holds carry its name too.
  for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows) {
    const std::string_view whole(window->Name);
    if (window->WasActive && whole.contains(name) &&
        (found == nullptr || whole.size() <= std::string_view(found->Name).size()))
      found = window;
  }
  INFO(name);
  REQUIRE(found != nullptr);
  return *found;
}

void press_in_menu(HomeFrames& home, ImGuiID item) {
  ImGui::ActivateItemByID(item);
  static_cast<void>(home.card());
}

// The page fits its width, from top to bottom: a box never scrolls, so what leaves it is cut, and a box out
// of view is not laid out.
void check_page_whole(HomeFrames& home) {
  ImGuiWindow& page = menu_window("/##page_");
  for (float y = 0.0F;; y += page.InnerRect.GetHeight()) {
    ImGui::SetScrollY(&page, y);
    static_cast<void>(home.card());
    CHECK_FALSE(page.ScrollbarX);
    CHECK(page.ScrollMax.x <= ImGui::GetStyle().ItemSpacing.x);  // the gap after a line's last item
    for (const ImGuiWindow* box : drawn_inside("/##page_")) {
      INFO(box->Name);
      if (!box->SkipItems) CHECK(box->ContentSize.x <= box->WorkRect.GetWidth() + 1.0F);
    }
    if (y >= page.ScrollMax.y) return;
  }
}

TEST_CASE("The menu that opens with the home screen shows its pages whole", "[app][ui]") {
  const i18n::Language language = GENERATE(i18n::Language::English, i18n::Language::French);
  i18n::set_language(language);
  for (const WindowCase& at : kWindows) {
    HomeFrames home(at.width, at.height, at.scale);
    home.ui().open_beside_home();
    static_cast<void>(home.card());
    if (!room_beside_card(at)) continue;
    REQUIRE(home.ui().settings_open());
    const ImGuiID categories = menu_window("/##categories_").ID;
    const ImGuiID tabs = ImHashStr("##tabs", 0, ImGui::FindWindowByName("###settings")->ID);
    int category = -1;
    const char* shown = "";
    for (const SettingsPage& page : settings_pages()) {
      if (std::string_view(page.category) != std::exchange(shown, page.category)) {
        ++category;
        press_in_menu(home, ImHashStr("##category", 0, ImHashData(&category, sizeof(category), categories)));
      }
      press_in_menu(home, ImHashStr(i18n::tr(page.name), 0, tabs));
      INFO(at.width << " x " << at.height << " at " << at.scale << " %, " << page.category << " > "
                    << page.name << (language == i18n::Language::French ? ", French" : ""));
      check_page_whole(home);
    }
  }
  i18n::set_language(i18n::Language::English);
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

TEST_CASE("End card: no countdown towards another series", "[app][ui]") {
  PlayedEpisode played(1280, 720, 100, 1);
  played.set_next("Episode 3");
  const int counting = played.play_to_card("", false).DrawList->VtxBuffer.Size;
  played.set_next("Episode 3", false);
  const int still = played.play_to_card("", false).DrawList->VtxBuffer.Size;
  // Four vertices a letter: "Starts in 0:10" is gone, the title stays.
  CHECK(counting - still >= 4 * 10);
  CHECK(still > 4 * 10);
}

TEST_CASE("OLED care: a long pause leaves nothing of the next episode card on screen", "[app][ui]") {
  constexpr std::int64_t kS = 1'000'000;
  const HiddenWindow hidden;
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  (*ui)->controls().set_oled_care(true);
  (*ui)->set_episodes("", "Episode 2", true);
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
  const auto click = [&](Uint64 at_ns, Uint8 clicks, float x = 640.0F, float y = 200.0F) {
    for (const SDL_EventType type : {SDL_EVENT_MOUSE_BUTTON_DOWN, SDL_EVENT_MOUSE_BUTTON_UP}) {
      SDL_Event event{};
      event.type = type;
      event.common.timestamp = at_ns;
      event.button.windowID = SDL_GetWindowID(hidden.get());
      event.button.button = SDL_BUTTON_LEFT;
      event.button.clicks = clicks;
      event.button.x = x;
      event.button.y = y;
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

  // A setting reloads the video: two quick clicks where the bar comes back, read while "Loading" is drawn.
  click(kOpenedNs + (4000 * kMsNs), 1, 44.0F, 676.0F);
  click(kOpenedNs + (4100 * kMsNs), 2, 44.0F, 676.0F);
  static_cast<void>((*ui)->preparation(now, PrepareView{}));
  (*ui)->ignore_earlier_clicks(kOpenedNs + (5000 * kMsNs));
  CHECK(played().empty());
  click(kOpenedNs + (6000 * kMsNs), 1);
  CHECK(pauses(played()));
}

TEST_CASE("A video played again from the home screen skips its opening again", "[app][ui]") {
  const HiddenWindow hidden;
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  PlaySettings settings;
  settings.auto_skip = true;
  settings.auto_skip_delay_s = 0;
  (*ui)->set_running(settings);
  const std::vector<ChapterMark> chapters{{.start_us = 0, .title = "Opening"},
                                          {.start_us = 90'000'000, .title = "Part A"}};
  const ControlsView view{.position_us = 1'000'000, .duration_us = 1'420'000'000, .chapters = chapters};
  std::int64_t now = 100'000'000;
  const auto skips = [&] {
    std::vector<Input> actions;
    for (int i = 0; i < 3; ++i) static_cast<void>((*ui)->frame(now += kUiFrameUs, view, actions));
    return std::ranges::count_if(
        actions, [](const Input& input) { return std::holds_alternative<SkipCredits>(input); });
  };
  (*ui)->set_file("film.mkv");
  CHECK(skips() == 1);
  // Reopened by a setting: the user is already past it, or came back to see it.
  (*ui)->set_file("film.mkv");
  CHECK(skips() == 0);
  std::vector<Input> actions;
  HomeView home;
  static_cast<void>((*ui)->home(now += kUiFrameUs, home, actions));
  (*ui)->set_file("film.mkv");
  CHECK(skips() == 1);
}

TEST_CASE("The cards' buttons hold their labels", "[app][ui][series_card][next_card]") {
  constexpr float kInner = 316.0F;  // of the series card, in points
  constexpr float kGap = 8.0F;
  for (const char* language : {"en", "fr"}) {
    for (const int percent : {100, 150, 200}) {
      INFO(language << ", " << percent << " %");
      const i18n::Language before = i18n::language();
      i18n::set_language(i18n::language_from_code(language));
      const HiddenWindow hidden(1920, 1080);
      FontSearch fonts = FontSearch::start();
      auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
      REQUIRE(ui);
      PlaySettings settings;
      settings.ui_scale = percent;
      (*ui)->set_running(settings);
      const auto check = [&](std::vector<const char*> labels, float inner, float s) {
        std::vector<float> needs;
        for (const char* label : labels) needs.push_back(card_button_width(label));
        const std::vector<CardSlot> slots = card_row(needs, inner * s, kGap * s);
        REQUIRE(slots.size() == labels.size());
        float line = -kGap * s;
        for (std::size_t i = 0; i < slots.size(); ++i) {
          INFO(labels[i]);
          CHECK(slots[i].width >= needs[i]);
          line = (slots[i].new_line ? 0.0F : line + kGap * s) + slots[i].width;
          CHECK(line <= inner * s + 0.5F);
        }
        return slots;
      };
      static_cast<void>((*ui)->dialog(100'000'000, [&](float s) {
        check({i18n::tr("Yes"), i18n::tr("Other season"), i18n::tr("Not this folder")}, kInner, s);
        check({i18n::tr("Yes"), i18n::tr("Not this folder")}, kInner, s);
        // The next episode's card has a fixed height: one line.
        CHECK_FALSE(check({i18n::tr("Play now"), i18n::tr("Watch credits")}, kNextImageWidth, s)[1].new_line);
      }));
      i18n::set_language(before);
    }
  }
}

TEST_CASE("The assistant leaves Alt+Enter and full screen's Escape to the window", "[app][ui][wizard]") {
  const HiddenWindow hidden;
  FontSearch fonts = FontSearch::start();
  auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
  REQUIRE(ui);
  (*ui)->set_keyboard_nav(true, true);
  // Taken by the interface: the player does not see the key.
  const auto taken = [&](SDL_Keycode code, SDL_Keymod mod) {
    SDL_Event event{};
    event.type = SDL_EVENT_KEY_DOWN;
    event.key.key = code;
    event.key.mod = mod;
    std::vector<Input> actions;
    const bool kept = (*ui)->handle(event, host_now_us(), actions);
    event.type = SDL_EVENT_KEY_UP;
    static_cast<void>((*ui)->handle(event, host_now_us(), actions));
    return kept;
  };
  CHECK(taken(SDLK_RETURN, SDL_KMOD_NONE));
  CHECK(taken(SDLK_ESCAPE, SDL_KMOD_NONE));
  CHECK_FALSE(taken(SDLK_RETURN, SDL_KMOD_LALT));
  CHECK_FALSE(taken(SDLK_KP_ENTER, SDL_KMOD_RALT));
  REQUIRE(SDL_SetWindowFullscreen(hidden.get(), true));
  REQUIRE((SDL_GetWindowFlags(hidden.get()) & SDL_WINDOW_FULLSCREEN) != 0);
  CHECK_FALSE(taken(SDLK_ESCAPE, SDL_KMOD_NONE));
  CHECK(taken(SDLK_RETURN, SDL_KMOD_NONE));
  // A screen that has its own use of Escape keeps it (update_screen.cpp).
  (*ui)->set_keyboard_nav(true);
  CHECK(taken(SDLK_ESCAPE, SDL_KMOD_NONE));
}

// --- The assistant and the calibration ---

constexpr std::array kAssistantWindows{WindowCase{1280, 720, 100}, WindowCase{1280, 720, 150},
                                       WindowCase{854, 480, 100},  WindowCase{960, 720, 150},
                                       WindowCase{640, 480, 100},  WindowCase{640, 480, 150}};

// The assistant on one of its screens, as the player draws it.
class AssistantFrames {
 public:
  AssistantFrames(const WindowCase& at, WizardStep step) : hidden_(at.width, at.height) {
    auto ui = PlayerUi::create(hidden_.get(), "ui", fonts_);
    REQUIRE(ui);
    ui_ = std::move(*ui);
    PlaySettings settings;
    settings.ui_scale = at.scale;
    ui_->set_running(settings);
    test::draw_plain_lines();
    view.gpu = "NVIDIA GeForce RTX 4070 Ti SUPER · 16 GB · Resizable BAR active, 16 GB · Tensor cores";
    view.tier_line = i18n::tr_format("Estimated level: {}", "Normal");
    view.tier_detail = view.gpu;
    view.display_line = "Display 2160p · 165 Hz";
    view.during_playback = true;           // with "Cancel"
    view.battery_read_us = host_now_us();  // the test machine's battery is not asked
    view.wizard = begin_wizard({.hdr_display = true, .steady_recommended = true}, 0);
    view.wizard.advanced_languages = true;
    view.wizard.make_default = true;
    view.wizard.at = static_cast<std::size_t>(step) - 1;
    compose();
  }
  void compose() {
    for (int i = 0; i < 3; ++i) static_cast<void>(ui_->welcome(host_now_us(), view));
  }
  // Calls seen at each height of the screen's frame, from top to bottom.
  template <class Seen>
  void scroll_through(const Seen& seen) {
    ImGuiWindow& page = menu_window("/##step_");
    for (float y = 0.0F;; y += page.InnerRect.GetHeight() * 0.5F) {
      ImGui::SetScrollY(&page, y);
      compose();
      seen(page);
      if (y >= page.ScrollMax.y) return;
    }
  }
  PlayerUi& ui() { return *ui_; }

  FirstRunView view;

 private:
  HiddenWindow hidden_;
  FontSearch fonts_ = FontSearch::start();
  std::unique_ptr<PlayerUi> ui_;
};

TEST_CASE("The assistant's screens cut no text", "[app][ui][wizard]") {
  const i18n::Language language = GENERATE(i18n::Language::English, i18n::Language::French);
  i18n::set_language(language);
  for (const WindowCase& at : kAssistantWindows) {
    const auto whole = [&](AssistantFrames& assistant, std::string_view screen) {
      INFO(at.width << " x " << at.height << " at " << at.scale << " %, " << screen);
      assistant.compose();
      assistant.scroll_through([&](const ImGuiWindow&) { CHECK(test::cut_text() <= test::kWholeText); });
    };
    for (const WizardStep step : wizard_steps()) {
      AssistantFrames assistant(at, step);
      whole(assistant, title(step));
    }
    // The result of the other ways: by hand, and a profile already followed.
    AssistantFrames result(at, WizardStep::Result);
    result.view.wizard.by_hand = true;
    result.view.wizard.sharper = result.view.wizard.smoother = false;
    whole(result, "by hand");
    result.view.wizard.by_hand = false;
    result.view.wizard.sharper = true;
    result.view.profile_followed = true;
    whole(result, "profile followed");
  }
  i18n::set_language(i18n::Language::English);
}

TEST_CASE("The assistant's track choices: the arrows cover no label", "[app][ui][wizard]") {
  const i18n::Language language = GENERATE(i18n::Language::English, i18n::Language::French);
  i18n::set_language(language);
  for (const WindowCase& at : kAssistantWindows) {
    INFO(at.width << " x " << at.height << " at " << at.scale << " %");
    AssistantFrames assistant(at, WizardStep::Watching);
    // The arrows that move a choice, told apart from the other buttons by their square frame: none covers a
    // text, a name on the right of its field or a value in it.
    ImGuiStyle& style = ImGui::GetStyle();
    style.Colors[ImGuiCol_Button] = ImVec4(1.0F, 0.0F, 1.0F, 1.0F);
    style.FrameRounding = 0.0F;
    style.DisabledAlpha = 1.0F;
    const ImU32 button = ImGui::GetColorU32(ImGuiCol_Button);
    const ImVec2 white = ImGui::GetFontTexUvWhitePixel();
    std::size_t arrows = 0;
    const auto check = [&](const ImGuiWindow& card) {
      std::vector<ImRect> frames;
      std::vector<ImVec2> glyphs;
      const ImVector<ImDrawVert>& drawn = card.DrawList->VtxBuffer;
      for (int i = 0; i < drawn.Size; ++i) {
        if (drawn[i].uv.x != white.x || drawn[i].uv.y != white.y) {
          glyphs.push_back(drawn[i].pos);
        } else if (drawn[i].col == button && i + 3 < drawn.Size) {
          ImRect frame(drawn[i].pos, drawn[i].pos);
          for (int k = 1; k < 4; ++k) frame.Add(drawn[i + k].pos);
          i += 3;
          if (std::abs(frame.GetWidth() - frame.GetHeight()) < 1.5F) frames.push_back(frame);
        }
      }
      arrows += frames.size();
      for (const ImRect& frame : frames)
        CHECK(std::ranges::none_of(glyphs, [&](ImVec2 glyph) { return frame.Contains(glyph); }));
    };
    // The choices stand in the cards of the screen, windows of their own.
    assistant.scroll_through([&](const ImGuiWindow&) {
      for (const ImGuiWindow* card : drawn_inside("/##step_")) check(*card);
    });
    CHECK(arrows >= 12);
  }
  i18n::set_language(i18n::Language::English);
}

TEST_CASE("The calibration screen cuts no text", "[app][ui][calibration]") {
  const i18n::Language language = GENERATE(i18n::Language::English, i18n::Language::French);
  i18n::set_language(language);
  const ChainCandidate chain{.span = true, .rife = true, .height = 1080, .finer = true};
  const CandidateTrial trial{.chain = chain, .lost_percent = 0.0, .fps = 47.9, .target_fps = 48.0};
  for (const WindowCase& at : kAssistantWindows) {
    INFO(at.width << " x " << at.height << " at " << at.scale << " %");
    const HiddenWindow hidden(at.width, at.height);
    FontSearch fonts = FontSearch::start();
    auto ui = PlayerUi::create(hidden.get(), "ui", fonts);
    REQUIRE(ui);
    PlaySettings settings;
    settings.ui_scale = at.scale;
    (*ui)->set_running(settings);
    test::draw_plain_lines();
    const auto whole = [&](CalibrationView view) {
      for (int i = 0; i < 3; ++i) static_cast<void>((*ui)->calibration(host_now_us(), view));
      ImGuiWindow& page = menu_window("###calibration");
      for (float y = 0.0F;; y += page.InnerRect.GetHeight() * 0.5F) {
        ImGui::SetScrollY(&page, y);
        for (int i = 0; i < 2; ++i) static_cast<void>((*ui)->calibration(host_now_us(), view));
        CHECK(test::cut_text() <= test::kWholeText);
        if (y >= page.ScrollMax.y) break;
      }
    };
    whole({.progress = {
               .running = true, .fraction = 0.9F, .elapsed_s = 200, .trying = chain, .trials = {trial}}});
    MachineCalibration done;
    done.chosen = chain;
    done.tried = {trial};
    whole({.stage = CalibrationStage::Done,
           .headline = result_headline(done),
           .verdicts = stage_verdicts(done, {}, true, true),
           .note = result_note(done),
           .offer_without_steady = true,
           .report = calibration_report(done),
           .custom = true});
    whole({.stage = CalibrationStage::Done,
           .failed = true,
           .headline = i18n::tr("The calibration did not finish"),
           .report = "report"});
  }
  i18n::set_language(i18n::Language::English);
}

}  // namespace
}  // namespace kirari::app::play
