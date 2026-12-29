// The interface's themes (theme.h): their colours read, their playback bars keep what they promise and stay
// in the window, their menus show every page whole.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <SDL3/SDL.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <imgui.h>
#include <imgui_internal.h>  // the windows, and ActivateItemByID

#include "app/play/i18n/i18n.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/page_list.h"
#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"
#include "app/play/ui/ui.h"
#include "cut_text.h"

namespace kirari::app::play {
namespace {

UiTheme any_theme() {
  return static_cast<UiTheme>(GENERATE(range(0, kUiThemeCount)));
}

// WCAG's relative luminance, then contrast, of opaque colours.
double luminance(ImVec4 c) {
  const auto linear = [](float v) {
    return v <= 0.04045F ? static_cast<double>(v) / 12.92
                         : std::pow((static_cast<double>(v) + 0.055) / 1.055, 2.4);
  };
  return 0.2126 * linear(c.x) + 0.7152 * linear(c.y) + 0.0722 * linear(c.z);
}
double contrast(ImVec4 a, ImVec4 b) {
  const double first = luminance(a) + 0.05;
  const double second = luminance(b) + 0.05;
  return std::max(first, second) / std::min(first, second);
}
// A colour laid over an opaque one.
ImVec4 over(ImVec4 top, ImVec4 under) {
  return theme::with_alpha(theme::mix(under, theme::with_alpha(top, 1.0F), top.w), 1.0F);
}

// The interface in a hidden window, over a video with chapters, tracks and neighbours.
class ThemedPlayer {
 public:
  ThemedPlayer(int width, int height, int scale_percent, UiTheme theme) {
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");
    REQUIRE(SDL_InitSubSystem(SDL_INIT_VIDEO));
    window_ = SDL_CreateWindow("ui", width, height, SDL_WINDOW_HIDDEN);
    REQUIRE(window_ != nullptr);
    auto ui = PlayerUi::create(window_, "ui", fonts_);
    REQUIRE(ui);
    ui_ = std::move(*ui);
    settings_.ui_scale = scale_percent;
    ui_->set_episodes("Episode 1", "Episode 3", true);
    ui_->set_tracks({.audio = {{.index = 1, .label = "Japanese"}, {.index = 2, .label = "English"}},
                     .subtitles = {{.index = 3, .label = "Full"}, {.index = 4, .label = "Signs"}},
                     .audio_selected = 1,
                     .subtitle_selected = 3});
    wear(theme);
  }
  ~ThemedPlayer() {
    ui_.reset();
    theme::set_theme(UiTheme::Classic, AccentColor::Theme);  // that of the other tests
    SDL_DestroyWindow(window_);
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
    SDL_ResetHint(SDL_HINT_VIDEO_DRIVER);
  }
  ThemedPlayer(const ThemedPlayer&) = delete;
  ThemedPlayer& operator=(const ThemedPlayer&) = delete;

  void wear(UiTheme theme) {
    settings_.theme = theme;
    ui_->set_running(settings_);
    play();
  }
  // Long enough for the fades to settle; paused, the bar stays.
  void play(int frames = 20) {
    for (int i = 0; i < frames; ++i) last_ = ui_->frame(now_ += kUiFrameUs, view_, actions_);
  }
  // Presses the item of this name wherever it is.
  void press(const char* name) {
    std::vector<ImGuiID> seeds;
    for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
      if (window->WasActive) seeds.push_back(window->ID);
    for (const ImGuiID seed : seeds) {
      ImGui::ActivateItemByID(ImHashStr(name, 0, seed));
      play(1);
    }
    play(12);
  }
  PlayerUi& ui() { return *ui_; }
  const UiFrame& last() const { return last_; }

 private:
  SDL_Window* window_ = nullptr;
  FontSearch fonts_ = FontSearch::start();
  std::unique_ptr<PlayerUi> ui_;
  PlaySettings settings_;
  std::vector<ChapterMark> chapters_{{.start_us = 0, .title = "Prologue"},
                                     {.start_us = 60'000'000, .title = "Part A"},
                                     {.start_us = 700'000'000, .title = "Part B"}};
  ControlsView view_{
      .position_us = 100'000'000, .duration_us = 1'420'000'000, .paused = true, .chapters = chapters_};
  UiFrame last_{};
  std::vector<Input> actions_;
  std::int64_t now_ = 100'000'000;
};

const ImGuiWindow* shown_window(std::string_view name) {
  for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
    if (window->WasActive && !window->Hidden && std::string_view(window->Name) == name) return window;
  return nullptr;
}

}  // namespace

TEST_CASE("Theme: every text reads on its background, with each accent", "[app][theme]") {
  const UiTheme theme = any_theme();
  const auto accent = static_cast<AccentColor>(GENERATE(range(0, kAccentColorCount)));
  CAPTURE(label(theme), label(accent));
  const theme::Design design = theme::design_of(theme, accent);
  const theme::Palette& c = design.palette;
  for (const ImVec4 window : {c.window, c.side, c.page, c.popup}) {
    const ImVec4 back = theme::with_alpha(window, 1.0F);
    CHECK(contrast(over(c.text, back), back) >= 7.0);
    CHECK(contrast(over(c.text_secondary, back), back) >= 4.5);
    CHECK(contrast(c.warn, back) >= 4.5);
    CHECK(contrast(c.good, back) >= 4.5);
  }
  const ImVec4 page = theme::with_alpha(c.page, 1.0F);
  const ImVec4 chosen = over(c.chosen, theme::with_alpha(c.side, 1.0F));
  CHECK(contrast(over(c.on_chosen, chosen), chosen) >= 4.5);
  CHECK(contrast(over(design.accent.text, page), page) >= 4.5);
  CHECK(contrast(design.accent.on, design.accent.accent) >= 3.0);  // icons and short labels, in large
  const ImVec4 skip = theme::with_alpha(design.look.skip.fill, 1.0F);
  CHECK(contrast(design.look.skip.ink, skip) >= 7.0);
  CHECK(contrast(design.look.skip.ink_lit, theme::with_alpha(design.look.skip.lit, 1.0F)) >= 4.5);
}

TEST_CASE("Theme: a bar without room gives up what a key replaces, never play nor settings", "[app][theme]") {
  using overlay::Act;
  using overlay::Acts;
  const Acts all{Act::Play,     Act::EpisodeBack, Act::EpisodeNext,  Act::ChapterBack, Act::ChapterNext,
                 Act::Back,     Act::Forward,     Act::Mute,         Act::Subtitles,   Act::Audio,
                 Act::Settings, Act::Fullscreen,  Act::VolumeSlider, Act::Chapter,     Act::Total};
  const auto width = [](const Acts& acts) {
    return 40.0F *
               static_cast<float>(acts.count({Act::Play, Act::EpisodeBack, Act::EpisodeNext, Act::ChapterBack,
                                              Act::ChapterNext, Act::Back, Act::Forward, Act::Mute,
                                              Act::Subtitles, Act::Audio, Act::Settings, Act::Fullscreen})) +
           100.0F * static_cast<float>(acts.count({Act::VolumeSlider, Act::Chapter})) +
           50.0F * static_cast<float>(acts.count({Act::Total}));
  };
  CHECK(overlay::fit(all, 2000.0F, width) == all);
  for (float room = 0.0F; room < 900.0F; room += 10.0F) {
    CAPTURE(room);
    const Acts shown = overlay::fit(all, room, width);
    CHECK(shown.count({Act::Play, Act::Settings, Act::Fullscreen}) == 3);
    if (room >= 120.0F) CHECK(width(shown) <= room);
    // The steps back and forth go together.
    CHECK(shown.has(Act::Back) == shown.has(Act::Forward));
    CHECK(shown.has(Act::ChapterBack) == shown.has(Act::ChapterNext));
    if (shown.has(Act::Chapter)) CHECK(shown.has(Act::Subtitles));
  }
}

TEST_CASE("Theme: each bar stays in the window, under the height the subtitles leave it",
          "[app][ui][theme]") {
  struct Size {
    int width, height, scale;
  };
  const UiTheme theme = any_theme();
  const i18n::Language language = GENERATE(i18n::Language::English, i18n::Language::French);
  i18n::set_language(language);
  for (const Size size : {Size{1280, 720, 100}, Size{640, 360, 100}, Size{480, 270, 100}, Size{960, 540, 200},
                          Size{2560, 1440, 150}}) {
    CAPTURE(label(theme), size.width, size.height, size.scale);
    ThemedPlayer player(size.width, size.height, size.scale, theme);
    test::draw_plain_lines();
    player.play();
    CHECK(test::cut_text() <= test::kWholeText);
    const ImGuiWindow* bar = shown_window("##controls");
    REQUIRE(bar != nullptr);
    CHECK(static_cast<int>(bar->Pos.y) >= size.height - player.last().bottom - 1);
    for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows) {
      if (!window->WasActive || window->Hidden || (window->Flags & ImGuiWindowFlags_Tooltip) != 0) continue;
      INFO(window->Name);
      CHECK(window->Pos.x >= -0.5F);
      CHECK(window->Pos.x + window->Size.x <= static_cast<float>(size.width) + 0.5F);
      CHECK(window->Pos.y + window->Size.y <= static_cast<float>(size.height) + 0.5F);
    }
  }
  i18n::set_language(i18n::Language::English);
}

TEST_CASE("Theme: the settings show every page whole, in each theme and language", "[app][ui][theme]") {
  const UiTheme theme = any_theme();
  const i18n::Language language = GENERATE(i18n::Language::English, i18n::Language::French);
  i18n::set_language(language);
  ThemedPlayer player(1440, 810, 100, theme);
  test::draw_plain_lines();
  player.ui().open_settings();
  player.play();
  const bool tabs = theme::look().nav != theme::Nav::List;
  for (const SettingsPage& page : kPages) {
    CAPTURE(label(theme), page.category, page.name);
    if (tabs && theme::look().nav == theme::Nav::Rail) player.press(page.category);
    player.press(page.name);
    CHECK(test::cut_text() <= test::kWholeText);
  }
  i18n::set_language(i18n::Language::English);
}

TEST_CASE("Theme: changed during playback, it brings its font and its icons at once", "[app][ui][theme]") {
  ThemedPlayer player(1280, 720, 100, UiTheme::Classic);
  CHECK_FALSE(theme::has_icon(Icon::Play));
  for (int i = 0; i < kUiThemeCount; ++i) {
    const auto theme = static_cast<UiTheme>(i);
    CAPTURE(label(theme));
    player.wear(theme);
    CHECK(theme::current() == theme);
    CHECK(theme::has_icon(Icon::Play) == (theme != UiTheme::Classic));
    CHECK(theme::has_icon(Icon::Subtitles) == (theme != UiTheme::Classic));
    CHECK(theme::strong_font() != nullptr);
    CHECK(shown_window("##controls") != nullptr);
  }
  player.wear(UiTheme::Classic);
  CHECK_FALSE(theme::has_icon(Icon::Play));
}

}  // namespace kirari::app::play
