// The interface's themes (theme.h): their colours read, their playback bars keep what they promise and stay
// in the window, their menus show every page whole.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

#include <SDL3/SDL.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <imgui.h>
#include <imgui_internal.h>  // the windows, and ActivateItemByID

#include "app/play/i18n/i18n.h"
#include "app/play/screen/glass_plan.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/home_view.h"
#include "app/play/ui/menu/page_list.h"
#include "app/play/ui/motion.h"
#include "app/play/ui/overlay/acts.h"
#include "app/play/ui/overlay/overlay.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"
#include "app/play/ui/ui.h"
#include "app/play/ui/ui_fonts.h"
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

// The lightest ground a pane gives, whatever the picture behind it.
ImVec4 lightest(const theme::Pane& pane) {
  const float linear = std::min(pane.brightest, 1.0F);
  const float grey = linear <= 0.0031308F ? linear * 12.92F : 1.055F * std::pow(linear, 1.0F / 2.4F) - 0.055F;
  return over(pane.tint, {grey, grey, grey, 1.0F});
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
    set_reduced_motion(false);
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
  // Everything where its movement ends.
  void stand_still() {
    settings_.reduce_motion = true;
    wear(settings_.theme);
  }
  // Long enough for the fades to settle; paused, the bar stays.
  void play(int frames = 20) {
    for (int i = 0; i < frames; ++i) last_ = ui_->frame(now_ += kUiFrameUs, view_, actions_);
  }
  // Presses the item of this name wherever it is, the pointer away from it: a bar at rest is not drawn again.
  void press(const char* name) {
    std::vector<ImGuiID> seeds;
    for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
      if (window->WasActive) seeds.push_back(window->ID);
    for (const ImGuiID seed : seeds) activate(ImHashStr(name, 0, seed));
    play(12);
  }
  // Presses a line of the menu the bar has open, by its identifier. quick: the button is down and up between
  // two frames, a tap on a trackpad; ImGui spreads it over the frames due to that input, and the line answers
  // in the last of them.
  void press_line(const char* id, bool quick = false, int frames_after = 12) {
    const ImGuiWindow* menu = ImGui::GetCurrentContext()->OpenPopupStack.back().Window;
    REQUIRE(menu != nullptr);
    activate(ImHashStr("##line", 0, ImHashStr(id, 0, menu->ID)), quick ? 2 : 0);
    play(frames_after);
  }
  // The pointer brought onto the button of the bar of this name: the bar's window, or that of the middle.
  bool hover(const char* name) {
    std::vector<ImRect> places;
    std::vector<ImGuiID> wanted;
    for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows) {
      if (!window->WasActive) continue;
      places.push_back(window->Rect());
      wanted.push_back(ImHashStr(name, 0, window->ID));
    }
    for (const ImRect& place : places) {
      for (float y = place.Min.y + 8.0F; y < place.Max.y; y += 16.0F) {
        for (float x = place.Min.x + 8.0F; x < place.Max.x; x += 24.0F) {
          point(x, y);
          play(1);
          if (std::ranges::find(wanted, ImGui::GetCurrentContext()->HoveredId) == wanted.end()) continue;
          play(4);
          return true;
        }
      }
    }
    return false;
  }
  // A key pressed and released; true if the interface kept it from the player.
  bool strike(SDL_Keycode key, SDL_Keymod mod = SDL_KMOD_NONE) {
    bool kept = true;
    for (const SDL_EventType type : {SDL_EVENT_KEY_DOWN, SDL_EVENT_KEY_UP}) {
      SDL_Event event{};
      event.type = type;
      event.key.key = key;
      event.key.mod = type == SDL_EVENT_KEY_DOWN ? mod : SDL_KMOD_NONE;
      event.key.down = type == SDL_EVENT_KEY_DOWN;
      if (!ui_->handle(event, now_, actions_)) kept = false;
    }
    play(12);
    return kept;
  }
  // Goes to this page of the settings the way the theme gives: a list of them all, or the categories first,
  // then tabs (Classic) or connected buttons (Material).
  void go(const SettingsPage& page) {
    if (theme::look().nav == theme::Nav::List) return press(page.name);
    const bool classic = theme::look().nav == theme::Nav::Tabs;
    if (classic) {
      int category = -1;
      const char* shown = "";
      for (const SettingsPage& each : settings_pages()) {
        if (std::string_view(each.category) != std::exchange(shown, each.category)) ++category;
        if (each.id == page.id) break;
      }
      activate(ImHashStr("##category", 0,
                         ImHashData(&category, sizeof(category), settings_window("/##categories_").ID)));
      play(12);
    } else {
      press(page.category);
    }
    if (std::ranges::count_if(settings_pages(), [&](const SettingsPage& each) {
          return std::string_view(each.category) == page.category;
        }) < 2)
      return;
    const ImGuiID pages = classic ? ImHashStr("##tabs", 0, ImGui::FindWindowByName("###settings")->ID)
                                  : ImHashStr("##parts", 0, settings_window("/##pages_").ID);
    activate(ImHashStr(i18n::tr(page.name), 0, pages));
    play(12);
  }
  // The child window of the settings whose own name starts so.
  static ImGuiWindow& settings_window(std::string_view name) {
    ImGuiWindow* found = nullptr;
    for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows) {
      const std::string_view path(window->Name);
      if (window->WasActive && path.contains(name) && path.rfind('/') == path.find(name)) found = window;
    }
    REQUIRE(found != nullptr);
    return *found;
  }
  // The home screen instead of the video, a few frames.
  void rest(HomeView& home, int frames = 6) {
    for (int i = 0; i < frames; ++i) static_cast<void>(ui_->home(now_ += kUiFrameUs, home, actions_));
  }
  std::vector<Input>& actions() { return actions_; }
  PlayerUi& ui() { return *ui_; }
  std::int64_t now() const { return now_; }
  const UiFrame& last() const { return last_; }

 private:
  void point(float x, float y) {
    SDL_Event moved{};
    moved.type = SDL_EVENT_MOUSE_MOTION;
    moved.motion.x = x;
    moved.motion.y = y;
    ui_->handle(moved, now_, actions_);
  }
  void activate(ImGuiID item, int frames_before = 0) {
    point(1.0F, 1.0F);
    play(frames_before);
    ImGui::ActivateItemByID(item);
    play(1);
  }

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

struct Letters {
  int drawn = 0;
  int blurred = 0;  // stretched, or between two pixels
};

// The letters and icons of the last frame: each is a rectangle of the atlas, whose texels must fall on as
// many whole pixels for the texture's filter to leave them as FreeType drew them.
Letters letters() {
  Letters found;
  for (const ImDrawList* list : ImGui::GetDrawData()->CmdLists) {
    for (const ImDrawCmd& cmd : list->CmdBuffer) {
      const ImTextureData* tex = cmd.TexRef._TexData;
      if (cmd.UserCallback != nullptr || tex != ImGui::GetIO().Fonts->TexData) continue;
      for (unsigned i = cmd.IdxOffset; i + 5 < cmd.IdxOffset + cmd.ElemCount; ++i) {
        const ImDrawIdx* index = &list->IdxBuffer[static_cast<int>(i)];
        const unsigned first = index[0];
        if (index[1] != first + 1 || index[2] != first + 2 || index[3] != first || index[4] != first + 2 ||
            index[5] != first + 3)
          continue;
        const ImDrawVert& from = list->VtxBuffer[static_cast<int>(cmd.VtxOffset + first)];
        const ImDrawVert& to = list->VtxBuffer[static_cast<int>(cmd.VtxOffset + first + 2)];
        const float wide = (to.uv.x - from.uv.x) * static_cast<float>(tex->Width);
        const float tall = (to.uv.y - from.uv.y) * static_cast<float>(tex->Height);
        if (wide < 0.9F || tall < 0.9F) continue;  // a plain shape: one white texel
        const auto apart = [](float a, float b) { return std::abs(a - b) > 0.02F; };
        ++found.drawn;
        if (apart(to.pos.x - from.pos.x, wide) || apart(to.pos.y - from.pos.y, tall) ||
            apart(from.pos.x, std::round(from.pos.x)) || apart(from.pos.y, std::round(from.pos.y)))
          ++found.blurred;
      }
    }
  }
  return found;
}

// The texels beside a glyph belong to nobody: the drawing blends them with its edge.
int inked_beside_glyphs(ImFontAtlas& atlas) {
  const ImTextureData& tex = *atlas.TexData;
  const auto inked = [&](int x, int y) {
    return x < tex.Width && y < tex.Height && tex.Pixels[(y * tex.GetPitch()) + (x * tex.BytesPerPixel)] != 0;
  };
  int found = 0;
  for (int i = 0; i < atlas.Builder->BakedPool.Size; ++i) {
    const ImFontBaked& baked = atlas.Builder->BakedPool[i];
    for (const ImFontGlyph& glyph : baked.Glyphs) {
      if (baked.WantDestroy || glyph.PackId == ImFontAtlasRectId_Invalid) continue;
      const ImTextureRect r = *ImFontAtlasPackGetRect(&atlas, glyph.PackId);
      for (int y = r.y; y < r.y + r.h; ++y) found += inked(r.x + r.w, y) ? 1 : 0;
      for (int x = r.x; x < r.x + r.w; ++x) found += inked(x, r.y + r.h) ? 1 : 0;
    }
  }
  return found;
}

}  // namespace

TEST_CASE("Theme: every text reads on its background, with each accent", "[app][theme]") {
  const UiTheme theme = any_theme();
  const auto accent = static_cast<AccentColor>(GENERATE(range(0, kAccentColorCount)));
  CAPTURE(label(theme), label(accent));
  const theme::Design design = theme::design_of(theme, accent);
  const theme::Palette& c = design.palette;
  for (const ImVec4 window : {c.window, c.page, c.popup}) {
    const ImVec4 back = theme::with_alpha(window, 1.0F);
    CHECK(contrast(over(c.text, back), back) >= 7.0);
    CHECK(contrast(over(c.text_secondary, back), back) >= 4.5);
    CHECK(contrast(c.warn, back) >= 4.5);
    CHECK(contrast(c.good, back) >= 4.5);
  }
  // The column of the settings, which only holds names, is a veil where the window is glass.
  const ImVec4 side =
      design.look.panel.on() ? over(c.side, lightest(design.look.panel)) : theme::with_alpha(c.side, 1.0F);
  CHECK(contrast(over(c.text, side), side) >= 7.0);
  CHECK(contrast(over(c.text_secondary, side), side) >= 4.5);
  const ImVec4 page = theme::with_alpha(c.page, 1.0F);
  const ImVec4 chosen = over(c.chosen, side);
  CHECK(contrast(over(c.on_chosen, chosen), chosen) >= 4.5);
  CHECK(contrast(over(design.accent.text, page), page) >= 4.5);
  CHECK(contrast(design.accent.on, design.accent.accent) >= 3.0);  // icons and short labels, in large
  const ImVec4 skip = theme::with_alpha(design.look.skip.fill, 1.0F);
  CHECK(contrast(design.look.skip.ink, skip) >= 7.0);
  CHECK(contrast(design.look.skip.ink_lit, theme::with_alpha(design.look.skip.lit, 1.0F)) >= 4.5);
}

TEST_CASE("Theme: white text reads on every pane, over a white picture too", "[app][theme][glass]") {
  const UiTheme theme = any_theme();
  const theme::Look look = theme::design_of(theme, AccentColor::Theme).look;
  for (const theme::Pane& pane : {look.bar, look.menus, look.panel}) {
    if (!pane.on()) continue;
    CAPTURE(label(theme), pane.spread);
    const ImVec4 back = lightest(pane);
    CHECK(contrast({1.0F, 1.0F, 1.0F, 1.0F}, back) >= 4.5);
    // Where the picture cannot be read, over white.
    CHECK(contrast({1.0F, 1.0F, 1.0F, 1.0F}, over(pane.plain, {1.0F, 1.0F, 1.0F, 1.0F})) >= 4.5);
  }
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
  std::vector<std::string> before;
  for (const SettingsPage& page : kPages) {
    CAPTURE(label(theme), page.category, page.name);
    player.go(page);
    // Its groups are windows of its own: the page did change.
    std::vector<std::string> groups;
    for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
      if (window->WasActive && std::string_view(window->Name).contains("/##page_"))
        groups.emplace_back(window->Name);
    std::ranges::sort(groups);
    CHECK(groups != before);
    before = std::move(groups);
    CHECK(test::cut_text() <= test::kWholeText);
  }
  i18n::set_language(i18n::Language::English);
}

TEST_CASE("Theme: a page of the settings opens at its top, whatever the last one scrolled",
          "[app][ui][theme]") {
  const UiTheme theme = any_theme();
  CAPTURE(label(theme));
  ThemedPlayer player(960, 540, 100, theme);
  player.ui().open_settings();
  player.play();
  for (const SettingsPage& page : kPages) {
    CAPTURE(page.category, page.name);
    player.go(page);
    ImGuiWindow& shown = ThemedPlayer::settings_window("/##page_");
    CHECK(shown.Scroll.y == 0.0F);
    ImGui::SetScrollY(&shown, shown.ScrollMax.y);
    player.play(2);
  }
}

// The popup on top; none: a test that opened nothing.
ImGuiWindow& open_popup() {
  const ImGuiContext& g = *ImGui::GetCurrentContext();
  REQUIRE_FALSE(g.OpenPopupStack.empty());
  ImGuiWindow* popup = g.OpenPopupStack.back().Window;
  REQUIRE(popup != nullptr);
  return *popup;
}

TEST_CASE("Theme: the list of themes shows them all, with the theme's margins", "[app][ui][theme]") {
  const UiTheme theme = any_theme();
  CAPTURE(label(theme));
  ThemedPlayer player(1280, 720, 100, theme);
  player.ui().open_settings();
  player.play();
  player.go(kPages.front());
  player.press("##Theme");
  const ImGuiWindow& list = open_popup();
  CHECK(list.ScrollMax.y == 0.0F);
  CHECK(list.WindowPadding.y > 0.0F);
  // A menu or a tooltip opened from the settings has them too: their window has none in most themes.
  CHECK(ImGui::GetStyle().WindowPadding.x > 0.0F);
}

TEST_CASE("Theme: in a low window, the settings take its height and show the current page's name",
          "[app][ui][theme]") {
  const UiTheme theme = any_theme();
  CAPTURE(label(theme));
  ThemedPlayer player(853, 480, 100, theme);
  player.ui().open_settings();
  player.play();
  CHECK(ImGui::FindWindowByName("###settings")->Size.y >= 440.0F);
  if (theme::look().nav != theme::Nav::List) return;
  player.go(kPages.back());
  player.play(4);
  const ImGuiWindow& column = ThemedPlayer::settings_window("/##categories_");
  CHECK(column.Scroll.y == column.ScrollMax.y);
}

TEST_CASE("Theme: the track menus are as wide as their longest name", "[app][ui][theme]") {
  const UiTheme theme = any_theme();
  CAPTURE(label(theme));
  ThemedPlayer player(1280, 720, 100, theme);
  const std::string name = "Japanese · FLAC 5.1 · Director's commentary with the whole cast";
  player.ui().set_tracks(
      {.audio = {{.index = 1, .label = name}, {.index = 2, .label = "English"}}, .audio_selected = 1});
  player.play();
  player.press("##audio");
  CHECK(open_popup().Size.x > ImGui::CalcTextSize(name.c_str()).x);
}

TEST_CASE("Theme: a long message in a low window is not read over the buttons of the middle",
          "[app][ui][theme]") {
  const UiTheme theme = GENERATE(UiTheme::Adwaita, UiTheme::Glass);
  CAPTURE(label(theme));
  ThemedPlayer player(640, 360, 100, theme);
  player.play();
  const ImGuiWindow* transport = ImGui::FindWindowByName("##transport");
  REQUIRE(transport != nullptr);
  CHECK(transport->Active);
  std::string message = "No subtitles added:";
  for (int i = 0; i < 24; ++i) message += " to be read";
  player.ui().controls().warn(i18n::Translated::data(message), player.now());
  player.play();
  CHECK_FALSE(transport->Active);
}

TEST_CASE("Theme: the settings close by their button, wherever the theme puts it", "[app][ui][theme]") {
  const UiTheme theme = any_theme();
  for (const int width : {1440, 640}) {
    CAPTURE(label(theme), width);
    ThemedPlayer player(width, width * 9 / 16, 100, theme);
    player.ui().open_settings();
    player.play();
    REQUIRE(player.ui().settings_open());
    player.press("#CLOSE");
    CHECK_FALSE(player.ui().settings_open());
  }
}

TEST_CASE("Theme: Apple's two go back and forth through the pages seen", "[app][ui][theme]") {
  const UiTheme theme = GENERATE(UiTheme::MacOS, UiTheme::Glass);
  CAPTURE(label(theme));
  ThemedPlayer player(1440, 810, 100, theme);
  player.ui().open_settings();
  player.play();
  // A page is told by one of its groups, each a window of its own.
  const auto shows = [](std::string_view group) {
    return std::ranges::any_of(ImGui::GetCurrentContext()->Windows, [&](const ImGuiWindow* window) {
      return window->WasActive && std::string_view(window->Name).contains(group);
    });
  };
  player.press("Image");
  REQUIRE(shows("/Colors"));
  player.press("Subtitles");
  REQUIRE(shows("/Placement"));
  player.press("##back");
  CHECK(shows("/Colors"));
  player.press("##back");
  CHECK_FALSE(shows("/Colors"));  // Video, where the menu opened
  player.press("##back");         // nothing before it
  player.press("##forth");
  CHECK(shows("/Colors"));
  // A page picked from the list starts a new way forth.
  player.press("Export");
  player.press("##forth");
  CHECK_FALSE(shows("/Placement"));
  player.press("##back");
  CHECK(shows("/Colors"));
}

TEST_CASE("Theme: Material's bar ends beside its settings and comes back after them", "[app][ui][theme]") {
  ThemedPlayer player(1440, 810, 100, UiTheme::Material);
  const float whole = shown_window("##controls")->Size.x;
  player.ui().open_settings();
  player.play();
  const ImGuiWindow* menu = shown_window("###settings");
  REQUIRE(menu != nullptr);
  CHECK(shown_window("##controls")->Rect().Max.x <= menu->Pos.x + 1.0F);
  player.press("#CLOSE");
  CHECK(shown_window("##controls")->Size.x == whole);
}

TEST_CASE("Theme: the menu of the picture enhancements is whole, and leads to its page", "[app][ui][theme]") {
  const auto theme = static_cast<UiTheme>(GENERATE(range(1, kUiThemeCount)));  // Classic has none
  const i18n::Language language = GENERATE(i18n::Language::English, i18n::Language::French);
  i18n::set_language(language);
  CAPTURE(label(theme));
  ThemedPlayer player(1440, 810, 100, theme);
  test::draw_plain_lines();
  player.press("##picture");
  const bool open = !ImGui::GetCurrentContext()->OpenPopupStack.empty();
  const float cut = test::cut_text();
  const float name = ImGui::CalcTextSize(i18n::tr("Quality preset")).x;
  i18n::set_language(i18n::Language::English);
  REQUIRE(open);
  CHECK(cut <= test::kWholeText);
  // The preset's name stays clear of its list, which takes 168 points at least.
  const ImGuiWindow* menu = ImGui::GetCurrentContext()->OpenPopupStack.front().Window;
  REQUIRE(menu != nullptr);
  CHECK(menu->Size.x - 2.0F * std::max(menu->WindowPadding.x, 18.0F) >= name + 168.0F + 8.0F);
  // A name that runs over the next tile takes its glass away; so do the lenses in the middle of the picture.
  CHECK(plan_glass(*ImGui::GetDrawData(), true).plain.empty());
}

TEST_CASE("Theme: a video without subtitles can be given some from the bar, by a file or a link",
          "[app][ui][theme]") {
  const UiTheme theme = any_theme();
  const i18n::Language language = GENERATE(i18n::Language::English, i18n::Language::French);
  i18n::set_language(language);
  CAPTURE(label(theme));
  float cut = 0.0F;
  std::size_t sizes = 0;
  std::vector<std::optional<std::string>> asked;
  bool stays = false;
  bool closes = false;
  bool corrected = false;
  for (const auto& [width, height, scale] : {std::tuple{1440, 810, 100}, std::tuple{640, 360, 100},
                                             std::tuple{480, 270, 100}, std::tuple{960, 540, 200}}) {
    ThemedPlayer player(width, height, scale, theme);
    player.ui().set_tracks({});
    test::draw_plain_lines();
    const auto opened = [] { return !ImGui::GetCurrentContext()->OpenPopupStack.empty(); };
    player.press("##subtitles");
    if (!opened() && width != 1440) continue;  // a bar too narrow gives this button up (acts.cpp)
    ++sizes;
    if (!opened()) break;
    cut = std::max(cut, test::cut_text());
    player.press_line("file");
    player.press("##subtitles");
    if (!opened()) break;
    static_cast<void>(SDL_SetClipboardText(" https://a.org/Show 01.srt\n"));
    player.press_line("link");
    stays = opened();
    if (!stays) break;
    cut = std::max(cut, test::cut_text());
    player.press(i18n::tr("Add"));
    closes = !opened();
    // What is no address of a file: the menu says so under the field, whole.
    static_cast<void>(SDL_SetClipboardText("http://a.org/1.srt"));
    player.press("##subtitles");
    player.press_line("link");
    const float height_before = ImGui::GetCurrentContext()->OpenPopupStack.back().Window->Size.y;
    player.strike(SDLK_V, SDL_KMOD_LCTRL);
    player.strike(SDLK_RETURN);
    corrected = opened() && ImGui::GetCurrentContext()->OpenPopupStack.back().Window->Size.y > height_before;
    if (!corrected) break;
    cut = std::max(cut, test::cut_text());
    for (const Input& input : player.actions())
      if (const auto* add = std::get_if<AddSubtitles>(&input)) asked.push_back(add->link);
  }
  i18n::set_language(i18n::Language::English);
  CHECK(cut <= test::kWholeText);
  CHECK(stays);
  CHECK(closes);
  CHECK(corrected);
  const std::optional<std::string> link = "https://a.org/Show%2001.srt";
  REQUIRE(asked.size() == 2 * sizes);
  for (std::size_t i = 0; i < asked.size(); ++i) CHECK(asked[i] == (i % 2 == 0 ? std::nullopt : link));
  CHECK(sizes >= 2);
}

TEST_CASE("The link of subtitles takes the keyboard while the video is paused: Enter adds, Escape closes",
          "[app][ui][theme]") {
  ThemedPlayer player(1280, 720, 100, UiTheme::Classic);
  const auto opened = [] { return !ImGui::GetCurrentContext()->OpenPopupStack.empty(); };
  REQUIRE(SDL_SetClipboardText("https://a.org/1.srt"));
  const bool quick = GENERATE(false, true);
  CAPTURE(quick);
  player.press("##subtitles");
  player.play(60);  // the menu at rest: no hover left to have frames drawn
  player.press_line("link", quick);
  REQUIRE(opened());
  CHECK(player.strike(SDLK_Q));  // a letter of the address, not "quit"
  CHECK(player.strike(SDLK_RETURN));
  CHECK_FALSE(opened());
  REQUIRE(player.actions().size() == 1);
  REQUIRE(std::holds_alternative<AddSubtitles>(player.actions().front()));
  CHECK(std::get<AddSubtitles>(player.actions().front()).link == "https://a.org/1.srt");
  // The field gone, the keys go back to the player.
  CHECK_FALSE(player.strike(SDLK_Q));
  // Not even while the field opens, before ImGui gives it the keyboard; a menu closed then gives them back.
  player.press("##subtitles");
  player.press_line("link", quick, 0);
  CHECK_FALSE(ImGui::GetIO().WantTextInput);
  CHECK(player.strike(SDLK_Q));
  CHECK(ImGui::GetIO().WantTextInput);
  player.strike(SDLK_ESCAPE);
  player.press("##subtitles");
  player.press_line("link", quick, 0);
  CHECK(player.strike(SDLK_ESCAPE));
  CHECK_FALSE(player.strike(SDLK_Q));
  // Escape closes the field alone; the menu opened again shows the tracks.
  player.press("##subtitles");
  player.press_line("link");
  CHECK(player.strike(SDLK_ESCAPE));
  CHECK_FALSE(opened());
  player.press("##subtitles");
  REQUIRE(opened());
  CHECK_FALSE(ImGui::GetIO().WantTextInput);
  CHECK(player.actions().size() == 1);
  // Copied after the field opened, over something else than a link: Ctrl+V. Enter alone adds nothing.
  REQUIRE(SDL_SetClipboardText("some text"));
  player.press_line("link");
  CHECK(player.strike(SDLK_RETURN));
  CHECK(opened());
  CHECK(player.actions().size() == 1);
  REQUIRE(SDL_SetClipboardText("https://a.org/2.srt"));
  CHECK(player.strike(SDLK_V, SDL_KMOD_LCTRL));
  CHECK(player.strike(SDLK_RETURN));
  CHECK_FALSE(opened());
  REQUIRE(player.actions().size() == 2);
  CHECK(std::get<AddSubtitles>(player.actions().back()).link == "https://a.org/2.srt");
  // An address to correct stays in the field, which keeps the keyboard.
  REQUIRE(SDL_SetClipboardText("http://a.org/3.srt"));
  player.press("##subtitles");
  player.play(60);
  player.press_line("link", quick);
  CHECK(player.strike(SDLK_V, SDL_KMOD_LCTRL));  // the first key of the field: ImGui has its shortcuts ready
  REQUIRE(SDL_SetClipboardText(""));
  CHECK(player.strike(SDLK_RETURN));
  CHECK(opened());
  CHECK(ImGui::GetIO().WantTextInput);
  CHECK(player.actions().size() == 2);
  CHECK(player.strike(SDLK_A, SDL_KMOD_LCTRL));
  CHECK(player.strike(SDLK_C, SDL_KMOD_LCTRL));
  char* copied = SDL_GetClipboardText();
  CHECK(std::string_view(copied) == "http://a.org/3.srt");
  SDL_free(copied);
}

TEST_CASE("Theme: the home screen cuts no text, with and without videos to resume", "[app][ui][theme]") {
  struct Size {
    int width, height, scale;
  };
  const UiTheme theme = any_theme();
  const i18n::Language language = GENERATE(i18n::Language::English, i18n::Language::French);
  i18n::set_language(language);
  for (const Size size : {Size{1280, 720, 100}, Size{640, 360, 100}, Size{480, 270, 100}, Size{960, 540, 200},
                          Size{2560, 1440, 150}}) {
    for (const int count : {0, 1, 3, 8}) {
      CAPTURE(label(theme), size.width, size.height, size.scale, count);
      ThemedPlayer player(size.width, size.height, size.scale, theme);
      test::draw_plain_lines();
      HomeView home;
      for (int i = 0; i < count; ++i)
        home.recent.push_back({.file = "/videos/" + std::to_string(i % 2) + "/" + std::to_string(i) + ".mkv",
                               .title = "A Rather Long Name of a Series - 0" + std::to_string(i),
                               .remaining = i18n::tr_format("{} min left", 12),
                               .progress = 0.5F});
      player.rest(home);
      CHECK(test::cut_text() <= test::kWholeText);
      CHECK_FALSE(home.open_file);
      CHECK_FALSE(home.open_recent.has_value());
    }
  }
  i18n::set_language(i18n::Language::English);
}

TEST_CASE("Theme: every letter and icon falls on whole pixels, at the size it was rasterized",
          "[app][ui][theme]") {
  const UiTheme theme = any_theme();
  const int scale = GENERATE(100, 125, 150);
  CAPTURE(label(theme), scale);
  ThemedPlayer player(1920, 1080, scale, theme);
  player.stand_still();
  const auto sharp = [] {
    const Letters found = letters();
    CHECK(found.drawn > 20);
    CHECK(found.blurred == 0);
  };
  sharp();
  if (theme::has_icon(Icon::Play)) {
    REQUIRE(player.hover("##play"));
    sharp();
  }
  player.ui().open_settings();
  player.play();
  for (const SettingsPage& page : settings_pages()) {
    CAPTURE(page.name);
    player.go(page);
    player.play();
    sharp();
  }
  HomeView home;
  home.recent.push_back({.file = "/videos/1.mkv", .title = "A Series - 01", .progress = 0.5F});
  player.press("#CLOSE");
  player.rest(home);
  sharp();
}

TEST_CASE("Theme: without a video, the settings take the window's height, and keep their place over one",
          "[app][ui][theme]") {
  const UiTheme theme = any_theme();
  CAPTURE(label(theme));
  ThemedPlayer player(1280, 720, 125, theme);
  player.stand_still();
  player.ui().open_settings();
  player.play();
  const ImGuiWindow& menu = *ImGui::FindWindowByName("###settings");
  const ImRect over_video = menu.Rect();
  HomeView home;
  player.rest(home);
  CHECK(menu.Size.y >= 720.0F - 2.0F * 18.0F * 1.25F - 1.0F);
  player.play();
  CHECK(menu.Pos.y == over_video.Min.y);
  CHECK(menu.Size.y == over_video.GetHeight());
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
    CHECK(ImGui::GetStyle().FontSizeBase == theme_font(theme).size);
    CHECK(inked_beside_glyphs(*ImGui::GetIO().Fonts) == 0);
  }
  player.wear(UiTheme::Classic);
  CHECK_FALSE(theme::has_icon(Icon::Play));
}

}  // namespace kirari::app::play
