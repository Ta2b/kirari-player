// The player's interface: the Dear ImGui context, SDL3 events to ImGui (in output pixels, without ImGui's SDL
// backend), the embedded font scaled to the screen, the theme, and the interface frame, recomposed only when
// Controls asks for it.
//
// The mouse on the image (outside the bar): single click pauses, double click toggles full screen, right
// click pauses, wheel sets the volume. Keys stay with the player (input.h), except during text input in the
// interface.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "app/play/player/links.h"
#include "app/play/session/input.h"
#include "app/play/ui/calibration_view.h"
#include "app/play/ui/controls.h"
#include "app/play/ui/controls_draw.h"
#include "app/play/ui/first_run.h"
#include "app/play/ui/home/home_stills.h"
#include "app/play/ui/home_view.h"
#include "app/play/ui/log_console.h"
#include "app/play/ui/logo.h"
#include "app/play/ui/menu/panel_state.h"
#include "app/play/ui/menu/settings_panel.h"
#include "app/play/ui/next_preview.h"
#include "app/play/ui/seek_previews.h"
#include "app/play/ui/series_card.h"
#include "app/play/ui/skip_offer.h"
#include "app/play/ui/ui_fonts.h"
#include "core/types.h"

struct SDL_Window;
union SDL_Event;
struct ImGuiContext;

namespace kirari::app::play {

class PlaceboScreen;
struct MenuScreen;

// The interface fonts, looked up (fontconfig) and read on a thread while the screen opens: when cold, FcInit
// builds its cache (300 ms for about a hundred fonts) and the Japanese font often weighs 17 MB. They
// complement the embedded font (ui_fonts.h).
class FontSearch {
 public:
  static FontSearch start();
  // The fonts found, the main one first; waits for the search to end. Without a thread (refused by the
  // system), the search runs here.
  std::vector<FontFile> take();

 private:
  std::unique_ptr<std::vector<FontFile>> found_ = std::make_unique<std::vector<FontFile>>();
  std::jthread thread_;
};

class PlayerUi {
 public:
  // Refusal: ImGui context impossible (LibraryUnavailable).
  static std::expected<std::unique_ptr<PlayerUi>, Refusal> create(SDL_Window* window, std::string title,
                                                                  FontSearch& fonts);
  ~PlayerUi();
  PlayerUi(const PlayerUi&) = delete;
  PlayerUi& operator=(const PlayerUi&) = delete;

  // An SDL event. ImGui sees it; the mouse shows the bar. Gestures on the image go into actions. true: the
  // interface takes the event (input in progress), the player does not handle it.
  bool handle(const SDL_Event& event, std::int64_t now_us, std::vector<Input>& actions);
  // The image comes on screen at now_ns (SDL_GetTicksNS), at the opening or after a reload: the presses made
  // before then, still in SDL's queue or here, were meant for the home screen or for "Loading", neither for
  // the image nor for the bar that comes back. So was the first one of a double click that ends on the video.
  void ignore_earlier_clicks(std::uint64_t now_ns);
  // Recomposes the interface if Controls asks for it (at most ~60 Hz); returns what to draw. Interface
  // clicks, and a single click on the image once its delay has passed, go into actions.
  UiFrame frame(std::int64_t now_us, const ControlsView& view, std::vector<Input>& actions);
  // An interface animation in progress (bar, menu, cards): the loop comes back within kUiFrameUs at most.
  bool animating(std::int64_t now_us, bool paused) const {
    return panel_.animating() || controls_.animating(now_us, paused) || motion_noted();
  }
  // The engine preparation frame (before playback), recomposed on every call. Non-null actions: the settings
  // menu is drawn on it too, and its requests go into actions (loading_settings.h).
  const ImDrawData* preparation(std::int64_t now_us, const PrepareView& view,
                                std::vector<Input>* actions = nullptr);
  // Before a preparation: the menu shows these settings, without the previous chain (anything touching the
  // chain then asks for a reload).
  void preparing(const PlaySettings& settings);
  // The welcome screen frame (first_run.h), recomposed on every call.
  const ImDrawData* welcome(std::int64_t now_us, FirstRunView& view);
  // The calibration screen (calibration_view.h), recomposed on every call.
  const ImDrawData* calibration(std::int64_t now_us, CalibrationView& view);
  // A frame of its own over the window (update_screen.h): draw composes it with ImGui, at the interface's
  // scale.
  const ImDrawData* dialog(std::int64_t now_us, const std::function<void(float scale)>& draw);
  // ImGui's keyboard navigation, for as long as the assistant lasts: Tab and the arrows go through the
  // choices, Enter and Space activate them, and letters are no longer player shortcuts. Alt+Enter stays the
  // desktop's full screen gesture. leaves_fullscreen: Escape leaves full screen before it reaches the screen,
  // which answers LeaveFullscreen.
  void set_keyboard_nav(bool on, bool leaves_fullscreen = false);
  // The home screen frame (home_view.h) and the settings menu if it is open; recomposed on every call.
  // Settings changed in the menu go into actions.
  const ImDrawData* home(std::int64_t now_us, HomeView& view, std::vector<Input>& actions);

  Controls& controls() { return controls_; }
  // The tracks the bar's menus offer, and the ones chosen.
  void set_tracks(TrackMenu tracks);
  // The current settings and what the settings menu offers. `refresh_host`: read the audio outputs and the
  // default player again while the menu is open.
  void set_settings(const PlaySettings& running, SettingsChoices choices, bool refresh_host = false);
  // The window's screen or its refresh rate changed during playback without a reopening: what the menu says
  // of it, and the Auto chain it builds, follow.
  void set_screen(const MenuScreen& screen);
  // The VRR state read again during playback (full screen): the auto mode warning follows it.
  void set_display_vrr(bool capable, std::optional<bool> armed, bool fullscreen) {
    choices_.display_vrr = capable;
    choices_.display_vrr_armed = armed;
    choices_.window_fullscreen = fullscreen;
  }
  // The profile measured on the screen of set_screen, when Auto follows it with these settings
  // (settings_pages.h: auto_follows).
  std::optional<CalibratedChain> followed_profile(const PlaySettings& settings) const;
  // Interpolation cut for lack of a card (motion_cut.h): Video > General says so; empty: restored.
  void set_motion_note(std::string note) { choices_.motion_note = std::move(note); }
  void set_running(const PlaySettings& running);
  // The HDR or SDR output and the screen's peak changed (system, screen, the home screen's own menu); the
  // output in Video > General follows them, without touching the other choices.
  void set_display_output(bool hdr_output, int auto_peak);
  void set_black_status(std::string status);  // true black line, Video > General (Display)
  void toggle_settings();
  void toggle_settings(const ToggleSettings& asked);
  void toggle_console();
  void open_settings();
  // The same with the home screen, if its theme shows a card and the window is wide enough for both.
  void open_beside_home();
  // The video's name, at the top of the image during playback.
  void set_title(std::string title);
  // The video file: the thumbnails shown when hovering the bar read it (seek_previews.h). The same video
  // reopened (a setting that reloads it) keeps its skipped themes, "Watch credits" and the series card;
  // chosen again on the home screen, it is played anew (home).
  void set_file(std::filesystem::path file) {
    if (file == file_) return;
    file_ = file;
    previews_.set_file(std::move(file));
    skip_.forget();
    controls_.dismiss_next({});
    series_card_.new_file();
  }
  // Anime list tracking (list_tracker.h): its card at the top left and the menu; null: none.
  void set_lists(std::shared_ptr<ListTracker> lists) {
    choices_.lists = lists;
    lists_ = std::move(lists);
  }
  // The next episode in the folder (none: no image card); store: themes.tsv (next_preview.h).
  void set_next_file(std::optional<std::filesystem::path> next, std::filesystem::path store) {
    next_preview_.set(std::move(next), std::move(store));
  }
  // The neighbouring episodes in the folder (titles), empty if there are none: the bar's ⏮ and ⏭ buttons, and
  // the end card. goes_on: continuous playback starts the next one (EpisodesBeside).
  void set_episodes(std::string previous, std::string next, bool goes_on);
  void close_settings();
  bool settings_open() const { return panel_.is_open(); }
  // Releases the interface textures on the screen before it is destroyed.
  void release(PlaceboScreen& screen);

 private:
  // Keys: "Skip", modifiers, Escape on a list, text input.
  bool handle_key(const SDL_Event& event, std::vector<Input>& actions);
  bool window_key(const SDL_KeyboardEvent& key) const;  // full screen's, under set_keyboard_nav
  bool skip_key(const SDL_Event& event, std::vector<Input>& actions);  // Enter and Escape for the "Skip"
                                                                       // button
  PlayerUi(SDL_Window* window, std::string title);
  void apply_scale();
  bool over_ui() const;
  void begin_frame(std::int64_t now_us);
  // One more frame is requested: input, a tooltip waiting, a pause in progress, a menu animating.
  bool redraw_asked(std::int64_t now_us) const;
  bool overlay_due(std::int64_t now_us) const;
  void route_clicks(std::int64_t now_us, std::vector<Input>& actions);
  void follow_text_input();
  SkipOffer skip_;          // "Skip opening" and the automatic skip
  SeriesCard series_card_;  // the folder's series to confirm, at the top left
  std::shared_ptr<ListTracker> lists_;
  // The series card, if it is due; true if it is on screen.
  bool draw_series_card(std::int64_t now_us);
  // The folder typed in the menu before it closed, once its disk has answered (SettingsPanel::folder_answer).
  void hide_cursor(bool hide);
  void take_folder_answer(std::vector<Input>& actions);
  // The settings menu over the video; its requests go into actions.
  void draw_panel_over_video(std::int64_t now_us, const ControlsView& view, std::vector<Input>& actions);

  SDL_Window* window_;
  std::vector<FontFile> fonts_;  // read by ImGui's atlas while the context lives
  // The interface font of the settings: its family in the atlas (empty: the embedded one) and its file.
  std::string font_family_;
  std::optional<FamilyFile> font_file_;
  UiTheme font_theme_ = UiTheme::Classic;
  // Puts the font of running_ in the atlas, with its theme's icons. Between two ImGui frames, the next one
  // about to be composed: the drawing of the previous one still names the atlas's textures.
  void follow_font();
  void load_theme_fonts();  // the atlas is empty
  ImGuiContext* context_ = nullptr;
  std::unique_ptr<LogoTexture> logo_;  // registered with the context: destroyed before it
  SeekPreviews previews_;              // its texture too
  HomeStills home_stills_;             // the images of the home screen
  NextPreview next_preview_;           // the image of the "Next episode" card
  bool next_goes_on_ = false;          // set_episodes
  panel::State panel_state_;           // the context's io.UserData (panel_style.h)
  Controls controls_;
  UiLook look_;
  // What apply_scale last made ImGui's style for; scale 0: never.
  struct StyledFor {
    float scale = 0.0F;
    UiTheme theme = UiTheme::Classic;
    AccentColor accent = AccentColor::Theme;
    bool operator==(const StyledFor&) const = default;
  };
  StyledFor styled_;
  LogConsole console_;
  bool console_drawn_ = false;         // in the last composed frame: a screen of its own leaves it out
  bool draw_console(ImVec2 bar = {});  // true if it is on screen; bar: LogConsole::draw
  SettingsPanel panel_;
  bool panel_drawn_ = false;  // the panel was in the last composed frame
  PlaySettings running_;
  SettingsChoices choices_;
  bool refresh_host_ = false;  // read the machine's choices again
  std::int64_t refreshed_us_ = 0;
  bool refresh_pending_ = false;  // the menu just opened: read again right away
  static constexpr std::int64_t kChoicesRefreshUs = 4'000'000;
  void refresh_choices(std::int64_t now_us);
  bool input_pending_ = false;
  bool close_popups_ = false;  // Escape on an open list: only it closes, on the next pass
  static constexpr int kSettleFrames = 2;
  int settle_ = 0;  // frames still to recompose after the last input
  // A hovered element waits for its tooltip (mouse still, then ImGui's delay): while paused, the interface
  // keeps recomposing until kTooltipWindowUs after the last input.
  static constexpr std::int64_t kTooltipWindowUs = 300'000;
  bool hover_waiting_ = false;
  std::int64_t last_input_us_ = 0;
  // The time (host clock) of the oldest user input not yet recomposed, read from SDL's timestamp: the wait in
  // the event queue counts (input_us column of --stats).
  std::int64_t input_at_us_ = 0;
  void note_input(const SDL_Event& event, std::int64_t now_us);
  void handle_wheel(const SDL_Event& event, std::int64_t now_us, std::vector<Input>& actions);
  std::int64_t last_busy_frame_us_ = 0;  // the last frame requested by a panel task
  struct Click {
    int button = 0;
    int count = 1;
    std::int64_t at_us = 0;
  };
  // A single left click waits for the double-click interval before pausing, so that a double click (full
  // screen) does not stop playback between its two clicks; 0: nothing pending. main.cpp (prepare_libraries)
  // gives SDL's double click the same interval.
  static constexpr std::int64_t kDoubleClickUs = 300'000;
  std::int64_t pending_pause_us_ = 0;
  std::int64_t last_right_click_us_ = -kDoubleClickUs;
  std::vector<Click> clicks_;  // waiting for the ImGui frame that will tell whether they touch the interface
  std::uint64_t clicks_from_ns_ = 0;  // ignore_earlier_clicks
  bool clicks_started_ = true;        // a press since then has begun its own series of clicks
  bool earlier_click(const SDL_Event& press);
  float wheel_ = 0.0F;  // wheel notches not yet turned into volume steps
  bool cursor_hidden_ = false;
  // A screen other than playback (preparation, assistant, calibration, dialog, home): the mouse shows again
  // and a drag on the bar ends.
  void off_playback();
  bool text_input_ = false;
  bool keyboard_nav_ = false;  // the assistant: Tab, arrows, Enter and Space go to ImGui
  bool nav_leaves_fullscreen_ = false;
  // A screen of its own is shown (home, assistant, calibration, preparation, dialog): the wheel scrolls what
  // is under the pointer, never the volume.
  bool screen_ = false;
  std::filesystem::path file_;  // the video set_file last gave; empty once back on the home screen
  std::int64_t last_frame_us_ = 0;
  const ImDrawData* draw_ = nullptr;  // last frame recomposed, if anything is visible in it
  std::uint64_t serial_ = 0;          // counts frame() recompositions (UiFrame::serial)
  int bottom_ = 0;                    // height of the bar in this frame
  int top_ = 0;                       // height of the title
};

}  // namespace kirari::app::play
