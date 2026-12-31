// The player's interface (ui.h): theme, SDL events to ImGui, clicks on the image, and the frames of playback,
// preparation, the assistant and the home screen.
#include "app/play/ui/ui.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <system_error>
#include <utility>

#include <SDL3/SDL_clipboard.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_keyboard.h>
#include <SDL3/SDL_mouse.h>
#include <SDL3/SDL_timer.h>
#include <SDL3/SDL_video.h>
#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/screen/host_facts.h"
#include "app/play/screen/placebo_imgui.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/session/external_subtitles.h"
#include "app/play/ui/glass_windows.h"
#include "app/play/ui/home/home_page.h"
#include "app/play/ui/hover_ink.h"
#include "app/play/ui/menu/host_choices.h"
#include "app/play/ui/menu/settings_pages.h"
#include "app/play/ui/next_card.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"
#include "app/play/ui/ui_fonts.h"
#include "app/play/ui/ui_scale.h"
#include "core/log.h"
#include "core/thread.h"

namespace kirari::app::play {

// --- Theme and event translation ---

namespace {

// A panel task (the optimisation) moves its bar forward: one frame every 100 ms, even while paused.
constexpr std::int64_t kBusyFrameUs = 100'000;

// The size, the theme or the accent changed: ImGui's style has to be redone (apply_scale).
bool restyle(const PlaySettings& wanted, const PlaySettings& shown) {
  return wanted.ui_scale != shown.ui_scale || wanted.theme != shown.theme || wanted.accent != shown.accent;
}

int mouse_button(Uint8 button) {
  switch (button) {
    case SDL_BUTTON_LEFT:
      return ImGuiMouseButton_Left;
    case SDL_BUTTON_RIGHT:
      return ImGuiMouseButton_Right;
    case SDL_BUTTON_MIDDLE:
      return ImGuiMouseButton_Middle;
    default:
      return -1;
  }
}

// The system clipboard: without these two functions, Dear ImGui keeps the copied text in its own buffer
// outside Windows, and "Report a problem" copies nothing for other programs.
void set_clipboard(ImGuiContext* /*context*/, const char* text) {
  if (!SDL_SetClipboardText(text)) log_channel("app")->warn("clipboard: {}", SDL_GetError());
}

const char* get_clipboard(ImGuiContext* /*context*/) {
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): the only interface thread
  static std::string held;
  char* text = SDL_GetClipboardText();
  held = text != nullptr ? text : "";
  SDL_free(text);
  return held.c_str();
}

// The keys an input in the interface needs.
ImGuiKey imgui_key(SDL_Keycode key) {
  if (key >= SDLK_A && key <= SDLK_Z)
    return static_cast<ImGuiKey>(ImGuiKey_A + static_cast<int>(key - SDLK_A));
  if (key >= SDLK_0 && key <= SDLK_9)
    return static_cast<ImGuiKey>(ImGuiKey_0 + static_cast<int>(key - SDLK_0));
  switch (key) {
    case SDLK_TAB:
      return ImGuiKey_Tab;
    case SDLK_SPACE:
      return ImGuiKey_Space;
    case SDLK_LEFT:
      return ImGuiKey_LeftArrow;
    case SDLK_RIGHT:
      return ImGuiKey_RightArrow;
    case SDLK_UP:
      return ImGuiKey_UpArrow;
    case SDLK_DOWN:
      return ImGuiKey_DownArrow;
    case SDLK_HOME:
      return ImGuiKey_Home;
    case SDLK_END:
      return ImGuiKey_End;
    case SDLK_DELETE:
      return ImGuiKey_Delete;
    case SDLK_BACKSPACE:
      return ImGuiKey_Backspace;
    case SDLK_RETURN:
      return ImGuiKey_Enter;
    case SDLK_KP_ENTER:
      return ImGuiKey_KeypadEnter;
    case SDLK_ESCAPE:
      return ImGuiKey_Escape;
    default:
      return ImGuiKey_None;
  }
}

}  // namespace

// --- Font search ---

FontSearch FontSearch::start() {
  FontSearch search;
  auto thread = start_thread("fonts", ThreadReport([](const Refusal& refusal) {
                               log_channel("app")->warn("fonts: {}", refusal.detail);
                             }),
                             [found = search.found_.get()](const std::stop_token&, const ThreadReport&) {
                               *found = search_fonts();
                             });
  if (thread) {
    search.thread_ = std::move(*thread);
  } else {
    log_channel("app")->warn("fonts: {}; searched when the interface opens", thread.error().detail);
  }
  return search;
}

std::vector<FontFile> FontSearch::take() {
  if (thread_.joinable()) thread_.join();
  // The thread did not start, or its search threw (the reporter only logs): an empty list would leave the
  // interface without a font, without accents in French. It is redone here.
  if (found_->empty()) *found_ = search_fonts();
  return std::move(*found_);
}

// --- Creation and scale ---

PlayerUi::PlayerUi(SDL_Window* window, std::string title) : window_(window) {
  look_.title = std::move(title);
  set_window_icon(window);
}

PlayerUi::~PlayerUi() {
  if (context_ == nullptr) return;
  logo_.reset();
  previews_.release_texture();
  next_preview_.release_texture();
  home_stills_.close();
  ImGuiIO& io = ImGui::GetIO();
  io.BackendRendererName = nullptr;
  io.BackendPlatformName = nullptr;
  io.BackendFlags = ImGuiBackendFlags_None;
  // The theme outlives the atlas its fonts are in.
  theme::set_strong_font(nullptr);
  theme::set_icon_font(nullptr);
  ImGui::DestroyContext(context_);
}

std::expected<std::unique_ptr<PlayerUi>, Refusal> PlayerUi::create(SDL_Window* window, std::string title,
                                                                   FontSearch& fonts) {
  if (!IMGUI_CHECKVERSION()) return std::unexpected(Refusal{RefusalCode::LibraryUnavailable, "Dear ImGui"});
  auto ui = std::unique_ptr<PlayerUi>(new PlayerUi(window, std::move(title)));
  ui->context_ = ImGui::CreateContext();
  if (ui->context_ == nullptr)
    return std::unexpected(Refusal{RefusalCode::LibraryUnavailable, "ImGui::CreateContext"});
  ImGuiIO& io = ImGui::GetIO();
  io.UserData = &ui->panel_state_;
  io.IniFilename = nullptr;
  io.LogFilename = nullptr;
  io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
  // Otherwise a drag that misses a slider or a box of the settings menu moves the whole menu.
  io.ConfigWindowsMoveFromTitleBarOnly = true;
  io.BackendPlatformName = "kirari_play_sdl3";
  ImGuiPlatformIO& platform = ImGui::GetPlatformIO();
  platform.Platform_SetClipboardTextFn = set_clipboard;
  platform.Platform_GetClipboardTextFn = get_clipboard;
  ImGuiLayer::configure(io);
  ui->fonts_ = fonts.take();
  ui->load_theme_fonts();
  ui->logo_ = std::make_unique<LogoTexture>();
  ui->panel_state_.logo = ui->logo_->texture();
  ui->apply_scale();
  return ui;
}

void PlayerUi::apply_scale() {
  int width = 0;
  int height = 0;
  SDL_GetWindowSizeInPixels(window_, &width, &height);
  const float scale = scale_in_window(interface_scale(window_, running_.ui_scale), width, height);
  const StyledFor wanted{.scale = scale, .theme = running_.theme, .accent = running_.accent};
  if (styled_ == wanted) return;
  styled_ = wanted;
  theme::set_theme(running_.theme, running_.accent);
  ImGuiStyle& style = ImGui::GetStyle();
  style = ImGuiStyle();
  theme::apply_style(style);
  style.ScaleAllSizes(scale);
  style.FontSizeBase = theme_font(running_.theme).size;
  style.FontScaleDpi = scale;
  look_.scale = scale;
  previews_.set_scale(scale);
  next_preview_.set_scale(scale);
}

// --- ImGui frame and keyboard ---

bool PlayerUi::over_ui() const {
  return controls_.drawn() && ImGui::GetIO().WantCaptureMouse;
}

void PlayerUi::follow_font() {
  if (font_family_ == running_.ui_font && font_theme_ == running_.theme) return;
  font_family_ = running_.ui_font;
  font_theme_ = running_.theme;
  // With its textures: ClearFonts alone packs the new glyphs over the pixels of the old ones, whose remains
  // show around every letter.
  ImGui::GetIO().Fonts->Clear();
  load_theme_fonts();
  // Taking the current font away puts back the base size of the last frame, that of the theme before.
  ImGui::GetStyle().FontSizeBase = theme_font(font_theme_).size;
}

void PlayerUi::load_theme_fonts() {
  const ThemeFont theme = theme_font(font_theme_);
  const std::string family = font_family_.empty() ? std::string(theme.system) : font_family_;
  font_file_ = family.empty() ? std::nullopt : family_file(family);
  const LoadedFonts loaded =
      load_fonts(*ImGui::GetIO().Fonts, fonts_, theme, font_file_ ? &*font_file_ : nullptr);
  if (!loaded.chosen) font_file_.reset();
  if (!family.empty())
    log_channel("app")->info("interface: font {} {}", family, loaded.chosen ? "loaded" : "not found");
  panel_state_.bold = loaded.bold;
  theme::set_strong_font(loaded.bold);
  theme::set_icon_font(loaded.icons);
}

void PlayerUi::begin_frame(std::int64_t now_us) {
  follow_font();
  set_reduced_motion(running_.reduce_motion);
  begin_motion_frame();
  console_drawn_ = false;
  ImGuiIO& io = ImGui::GetIO();
  int width = 0;
  int height = 0;
  SDL_GetWindowSizeInPixels(window_, &width, &height);
  io.DisplaySize = {static_cast<float>(std::max(width, 1)), static_cast<float>(std::max(height, 1))};
  io.DisplayFramebufferScale = {1.0F, 1.0F};
  // Capped at 0.1 s: the interface is not recomposed with the bar hidden, and the first frame after 30 s of
  // inactivity would add up the hover and tooltip timers all at once.
  io.DeltaTime = last_frame_us_ > 0
                     ? std::clamp(static_cast<float>(now_us - last_frame_us_) * 1e-6F, 1e-4F, 0.1F)
                     : 1.0F / 60.0F;
  last_frame_us_ = now_us;
  ImGui::NewFrame();
  if (std::exchange(close_popups_, false)) ImGui::ClosePopupToLevel(0, true);
}

void PlayerUi::follow_text_input() {
  const bool wanted = ImGui::GetIO().WantTextInput;
  if (wanted == text_input_) return;
  text_input_ = wanted;
  if (text_input_) {
    SDL_StartTextInput(window_);
  } else {
    SDL_StopTextInput(window_);
  }
}

void PlayerUi::set_keyboard_nav(bool on, bool leaves_fullscreen) {
  keyboard_nav_ = on;
  nav_leaves_fullscreen_ = on && leaves_fullscreen;
  ImGuiIO& io = ImGui::GetIO();
  if (on) {
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
  } else {
    io.ConfigFlags &= ~ImGuiConfigFlags_NavEnableKeyboard;
  }
}

namespace {

// An ImGui list or menu is open.
bool popup_open() {
  return ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
}

// Escape pressed while one is.
bool escapes_popup(const SDL_Event& event) {
  return event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE && popup_open();
}

}  // namespace

bool PlayerUi::handle_key(const SDL_Event& event, std::vector<Input>& actions) {
  if (event.type == SDL_EVENT_KEY_DOWN && skip_key(event, actions)) return true;
  ImGuiIO& io = ImGui::GetIO();
  // Modifiers always reach ImGui (Ctrl + click on a slider opens its input, and a Ctrl released outside input
  // does not stay pressed); keys, only during input.
  const SDL_Keymod mod = event.key.mod;
  io.AddKeyEvent(ImGuiMod_Ctrl, (mod & SDL_KMOD_CTRL) != 0);
  io.AddKeyEvent(ImGuiMod_Shift, (mod & SDL_KMOD_SHIFT) != 0);
  io.AddKeyEvent(ImGuiMod_Alt, (mod & SDL_KMOD_ALT) != 0);
  io.AddKeyEvent(ImGuiMod_Super, (mod & SDL_KMOD_GUI) != 0);
  // Escape on an open list only closes the list. Otherwise the key would go to the player, which would close
  // the whole panel and throw away the settings waiting for "Apply".
  if (escapes_popup(event)) {
    close_popups_ = input_pending_ = true;
    return true;
  }
  if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE && console_drawn_ &&
      console_.is_open()) {
    toggle_console();
    return true;
  }
  const ImGuiKey key = imgui_key(event.key.key);
  // A release always reaches ImGui, whether or not it keeps the key: a field closed by Enter leaves text
  // input before Enter is released, and ImGui, which never saw the release, would repeat Enter into the next
  // field. Likewise Ctrl+Z released Ctrl first.
  if (event.type == SDL_EVENT_KEY_UP && key != ImGuiKey_None) io.AddKeyEvent(key, false);
  // A field that opens has the keyboard a few frames later, long ones on a slow card: neither it nor the
  // player takes the keys struck meanwhile.
  if (controls_.subtitle_link().opening() && popup_open()) return true;
  // Menu open, Ctrl+Z, Ctrl+Y and Ctrl+Shift+Z go to ImGui: settings_panel reads Undo and Redo there.
  const bool history_key = settings_open() && (key == ImGuiKey_Z || key == ImGuiKey_Y);
  if (history_key && event.type == SDL_EVENT_KEY_DOWN && (mod & SDL_KMOD_CTRL) != 0 && !text_input_) {
    io.AddKeyEvent(key, true);
    input_pending_ = true;
    return true;
  }
  // Outside input, the keyboard assistant keeps for itself the keys ImGui knows: "q" does not close the
  // player there. The others (F11) follow the shortcut path.
  if (!text_input_ && (!keyboard_nav_ || key == ImGuiKey_None || window_key(event.key))) return false;
  if (key != ImGuiKey_None && event.type == SDL_EVENT_KEY_DOWN) io.AddKeyEvent(key, true);
  input_pending_ = true;
  return true;
}

// Alt+Enter, never the Enter of a button; Escape in full screen, where it belongs to the window first.
bool PlayerUi::window_key(const SDL_KeyboardEvent& key) const {
  if (key.key == SDLK_RETURN || key.key == SDLK_KP_ENTER) return (key.mod & SDL_KMOD_ALT) != 0;
  return key.key == SDLK_ESCAPE && nav_leaves_fullscreen_ &&
         (SDL_GetWindowFlags(window_) & SDL_WINDOW_FULLSCREEN) != 0;
}

// Like the focused button on a TV: Enter presses "Skip opening" when it is on screen; Escape cancels the
// automatic skip in progress (otherwise, it leaves full screen).
bool PlayerUi::skip_key(const SDL_Event& event, std::vector<Input>& actions) {
  const bool plain = (event.key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_SHIFT | SDL_KMOD_GUI)) == 0;
  if (!plain || event.key.repeat || text_input_ || panel_.is_open()) return false;
  if ((event.key.key == SDLK_RETURN || event.key.key == SDLK_KP_ENTER) && skip_.visible()) {
    actions.emplace_back(SkipCredits{});
    return true;
  }
  if (event.key.key == SDLK_ESCAPE && skip_.cancel()) {
    input_pending_ = true;
    return true;
  }
  return false;
}

// --- Events and clicks on the image ---

void PlayerUi::note_input(const SDL_Event& event, std::int64_t now_us) {
  switch (event.type) {
    case SDL_EVENT_MOUSE_MOTION:
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP:
    case SDL_EVENT_MOUSE_WHEEL:
    case SDL_EVENT_KEY_DOWN:
      break;
    default:
      return;
  }
  controls_.seen(now_us);
  const Uint64 now_ns = SDL_GetTicksNS();
  const Uint64 age_ns =
      event.common.timestamp != 0 && event.common.timestamp < now_ns ? now_ns - event.common.timestamp : 0;
  const std::int64_t at = now_us - static_cast<std::int64_t>(age_ns / 1000U);
  if (input_at_us_ == 0 || at < input_at_us_) input_at_us_ = at;
}

void PlayerUi::ignore_earlier_clicks(std::uint64_t now_ns) {
  clicks_.clear();
  // ImGui spreads two quick clicks over several frames: those it still holds would fall on the bar.
  ImGui::UpdateInputEvents(false);
  clicks_from_ns_ = now_ns;
  clicks_started_ = false;
}

bool PlayerUi::earlier_click(const SDL_Event& press) {
  if (press.common.timestamp < clicks_from_ns_ || (!clicks_started_ && press.button.clicks > 1)) return true;
  clicks_started_ = true;
  return false;
}

// The wheel: scrolling an open menu under the pointer, otherwise the volume; on a screen of its own, only
// scrolling, even beside its cards: nothing there would show the volume change.
void PlayerUi::handle_wheel(const SDL_Event& event, std::int64_t now_us, std::vector<Input>& actions) {
  ImGuiIO& io = ImGui::GetIO();
  controls_.activity(now_us);
  input_pending_ = true;
  if (screen_ || (over_ui() && (panel_.is_open() || console_.is_open() ||
                                ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId)))) {
    // Scrolling a menu, like ImGui's SDL3 backend: SDL counts horizontal as positive to the right, ImGui to
    // the left. A touchpad's "natural" direction is kept as the system gives it, as are the notch fractions
    // of two-finger gestures (smooth scrolling); Shift + wheel scrolls horizontally (ImGui, outside macOS).
    io.AddMouseWheelEvent(-event.wheel.x, event.wheel.y);
    return;
  }
  // Wheel: volume, one step per notch (touchpads send notch fractions).
  wheel_ += event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -event.wheel.y : event.wheel.y;
  while (std::abs(wheel_) >= 1.0F) {
    const float sign = wheel_ > 0.0F ? 1.0F : -1.0F;
    actions.emplace_back(VolumeStep{.delta = sign * kVolumeStep});
    wheel_ -= sign;
  }
}

bool PlayerUi::handle(const SDL_Event& event, std::int64_t now_us, std::vector<Input>& actions) {
  ImGuiIO& io = ImGui::GetIO();
  note_input(event, now_us);
  // SDL's coordinates are in window units; the interface works in pixels.
  const float density = std::max(SDL_GetWindowPixelDensity(window_), 1.0F / 8.0F);
  switch (event.type) {
    case SDL_EVENT_MOUSE_MOTION:
      io.AddMousePosEvent(event.motion.x * density, event.motion.y * density);
      controls_.activity(now_us);
      input_pending_ = true;
      return false;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP: {
      const bool down = event.type == SDL_EVENT_MOUSE_BUTTON_DOWN;
      const int button = mouse_button(event.button.button);
      if (down && earlier_click(event)) return false;
      io.AddMousePosEvent(event.button.x * density, event.button.y * density);
      if (button >= 0) io.AddMouseButtonEvent(button, down);
      controls_.activity(now_us);
      input_pending_ = true;
      // On the image or on the interface? Decided at the ImGui frame that sees this click (frame).
      if (down && (button == ImGuiMouseButton_Left || button == ImGuiMouseButton_Right))
        clicks_.push_back(Click{.button = button, .count = event.button.clicks, .at_us = now_us});
      return false;
    }
    case SDL_EVENT_MOUSE_WHEEL:
      handle_wheel(event, now_us, actions);
      return false;
    case SDL_EVENT_WINDOW_MOUSE_LEAVE:
      io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
      controls_.pointer_left(now_us);
      input_pending_ = true;
      return false;
    case SDL_EVENT_WINDOW_FOCUS_GAINED:
    case SDL_EVENT_WINDOW_FOCUS_LOST:
      io.AddFocusEvent(event.type == SDL_EVENT_WINDOW_FOCUS_GAINED);
      return false;
    case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED:
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
    // Moved to another screen of the same scale but another height: the automatic scale follows the height
    // (auto_ui_scale), and neither event above comes.
    case SDL_EVENT_WINDOW_DISPLAY_CHANGED:
      apply_scale();
      input_pending_ = true;
      return false;
    case SDL_EVENT_TEXT_INPUT:
      if (!text_input_) return false;
      io.AddInputCharactersUTF8(event.text.text);
      input_pending_ = true;
      return true;
    case SDL_EVENT_KEY_DOWN:
    case SDL_EVENT_KEY_UP:
      return handle_key(event, actions);
    default:
      return false;
  }
}

// The clicks the interface does not take go to the image: single click pauses (after the double-click
// interval), double click toggles full screen, right click pauses.
void PlayerUi::route_clicks(std::int64_t now_us, std::vector<Input>& actions) {
  const bool captured = ImGui::GetIO().WantCaptureMouse;
  for (const Click& click : clicks_) {
    if (captured) continue;
    if (click.button == ImGuiMouseButton_Right) {
      // The second right click of a double click is not a second toggle.
      if (click.at_us - last_right_click_us_ >= kDoubleClickUs)
        actions.emplace_back(Command{cmd::TogglePause{}});
      last_right_click_us_ = click.at_us;
    } else if (const auto what = Controls::click(click.count)) {
      if (*what == Controls::VideoClick::Fullscreen) {
        pending_pause_us_ = 0;  // the first click paused nothing
        actions.emplace_back(ToggleFullscreen{});
      } else {
        pending_pause_us_ = click.at_us + kDoubleClickUs;
      }
    }
  }
  clicks_.clear();
  if (pending_pause_us_ != 0 && now_us >= pending_pause_us_) {
    pending_pause_us_ = 0;
    actions.emplace_back(Command{cmd::TogglePause{}});
  }
}

// --- Interface frames ---

namespace {

// "This video: opening 1:32–3:02, ending 21:02–22:32." from the Opening and Ending chapters.
std::string themes_note(std::span<const ChapterMark> chapters, std::int64_t duration_us) {
  std::string opening;
  std::string ending;
  for (std::size_t k = 0; k < chapters.size(); ++k) {
    const ChapterKind kind = chapter_kind(chapters, k);
    if (kind != ChapterKind::Opening && kind != ChapterKind::Ending) continue;
    const std::int64_t end = k + 1 < chapters.size() ? chapters[k + 1].start_us : duration_us;
    std::string& text = kind == ChapterKind::Opening ? opening : ending;
    if (text.empty())
      text = format_clock(chapters[k].start_us, duration_us) + "–" + format_clock(end, duration_us);
  }
  if (opening.empty() && ending.empty()) return {};
  if (ending.empty()) return i18n::tr_format("This video: opening {}.", opening);
  if (opening.empty()) return i18n::tr_format("This video: ending {}.", ending);
  return i18n::tr_format("This video: opening {}, ending {}.", opening, ending);
}

// What is added to a whole frame once it is laid out, then its draw lists.
void end_frame(std::int64_t now_us) {
  spread_hover_ink(now_us);
  back_windows();
  ImGui::Render();
}

}  // namespace

bool PlayerUi::redraw_asked(std::int64_t now_us) const {
  const bool tooltip_due = hover_waiting_ && now_us - last_input_us_ < kTooltipWindowUs;
  // The panel just cleared: one frame without it, otherwise its last fade frame stays on screen while paused.
  const bool panel_gone = panel_drawn_ && !panel_.wants_draw();
  // motion_noted: a spring or a hover still moving at the previous frame. Without it, the loop did come back
  // within kUiFrameUs but did not recompose: the gesture only moved on with mouse motion or video frames, in
  // jerks, and the next time step caught up all at once (stutters, bounces).
  return input_pending_ || settle_ > 0 || tooltip_due || pending_pause_us_ != 0 || panel_.animating() ||
         panel_gone || motion_noted();
}

// What asks for frames of its own, bar hidden or not. The card: only while it slides and once more to settle
// or clear it, at most every kUiFrameUs; still, it is drawn with whatever else recomposes, and an input on it
// recomposes like any other. The console: when it opens, and as lines come.
bool PlayerUi::overlay_due(std::int64_t now_us) const {
  const std::int64_t since = now_us - last_frame_us_;
  if (lists_ && series_card_.due(now_us) && since >= kUiFrameUs) return true;
  return console_.due() && since >= kBusyFrameUs;
}

void PlayerUi::hide_cursor(bool hide) {
  hide = hide && !console_.is_open();
  if (hide == cursor_hidden_) return;
  if (hide) {
    SDL_HideCursor();
  } else {
    SDL_ShowCursor();
  }
  cursor_hidden_ = hide;
}

UiFrame PlayerUi::frame(std::int64_t now_us, const ControlsView& view, std::vector<Input>& actions) {
  home_stills_.close();
  hide_cursor(controls_.cursor_hidden(now_us, view.paused));
  take_folder_answer(actions);
  // ImGui places some elements (tabs, a window opening) one frame after receiving them: after an input, two
  // more frames, even when paused with no other event.
  if (panel_.busy() && now_us - last_busy_frame_us_ >= kBusyFrameUs) {
    last_busy_frame_us_ = now_us;
    input_pending_ = true;
  }
  if (running_.seek_previews && previews_.take_fresh()) input_pending_ = true;  // a thumbnail arrived
  if (next_preview_.take_fresh()) input_pending_ = true;
  const SkipChoice skip_choice{.button = running_.skip_button,
                               .automatic = running_.auto_skip,
                               .delay_s = running_.auto_skip_delay_s,
                               .next_card = next_card_due(view, look_.next_episode),
                               .card_closed = controls_.next_dismissed(look_.next_episode),
                               .menu_open = panel_.is_open()};
  const bool offer_due =
      skip_.follow(now_us, view, skip_choice, controls_.shown(now_us, view.paused), actions);
  const bool card_shown =
      lists_ && series_card_.follow(now_us, lists_->question(), panel_.is_open() || look_.keep_visible);
  if (input_pending_) last_input_us_ = now_us;
  panel_.set_playing(true);
  if (!offer_due && !overlay_due(now_us) && !controls_.needs_frame(now_us, view, redraw_asked(now_us)))
    return UiFrame{.draw = draw_,
                   .changed = false,
                   .serial = serial_,
                   .bottom = bottom_,
                   .top = top_,
                   .scale = look_.scale};
  settle_ = input_pending_ ? kSettleFrames : std::max(settle_ - 1, 0);
  input_pending_ = false;
  screen_ = false;
  choices_.preparing = false;

  begin_frame(now_us);
  route_clicks(now_us, actions);
  look_.remaining_time = running_.remaining_time;
  look_.next_starts = running_.autoplay_next && next_goes_on_;
  look_.skip_visible = skip_.visible();
  look_.skip_offer = skip_.offer();
  look_.skip_countdown = skip_.countdown();
  look_.skips_in_us = skip_.skips_in_us();
  look_.previews = running_.seek_previews && previews_.usable() ? &previews_ : nullptr;
  look_.next_image = next_preview_.tile();
  look_.settings = &running_;
  look_.choices = &choices_;
  look_.logo = logo_->texture();
  ControlsView shown = view;
  shown.toast_slot = panel_.toast_slot();
  shown.chain_note = choices_.stage_note;
  look_.covered = panel_.is_open() && theme::look().place != theme::Place::Side &&
                  theme::look().place != theme::Place::Edge;
  look_.console = console_.is_open();
  look_.bar_right = panel_.beside_sheet(look_.scale);
  bool drawn = draw_controls(controls_, shown, look_, now_us, actions);
  if (card_shown) drawn = draw_series_card(now_us) || drawn;
  panel_drawn_ = panel_.wants_draw();
  if (panel_drawn_) {
    draw_panel_over_video(now_us, view, actions);
    drawn = true;
  }
  drawn |=
      draw_console({controls_side(look_.scale), controls_height(ImGui::GetIO().DisplaySize, look_.scale)});
  hover_waiting_ = ImGui::IsAnyItemHovered();
  end_frame(now_us);
  ++serial_;
  controls_.framed(now_us, view, drawn);
  series_card_.composed(now_us);
  follow_text_input();
  draw_ = drawn ? ImGui::GetDrawData() : nullptr;
  const float bar = look_.covered ? 0.0F : controls_.opacity(now_us, view.paused);
  bottom_ = std::max(bar_reserve(controls_height(ImGui::GetIO().DisplaySize, look_.scale), bar),
                     bar_reserve(controls_.toast_reserve(), controls_.toast_opacity(now_us)));
  top_ = bar_reserve(title_height(look_.scale), bar);
  return UiFrame{.draw = draw_,
                 .changed = true,
                 .serial = serial_,
                 .bottom = bottom_,
                 .top = top_,
                 .scale = look_.scale,
                 .input_at_us = std::exchange(input_at_us_, 0)};
}

void PlayerUi::take_folder_answer(std::vector<Input>& actions) {
  if (auto settings = panel_.folder_answer(running_))
    actions.emplace_back(ApplySettings{.settings = std::move(*settings)});
}

void PlayerUi::draw_panel_over_video(std::int64_t now_us, const ControlsView& view,
                                     std::vector<Input>& actions) {
  refresh_choices(now_us);
  choices_.themes_note = themes_note(view.chapters, view.duration_us);
  choices_.subtitle_file = look_.tracks.subtitle_file;
  choices_.subtitle_in_video =
      look_.tracks.subtitle_selected.value_or(kExternalSubtitleBase) < kExternalSubtitleBase;
  const auto subtitles =
      std::ranges::find(look_.tracks.subtitles, look_.tracks.subtitle_selected,
                        [](const TrackEntry& entry) { return std::optional(entry.index); });
  choices_.subtitle_styled = subtitles != look_.tracks.subtitles.end() && subtitles->styled;
  const SettingsPanel::Result result =
      panel_.draw(running_, choices_, look_.scale, actions, PanelBackdrop::Video);
  if (result.live) actions.emplace_back(ApplySettings{.settings = *result.live});
  if (result.reopen) actions.emplace_back(ApplySettings{.settings = *result.reopen, .reopen = true});
  if (result.restart) actions.emplace_back(RestartPlayer{.settings = *result.restart});
  look_.keep_visible = panel_.is_open();  // closed by its cross
}

bool PlayerUi::draw_console(ImVec2 bar) {
  if (!console_.is_open()) return false;
  console_.draw(look_.scale, bar);
  console_drawn_ = true;
  return true;
}

bool PlayerUi::draw_series_card(std::int64_t now_us) {
  const float s = look_.scale;
  // Always below the title's place: it does not jump when the bar appears.
  const float top = title_height(s) + 12.0F * s;
  bool hovered = false;
  if (auto answer = series_card_.draw(now_us, 12.0F * s, top, s, hovered))
    lists_->answer(answer->folder, answer->chosen);
  if (hovered) controls_.activity(now_us);
  return true;
}

const ImDrawData* PlayerUi::preparation(std::int64_t now_us, const PrepareView& view,
                                        std::vector<Input>* actions) {
  off_playback();
  screen_ = true;  // the menu opened from the preparation screen scrolls with the wheel
  begin_frame(now_us);
  clicks_.clear();
  draw_preparation(view, look_, now_us);
  if (actions != nullptr) take_folder_answer(*actions);
  if (actions != nullptr && panel_.wants_draw()) {
    refresh_choices(now_us);
    choices_.preparing = true;
    const SettingsPanel::Result result =
        panel_.draw(running_, choices_, look_.scale, *actions, PanelBackdrop::Screen);
    if (result.live) actions->emplace_back(ApplySettings{.settings = *result.live});
    if (result.reopen) actions->emplace_back(ApplySettings{.settings = *result.reopen, .reopen = true});
    if (result.restart) actions->emplace_back(RestartPlayer{.settings = *result.restart});
  }
  static_cast<void>(draw_console());
  end_frame(now_us);
  follow_text_input();  // a menu field open during preparation receives the letters, not the
                        // shortcuts
  draw_ = nullptr;      // the playback bar recomposes on its first pass
  controls_.framed(now_us, ControlsView{}, false);
  return ImGui::GetDrawData();
}

const ImDrawData* PlayerUi::welcome(std::int64_t now_us, FirstRunView& view) {
  off_playback();
  screen_ = true;  // the wheel scrolls the language list or the screen frame, not the volume
  begin_frame(now_us);
  clicks_.clear();
  draw_wizard(view, look_.scale, logo_->texture());
  end_frame(now_us);
  draw_ = nullptr;
  controls_.framed(now_us, ControlsView{}, false);
  return ImGui::GetDrawData();
}

const ImDrawData* PlayerUi::calibration(std::int64_t now_us, CalibrationView& view) {
  off_playback();
  screen_ = true;  // Tab and Enter go through its buttons, the wheel does not change the volume
  begin_frame(now_us);
  clicks_.clear();
  draw_calibration(view, look_.scale);
  end_frame(now_us);
  draw_ = nullptr;
  controls_.framed(now_us, ControlsView{}, false);
  return ImGui::GetDrawData();
}

const ImDrawData* PlayerUi::dialog(std::int64_t now_us, const std::function<void(float scale)>& draw) {
  off_playback();
  screen_ = true;  // a dialog taller than the window scrolls with the wheel
  begin_frame(now_us);
  clicks_.clear();
  draw(look_.scale);
  end_frame(now_us);
  draw_ = nullptr;
  controls_.framed(now_us, ControlsView{}, false);
  return ImGui::GetDrawData();
}

void PlayerUi::off_playback() {
  if (cursor_hidden_) {  // back from a playback where the mouse had been hidden: these screens have buttons
    SDL_ShowCursor();
    cursor_hidden_ = false;
  }
  // A drag on the bar released while it was not drawn (N pressed during the drag): its release was never
  // seen, the bar would stay up.
  controls_.cancel_drag();
}

const ImDrawData* PlayerUi::home(std::int64_t now_us, HomeView& view, std::vector<Input>& actions) {
  off_playback();
  screen_ = true;
  file_.clear();  // the playback is over: the same video chosen here starts anew
  panel_.set_playing(false);
  choices_.preparing = false;
  pending_pause_us_ = 0;
  input_pending_ = false;
  begin_frame(now_us);
  clicks_.clear();
  home::draw_home_page(view, home_stills_, look_.scale, panel_.span(), logo_->texture());
  take_folder_answer(actions);
  if (panel_.wants_draw()) {
    refresh_choices(now_us);
    const SettingsPanel::Result result =
        panel_.draw(running_, choices_, look_.scale, actions, PanelBackdrop::Screen);
    if (result.live) actions.emplace_back(ApplySettings{.settings = *result.live});
    if (result.reopen) actions.emplace_back(ApplySettings{.settings = *result.reopen, .reopen = true});
    if (result.restart) actions.emplace_back(RestartPlayer{.settings = *result.restart});
  }
  static_cast<void>(draw_console());
  view.behind = view.behind || popup_open() || console_.is_open();
  draw_message(controls_, look_.scale, now_us, panel_.toast_slot());
  end_frame(now_us);
  follow_text_input();
  draw_ = nullptr;  // the playback bar recomposes on its first pass
  controls_.framed(now_us, ControlsView{}, false);
  return ImGui::GetDrawData();
}

// --- Settings, tracks and title ---

void PlayerUi::set_settings(const PlaySettings& running, SettingsChoices choices, bool refresh_host) {
  const bool rescale = restyle(running, running_);
  running_ = running;
  if (rescale) apply_scale();
  refresh_host_ = refresh_host;
  choices_ = std::move(choices);
  input_pending_ = true;
}

void PlayerUi::set_black_status(std::string status) {
  if (choices_.black_status == status) return;
  choices_.black_status = std::move(status);
  input_pending_ = true;
}

void PlayerUi::set_screen(const MenuScreen& screen) {
  fill_screen_choices(choices_, screen);
  input_pending_ = true;
}

std::optional<CalibratedChain> PlayerUi::followed_profile(const PlaySettings& settings) const {
  return auto_follows(choices_, settings);
}

void PlayerUi::set_display_output(bool hdr_output, int auto_peak) {
  if (choices_.hdr_output == hdr_output && choices_.auto_peak == auto_peak) return;
  choices_.hdr_output = hdr_output;
  choices_.auto_peak = auto_peak;
  input_pending_ = true;
}

void PlayerUi::preparing(const PlaySettings& settings) {
  const bool rescale = restyle(settings, running_);
  running_ = settings;
  if (rescale) apply_scale();
  choices_.opened.reset();
  choices_.rife_loaded = false;
  choices_.no_video = false;  // a video is being prepared: whatever reloads it waits for "Apply"
}

void PlayerUi::set_running(const PlaySettings& running) {
  // On the home screen too, where nothing follows a video.
  if (lists_) lists_->keep_to(running.anilist_list, running.mal_list);
  const bool rescale = restyle(running, running_);
  running_ = running;
  if (rescale) apply_scale();
  input_pending_ = true;
}

void PlayerUi::refresh_choices(std::int64_t now_us) {
  choices_.lists = lists_;
  if (!refresh_host_ || (!refresh_pending_ && now_us - refreshed_us_ < kChoicesRefreshUs)) return;
  if (refresh_pending_ && choices_.refresh_motion_models) choices_.refresh_motion_models(choices_, running_);
  refresh_host_choices(choices_);
  refreshed_us_ = now_us;
  refresh_pending_ = false;
}

void PlayerUi::toggle_settings() {
  if (panel_.is_open()) {
    panel_.close();
  } else {
    panel_.open(running_);
    refresh_pending_ = true;  // an audio output plugged in since the video opened shows up there
  }
  look_.keep_visible = panel_.is_open();
  // Opened from the keyboard, bar hidden: otherwise no frame is drawn before the mouse moves, and the menu
  // does not appear.
  controls_.set_held(look_.keep_visible);
  input_pending_ = true;
}

void PlayerUi::toggle_console() {
  console_.toggle();
  input_pending_ = true;
}

namespace {

Page page_of(SettingsSpot spot) {
  switch (spot) {
    case SettingsSpot::Subtitles:
      return Page::Subtitles;
    case SettingsSpot::Upscaling:
      return Page::Upscaling;
    case SettingsSpot::Interpolation:
      return Page::Interpolation;
    case SettingsSpot::Image:
      return Page::Image;
    case SettingsSpot::Audio:
      return Page::Audio;
    case SettingsSpot::Anywhere:
    case SettingsSpot::Video:
      break;
  }
  return Page::VideoGeneral;
}

}  // namespace

void PlayerUi::toggle_settings(const ToggleSettings& asked) {
  if (asked.at == SettingsSpot::Anywhere) {
    toggle_settings();
    return;
  }
  open_settings();
  panel_.show(page_of(asked.at));
  input_pending_ = true;
}

void PlayerUi::open_settings() {
  if (!panel_.is_open()) toggle_settings();
}

void PlayerUi::open_beside_home() {
  if (running_.theme != UiTheme::Classic) return;  // a page over the whole window: nothing beside it
  // At start-up the window may still be on its way to the size asked for its scale.
  SDL_SyncWindow(window_);
  int width = 0;
  if (!SDL_GetWindowSizeInPixels(window_, &width, nullptr)) return;
  if (static_cast<float>(width) >= kHomeBesideMenu * look_.scale) open_settings();
}

void PlayerUi::set_title(std::string title) {
  look_.title = std::move(title);
  input_pending_ = true;
}

void PlayerUi::set_episodes(std::string previous, std::string next, bool goes_on) {
  look_.previous_episode = std::move(previous);
  look_.next_episode = std::move(next);
  next_goes_on_ = goes_on;
  input_pending_ = true;
}

void PlayerUi::close_settings() {
  panel_.close();
  look_.keep_visible = false;
  controls_.set_held(false);
  input_pending_ = true;
}

void PlayerUi::set_tracks(TrackMenu tracks) {
  look_.tracks = std::move(tracks);
  input_pending_ = true;
}

void PlayerUi::release(PlaceboScreen& screen) {
  screen.release_ui(ImGui::GetPlatformIO());
  draw_ = nullptr;
}

}  // namespace kirari::app::play
