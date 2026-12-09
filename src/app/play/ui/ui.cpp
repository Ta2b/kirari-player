// L'interface du lecteur (ui.h) : thème, événements SDL vers ImGui, clics sur l'image, et les images de
// la lecture, de la préparation, de l'assistant et de l'accueil.
#include "app/play/ui/ui.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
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

#include "app/play/screen/placebo_imgui.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/ui/hover_ink.h"
#include "app/play/ui/menu/host_choices.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/ui_fonts.h"
#include "app/play/ui/ui_scale.h"
#include "core/log.h"
#include "core/thread.h"

namespace kirari::app::play {

// --- Thème et traduction des événements ---

namespace {

// Une tâche du panneau (l'optimisation) fait avancer sa barre : une image tous les 100 ms, même en pause.
constexpr std::int64_t kBusyFrameUs = 100'000;

// Thème sombre, contrasté et saturé : la palette de theme.h.
void apply_theme(ImGuiStyle& style) {
  ImGui::StyleColorsDark(&style);
  style.WindowRounding = 12.0F;
  // Un réglage grisé doit se lire grisé d'un coup d'œil, texte compris : 0,6 (le défaut) le laissait presque
  // aussi clair qu'un réglage actif sur le fond marine.
  style.DisabledAlpha = 0.4F;
  style.PopupRounding = 10.0F;
  style.ChildRounding = 8.0F;
  style.FrameRounding = 6.0F;
  style.GrabRounding = 6.0F;
  style.TabRounding = 6.0F;
  style.ScrollbarRounding = 8.0F;
  style.WindowBorderSize = 0.0F;
  style.PopupBorderSize = 1.0F;
  style.WindowPadding = {14.0F, 12.0F};
  style.FramePadding = {10.0F, 6.0F};
  style.ItemSpacing = {10.0F, 8.0F};
  style.ItemInnerSpacing = {8.0F, 6.0F};
  const ImVec4 accent = theme::accent();
  const ImVec4 deep = theme::accent_deep();
  const auto with = [](ImVec4 c, float a) { return ImVec4(c.x, c.y, c.z, a); };
  // Des fonds opaques en paliers (theme.h) ; l'accent plein, pas un voile, sur ce qui est choisi.
  ImVec4* colors = style.Colors;
  colors[ImGuiCol_Text] = theme::kText;
  colors[ImGuiCol_TextDisabled] = theme::kTextDisabled;
  colors[ImGuiCol_WindowBg] = theme::kWindow;
  colors[ImGuiCol_ChildBg] = with(theme::kWindow, 0.0F);
  colors[ImGuiCol_PopupBg] = theme::kPopup;
  colors[ImGuiCol_Border] = theme::kLine;
  colors[ImGuiCol_FrameBg] = theme::kRaised;
  colors[ImGuiCol_FrameBgHovered] = theme::mix(theme::kRaisedHover, accent, 0.14F);
  colors[ImGuiCol_FrameBgActive] = theme::kRaisedActive;
  colors[ImGuiCol_Button] = theme::kRaised;
  colors[ImGuiCol_ButtonHovered] = theme::mix(theme::kRaisedHover, accent, 0.14F);
  colors[ImGuiCol_ButtonActive] = deep;
  colors[ImGuiCol_Header] = deep;
  colors[ImGuiCol_HeaderHovered] = theme::mix(deep, accent, 0.25F);
  colors[ImGuiCol_HeaderActive] = theme::mix(deep, accent, 0.45F);
  colors[ImGuiCol_CheckMark] = accent;
  colors[ImGuiCol_SliderGrab] = accent;
  colors[ImGuiCol_SliderGrabActive] = theme::accent_active();
  colors[ImGuiCol_Separator] = theme::kLine;
  colors[ImGuiCol_SeparatorHovered] = accent;
  colors[ImGuiCol_SeparatorActive] = theme::accent_active();
  colors[ImGuiCol_Tab] = theme::kRaised;
  colors[ImGuiCol_TabHovered] = theme::mix(deep, accent, 0.25F);
  colors[ImGuiCol_TabSelected] = deep;
  colors[ImGuiCol_TabSelectedOverline] = with(accent, 0.0F);  // le trait sous l'onglet le remplace
  colors[ImGuiCol_TabDimmed] = theme::kRaised;
  colors[ImGuiCol_TabDimmedSelected] = deep;
  colors[ImGuiCol_TitleBg] = colors[ImGuiCol_WindowBg];
  colors[ImGuiCol_TitleBgActive] = colors[ImGuiCol_WindowBg];
  colors[ImGuiCol_ScrollbarBg] = with(theme::kWindow, 0.0F);
  colors[ImGuiCol_ScrollbarGrab] = theme::kRaisedHover;
  colors[ImGuiCol_ScrollbarGrabHovered] = theme::kRaisedActive;
  colors[ImGuiCol_ScrollbarGrabActive] = deep;
  colors[ImGuiCol_ResizeGrip] = with(accent, 0.25F);
  colors[ImGuiCol_ResizeGripHovered] = with(accent, 0.6F);
  colors[ImGuiCol_ResizeGripActive] = accent;
  colors[ImGuiCol_TextSelectedBg] = with(deep, 0.85F);
  colors[ImGuiCol_NavCursor] = accent;
  mark_hover_colors(style);
}

// La taille ou l'accent changé : le style ImGui est à refaire (apply_scale).
bool restyle(const PlaySettings& wanted, const PlaySettings& shown) {
  return wanted.ui_scale != shown.ui_scale || wanted.accent != shown.accent;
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

// Le presse-papiers du système (A24-03) : sans ces deux fonctions, Dear ImGui garde le texte copié dans un
// tampon à lui hors Windows, et « Signaler un problème » ne copie rien pour les autres programmes.
void set_clipboard(ImGuiContext* /*context*/, const char* text) {
  if (!SDL_SetClipboardText(text)) log_channel("app")->warn("presse-papiers : {}", SDL_GetError());
}

const char* get_clipboard(ImGuiContext* /*context*/) {
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables) : le seul thread de l'interface
  static std::string held;
  char* text = SDL_GetClipboardText();
  held = text != nullptr ? text : "";
  SDL_free(text);
  return held.c_str();
}

// Les touches dont une saisie dans l'interface a besoin.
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

// --- Recherche des polices ---

FontSearch FontSearch::start() {
  FontSearch search;
  auto thread = start_thread("polices", ThreadReport([](const Refusal& refusal) {
                               log_channel("app")->warn("polices : {}", refusal.detail);
                             }),
                             [found = search.found_.get()](const std::stop_token&, const ThreadReport&) {
                               *found = search_fonts();
                             });
  if (thread) {
    search.thread_ = std::move(*thread);
  } else {
    log_channel("app")->warn("polices : {} ; cherchées à l'ouverture de l'interface", thread.error().detail);
  }
  return search;
}

std::vector<FontFile> FontSearch::take() {
  if (thread_.joinable()) thread_.join();
  // Le fil n'a pas démarré, ou sa recherche a levé (le rapporteur journalise seulement) : une liste vide
  // laisserait l'interface sans police, sans accents en français (B30-08). On la refait ici.
  if (found_->empty()) *found_ = search_fonts();
  return std::move(*found_);
}

// --- Création et échelle ---

PlayerUi::PlayerUi(SDL_Window* window, std::string title) : window_(window) {
  look_.title = std::move(title);
  set_window_icon(window);
}

PlayerUi::~PlayerUi() {
  if (context_ == nullptr) return;
  logo_.reset();
  previews_.release_texture();
  next_preview_.release_texture();
  ImGuiIO& io = ImGui::GetIO();
  io.BackendRendererName = nullptr;
  io.BackendPlatformName = nullptr;
  io.BackendFlags = ImGuiBackendFlags_None;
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
  io.BackendPlatformName = "kirari_play_sdl3";
  ImGuiPlatformIO& platform = ImGui::GetPlatformIO();
  platform.Platform_SetClipboardTextFn = set_clipboard;
  platform.Platform_GetClipboardTextFn = get_clipboard;
  ImGuiLayer::configure(io);
  ui->fonts_ = fonts.take();
  load_fonts(*io.Fonts, ui->fonts_, ui->panel_state_.bold);
  ui->logo_ = std::make_unique<LogoTexture>();
  ui->apply_scale();
  return ui;
}

void PlayerUi::apply_scale() {
  int display_height = 0;
  if (const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(window_)))
    display_height = static_cast<int>(static_cast<float>(mode->h) * std::max(mode->pixel_density, 1.0F));
#if defined(_WIN32) || defined(__APPLE__)
  constexpr bool kTrustSystem = true;  // l'échelle que le système recommande pour l'écran
#else
  constexpr bool kTrustSystem = false;
#endif
  const float scale =
      ui_scale(running_.ui_scale, SDL_GetWindowDisplayScale(window_), display_height, kTrustSystem);
  if (scale == look_.scale && applied_ui_scale_ && applied_accent_ == running_.accent) return;
  applied_ui_scale_ = true;
  applied_accent_ = running_.accent;
  theme::set_accent(running_.accent);
  ImGuiStyle& style = ImGui::GetStyle();
  style = ImGuiStyle();
  apply_theme(style);
  style.ScaleAllSizes(scale);
  style.FontSizeBase = kUiFontSize;
  style.FontScaleDpi = scale;
  look_.scale = scale;
}

// --- Cadre ImGui et clavier ---

bool PlayerUi::over_ui() const {
  return (controls_.drawn() || home_ || wizard_) && ImGui::GetIO().WantCaptureMouse;
}

void PlayerUi::begin_frame(std::int64_t now_us) {
  set_reduced_motion(running_.reduce_motion);
  begin_motion_frame();
  ImGuiIO& io = ImGui::GetIO();
  int width = 0;
  int height = 0;
  SDL_GetWindowSizeInPixels(window_, &width, &height);
  io.DisplaySize = {static_cast<float>(std::max(width, 1)), static_cast<float>(std::max(height, 1))};
  io.DisplayFramebufferScale = {1.0F, 1.0F};
  // Plafonné à 0,1 s (B24-04) : l'interface ne se recompose pas barre cachée, et la première image après
  // 30 s d'inactivité additionnerait d'un coup les minuteries de survol et d'infobulle.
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

void PlayerUi::set_keyboard_nav(bool on) {
  keyboard_nav_ = on;
  ImGuiIO& io = ImGui::GetIO();
  if (on) {
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
  } else {
    io.ConfigFlags &= ~ImGuiConfigFlags_NavEnableKeyboard;
  }
}

namespace {

// Échap appuyée alors qu'une liste ou un menu d'ImGui est ouvert.
bool escapes_popup(const SDL_Event& event) {
  return event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE &&
         ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
}

}  // namespace

bool PlayerUi::handle_key(const SDL_Event& event, std::vector<Input>& actions) {
  if (event.type == SDL_EVENT_KEY_DOWN && skip_key(event, actions)) return true;
  ImGuiIO& io = ImGui::GetIO();
  // Les modificateurs arrivent toujours à ImGui (Ctrl + clic sur un curseur ouvre sa saisie,
  // et un Ctrl relâché hors saisie ne reste pas enfoncé) ; les touches, seulement en saisie.
  const SDL_Keymod mod = event.key.mod;
  io.AddKeyEvent(ImGuiMod_Ctrl, (mod & SDL_KMOD_CTRL) != 0);
  io.AddKeyEvent(ImGuiMod_Shift, (mod & SDL_KMOD_SHIFT) != 0);
  io.AddKeyEvent(ImGuiMod_Alt, (mod & SDL_KMOD_ALT) != 0);
  io.AddKeyEvent(ImGuiMod_Super, (mod & SDL_KMOD_GUI) != 0);
  // A24-14 : Échap sur une liste ouverte ne ferme que la liste. Sinon la touche partirait au lecteur, qui
  // fermerait tout le panneau et jetterait les réglages en attente d'« Appliquer ».
  if (escapes_popup(event)) {
    close_popups_ = input_pending_ = true;
    return true;
  }
  const ImGuiKey key = imgui_key(event.key.key);
  // Menu ouvert, Ctrl+Z, Ctrl+Y et Ctrl+Maj+Z vont à ImGui : settings_panel y lit Annuler et Rétablir. Le
  // relâché passe toujours, pour qu'aucune touche ne reste enfoncée si Ctrl est lâché avant.
  const bool history_key = settings_open() && (key == ImGuiKey_Z || key == ImGuiKey_Y);
  if (history_key && event.type == SDL_EVENT_KEY_UP) io.AddKeyEvent(key, false);
  if (history_key && event.type == SDL_EVENT_KEY_DOWN && (mod & SDL_KMOD_CTRL) != 0 && !text_input_) {
    io.AddKeyEvent(key, true);
    input_pending_ = true;
    return true;
  }
  // Hors saisie, l'assistant au clavier (A25-14) garde pour lui les touches qu'ImGui connaît : « q » n'y
  // ferme pas le lecteur. Les autres (F11) suivent le chemin des raccourcis.
  if (!text_input_ && (!keyboard_nav_ || key == ImGuiKey_None)) return false;
  if (key != ImGuiKey_None) io.AddKeyEvent(key, event.type == SDL_EVENT_KEY_DOWN);
  input_pending_ = true;
  return true;
}

// Comme le bouton qui a le focus sur une télé : Entrée presse « Skip opening » quand il est à l'écran ; Échap
// annule le passage automatique en cours (sinon, elle quitte le plein écran).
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

// --- Événements et clics sur l'image ---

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
  const Uint64 now_ns = SDL_GetTicksNS();
  const Uint64 age_ns =
      event.common.timestamp != 0 && event.common.timestamp < now_ns ? now_ns - event.common.timestamp : 0;
  const std::int64_t at = now_us - static_cast<std::int64_t>(age_ns / 1000U);
  if (input_at_us_ == 0 || at < input_at_us_) input_at_us_ = at;
}

// La molette : le défilement d'un menu ouvert sous le pointeur, sinon le volume.
void PlayerUi::handle_wheel(const SDL_Event& event, std::int64_t now_us, std::vector<Input>& actions) {
  ImGuiIO& io = ImGui::GetIO();
  controls_.activity(now_us);
  input_pending_ = true;
  if (over_ui() &&
      (panel_.is_open() || wizard_ || home_ || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId))) {
    // Défilement d'un menu, comme le backend SDL3 d'ImGui : SDL compte l'horizontal positif vers la
    // droite, ImGui vers la gauche. Le sens « naturel » d'un pavé tactile est gardé tel que le système le
    // donne, les fractions de cran des gestes à deux doigts aussi (défilement doux) ; Maj + molette
    // défile à l'horizontale (ImGui, hors macOS).
    io.AddMouseWheelEvent(-event.wheel.x, event.wheel.y);
    return;
  }
  // Molette : volume, un pas par cran (les pavés tactiles envoient des fractions de cran).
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
  // Les coordonnées de SDL sont en unités de fenêtre ; l'interface travaille en pixels.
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
      io.AddMousePosEvent(event.button.x * density, event.button.y * density);
      if (button >= 0) io.AddMouseButtonEvent(button, down);
      controls_.activity(now_us);
      input_pending_ = true;
      // Sur l'image ou sur l'interface ? Décidé à l'image ImGui qui voit ce clic (frame).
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

// Les clics que l'interface ne prend pas vont à l'image : simple clic pause (après l'intervalle de double
// clic), double clic plein écran, clic droit pause.
void PlayerUi::route_clicks(std::int64_t now_us, std::vector<Input>& actions) {
  const bool captured = ImGui::GetIO().WantCaptureMouse;
  for (const Click& click : clicks_) {
    if (captured) continue;
    if (click.button == ImGuiMouseButton_Right) {
      // Le second clic droit d'un double clic n'est pas une seconde bascule.
      if (click.at_us - last_right_click_us_ >= kDoubleClickUs)
        actions.emplace_back(Command{cmd::TogglePause{}});
      last_right_click_us_ = click.at_us;
    } else if (const auto what = Controls::click(click.count)) {
      if (*what == Controls::VideoClick::Fullscreen) {
        pending_pause_us_ = 0;  // le premier clic n'a rien mis en pause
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

// --- Images de l'interface ---

namespace {

// « This video: opening 1:32–3:02, ending 21:02–22:32. » d'après les chapitres Opening et Ending.
std::string themes_note(std::span<const ChapterMark> chapters, std::int64_t duration_us) {
  std::string opening;
  std::string ending;
  for (std::size_t k = 0; k < chapters.size(); ++k) {
    const ChapterKind kind = chapter_kind(chapters[k]);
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

}  // namespace

bool PlayerUi::redraw_asked(std::int64_t now_us) const {
  const bool tooltip_due = hover_waiting_ && now_us - last_input_us_ < kTooltipWindowUs;
  // Le panneau tout juste effacé : une image sans lui, sinon sa dernière image du fondu reste à l'écran en
  // pause.
  const bool panel_gone = panel_drawn_ && !panel_.wants_draw();
  // motion_noted : un ressort ou un survol encore en route à l'image d'avant. Sans lui, la boucle revenait
  // bien dans kUiFrameUs mais ne recomposait pas : le geste n'avançait qu'aux mouvements de la souris ou aux
  // images de la vidéo, par à-coups, et la pas de temps suivant rattrapait d'un coup (saccades, rebonds).
  return input_pending_ || settle_ > 0 || tooltip_due || pending_pause_us_ != 0 || panel_.animating() ||
         panel_gone || motion_noted();
}

UiFrame PlayerUi::frame(std::int64_t now_us, const ControlsView& view, std::vector<Input>& actions) {
  const bool hide_cursor = controls_.cursor_hidden(now_us, view.paused);
  if (hide_cursor != cursor_hidden_) {
    if (hide_cursor) {
      SDL_HideCursor();
    } else {
      SDL_ShowCursor();
    }
    cursor_hidden_ = hide_cursor;
  }
  // ImGui place certains éléments (onglets, fenêtre qui s'ouvre) une image après les avoir reçus :
  // après une entrée, deux images de plus, même en pause sans autre événement.
  if (panel_.busy() && now_us - last_busy_frame_us_ >= kBusyFrameUs) {
    last_busy_frame_us_ = now_us;
    input_pending_ = true;
  }
  if (running_.seek_previews && previews_.take_fresh()) input_pending_ = true;  // une vignette arrivée
  if (next_preview_.take_fresh()) input_pending_ = true;
  const SkipChoice skip_choice{
      .button = running_.skip_button, .automatic = running_.auto_skip, .delay_s = running_.auto_skip_delay_s};
  const bool offer_due =
      skip_.follow(now_us, view, skip_choice, controls_.shown(now_us, view.paused), actions);
  const bool card_due =
      lists_ && series_card_.follow(now_us, lists_->question(), panel_.is_open() || look_.keep_visible);
  if (input_pending_) last_input_us_ = now_us;
  if (!offer_due && !card_due && !controls_.needs_frame(now_us, view, redraw_asked(now_us)))
    return UiFrame{.draw = draw_, .changed = false, .serial = serial_, .bottom = bottom_, .top = top_};
  settle_ = input_pending_ ? kSettleFrames : std::max(settle_ - 1, 0);
  input_pending_ = false;
  home_ = false;
  wizard_ = false;

  begin_frame(now_us);
  route_clicks(now_us, actions);
  look_.remaining_time = running_.remaining_time;
  look_.skip_visible = skip_.visible();
  look_.skip_offer = skip_.offer();
  look_.skip_countdown = skip_.countdown();
  look_.previews = running_.seek_previews && previews_.usable() ? &previews_ : nullptr;
  look_.next_image = next_preview_.tile();
  ControlsView shown = view;
  shown.toast_slot = panel_.toast_slot();
  shown.chain_note = choices_.stage_note;
  bool drawn = draw_controls(controls_, shown, look_, now_us, actions);
  if (card_due) drawn = draw_series_card(now_us) || drawn;
  panel_drawn_ = panel_.wants_draw();
  if (panel_drawn_) {
    draw_panel_over_video(now_us, view, actions);
    drawn = true;
  }
  hover_waiting_ = ImGui::IsAnyItemHovered();
  spread_hover_ink(now_us);
  ImGui::Render();
  ++serial_;
  controls_.framed(now_us, view, drawn);
  follow_text_input();
  draw_ = drawn ? ImGui::GetDrawData() : nullptr;
  const bool bar = controls_.shown(now_us, view.paused);
  bottom_ = bar ? static_cast<int>(std::ceil(controls_height(look_.scale))) : 0;
  top_ = bar ? static_cast<int>(std::ceil(title_height(look_.scale))) : 0;
  return UiFrame{.draw = draw_,
                 .changed = true,
                 .serial = serial_,
                 .bottom = bottom_,
                 .top = top_,
                 .input_at_us = std::exchange(input_at_us_, 0)};
}

void PlayerUi::draw_panel_over_video(std::int64_t now_us, const ControlsView& view,
                                     std::vector<Input>& actions) {
  refresh_choices(now_us);
  choices_.lists = lists_;
  choices_.themes_note = themes_note(view.chapters, view.duration_us);
  choices_.subtitle_file = look_.tracks.subtitle_file;
  const SettingsPanel::Result result =
      panel_.draw(running_, choices_, look_.scale, actions, PanelBackdrop::Video);
  if (result.live) actions.emplace_back(ApplySettings{.settings = *result.live});
  if (result.reopen) actions.emplace_back(ApplySettings{.settings = *result.reopen, .reopen = true});
  if (result.restart) actions.emplace_back(RestartPlayer{.settings = *result.restart});
  look_.keep_visible = panel_.is_open();  // fermé par sa croix
}

bool PlayerUi::draw_series_card(std::int64_t now_us) {
  const float s = look_.scale;
  // Toujours sous la place du titre : elle ne saute pas quand la barre paraît.
  const float top = title_height(s) + 12.0F * s;
  bool hovered = false;
  if (auto answer = series_card_.draw(now_us, 12.0F * s, top, s, hovered))
    lists_->answer(answer->folder, answer->chosen);
  if (hovered) controls_.activity(now_us);
  return true;
}

const ImDrawData* PlayerUi::preparation(std::int64_t now_us, const PrepareView& view,
                                        std::vector<Input>* actions) {
  home_ = false;
  wizard_ = false;
  begin_frame(now_us);
  clicks_.clear();
  draw_preparation(view, look_, now_us);
  if (actions != nullptr && panel_.wants_draw()) {
    refresh_choices(now_us);
    const SettingsPanel::Result result =
        panel_.draw(running_, choices_, look_.scale, *actions, PanelBackdrop::Screen);
    if (result.live) actions->emplace_back(ApplySettings{.settings = *result.live});
    if (result.reopen) actions->emplace_back(ApplySettings{.settings = *result.reopen, .reopen = true});
    if (result.restart) actions->emplace_back(RestartPlayer{.settings = *result.restart});
  }
  spread_hover_ink(now_us);
  ImGui::Render();
  follow_text_input();  // un champ du menu ouvert pendant la préparation reçoit les lettres, pas les
                        // raccourcis
  draw_ = nullptr;      // la barre de lecture se recompose à son premier tour
  controls_.framed(now_us, ControlsView{}, false);
  return ImGui::GetDrawData();
}

const ImDrawData* PlayerUi::welcome(std::int64_t now_us, FirstRunView& view) {
  home_ = false;
  wizard_ = true;  // la molette défile la liste des langues ou le cadre de l'écran, pas le volume
  begin_frame(now_us);
  clicks_.clear();
  draw_first_run(view, look_.scale);
  spread_hover_ink(now_us);
  ImGui::Render();
  draw_ = nullptr;
  controls_.framed(now_us, ControlsView{}, false);
  return ImGui::GetDrawData();
}

const ImDrawData* PlayerUi::home(std::int64_t now_us, HomeView& view, std::vector<Input>& actions) {
  if (cursor_hidden_) {  // retour d'une lecture où la souris s'était effacée
    SDL_ShowCursor();
    cursor_hidden_ = false;
  }
  home_ = true;
  wizard_ = false;
  pending_pause_us_ = 0;
  input_pending_ = false;
  begin_frame(now_us);
  clicks_.clear();
  draw_home(view, look_.scale, panel_.span(), logo_->texture());
  if (panel_.wants_draw()) {
    refresh_choices(now_us);
    const SettingsPanel::Result result =
        panel_.draw(running_, choices_, look_.scale, actions, PanelBackdrop::Screen);
    if (result.live) actions.emplace_back(ApplySettings{.settings = *result.live});
    if (result.reopen) actions.emplace_back(ApplySettings{.settings = *result.reopen, .reopen = true});
    if (result.restart) actions.emplace_back(RestartPlayer{.settings = *result.restart});
  }
  spread_hover_ink(now_us);
  ImGui::Render();
  follow_text_input();
  draw_ = nullptr;  // la barre de lecture se recompose à son premier tour
  controls_.framed(now_us, ControlsView{}, false);
  return ImGui::GetDrawData();
}

// --- Réglages, pistes et titre ---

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
  choices_.no_video = false;  // une vidéo se prépare : ce qui la recharge attend « Appliquer »
}

void PlayerUi::set_running(const PlaySettings& running) {
  const bool rescale = restyle(running, running_);
  running_ = running;
  if (rescale) apply_scale();
  input_pending_ = true;
}

void PlayerUi::refresh_choices(std::int64_t now_us) {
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
    refresh_pending_ = true;  // une sortie son branchée depuis l'ouverture de la vidéo y paraît (B23-08)
  }
  look_.keep_visible = panel_.is_open();
  // Ouvert au clavier, barre effacée : sans cela, aucune image ne se dessine avant que la souris
  // bouge, et le menu n'apparaît pas.
  controls_.set_held(look_.keep_visible);
  input_pending_ = true;
}

void PlayerUi::open_settings() {
  if (!panel_.is_open()) toggle_settings();
}

void PlayerUi::set_title(std::string title) {
  look_.title = std::move(title);
  input_pending_ = true;
}

void PlayerUi::set_next_title(std::string title) {
  look_.next_title = std::move(title);
}

void PlayerUi::set_episodes(std::string previous, std::string next) {
  look_.previous_episode = std::move(previous);
  look_.next_episode = std::move(next);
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
