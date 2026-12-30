// SDL events to the player's commands; the contract is in input.h. This file adds chords on AZERTY and the
// seek burst of a held key.
#include "app/play/session/input.h"

#include <array>
#include <utility>
#include <variant>

#include "app/play/ui/controls.h"

namespace kirari::app::play {
namespace {

template <class E>
E offset(E first, SDL_Keycode key, SDL_Keycode base) {
  return static_cast<E>(static_cast<int>(first) + static_cast<int>(key - base));
}

}  // namespace

// The named keys, other than letters, digits and F1 to F12: a table, every key of core::Key is in it.
struct NamedKey {
  SDL_Keycode sdl;
  core::Key key;
};
constexpr std::array kNamedKeys{
    NamedKey{SDLK_SPACE, core::Key::Space},
    NamedKey{SDLK_TAB, core::Key::Tab},
    NamedKey{SDLK_RETURN, core::Key::Enter},
    NamedKey{SDLK_ESCAPE, core::Key::Escape},
    NamedKey{SDLK_BACKSPACE, core::Key::Backspace},
    NamedKey{SDLK_DELETE, core::Key::Delete},
    NamedKey{SDLK_HOME, core::Key::Home},
    NamedKey{SDLK_END, core::Key::End},
    NamedKey{SDLK_PAGEUP, core::Key::PageUp},
    NamedKey{SDLK_PAGEDOWN, core::Key::PageDown},
    NamedKey{SDLK_LEFT, core::Key::Left},
    NamedKey{SDLK_RIGHT, core::Key::Right},
    NamedKey{SDLK_UP, core::Key::Up},
    NamedKey{SDLK_DOWN, core::Key::Down},
    NamedKey{SDLK_PERIOD, core::Key::Period},
    NamedKey{SDLK_COMMA, core::Key::Comma},
    NamedKey{SDLK_INSERT, core::Key::Insert},
    NamedKey{SDLK_MINUS, core::Key::Minus},
    NamedKey{SDLK_EQUALS, core::Key::Equals},
    NamedKey{SDLK_SLASH, core::Key::Slash},
    NamedKey{SDLK_BACKSLASH, core::Key::Backslash},
    NamedKey{SDLK_SEMICOLON, core::Key::Semicolon},
    NamedKey{SDLK_APOSTROPHE, core::Key::Apostrophe},
    NamedKey{SDLK_LEFTBRACKET, core::Key::LeftBracket},
    NamedKey{SDLK_RIGHTBRACKET, core::Key::RightBracket},
    NamedKey{SDLK_GRAVE, core::Key::Grave},
};

std::optional<core::Key> key_of(SDL_Keycode key) {
  using core::Key;
  if (key >= SDLK_A && key <= SDLK_Z) return offset(Key::A, key, SDLK_A);
  if (key >= SDLK_0 && key <= SDLK_9) return offset(Key::Digit0, key, SDLK_0);
  if (key >= SDLK_F1 && key <= SDLK_F12) return offset(Key::F1, key, SDLK_F1);
  // A loop, not an iterator: std::array's is a pointer here and a class under MSVC.
  for (const NamedKey& named : kNamedKeys)
    if (named.sdl == key) return named.key;
  return std::nullopt;
}

namespace {

// A chord's key. "." and "," are read by the typed character: on AZERTY, "." is Shift + ";", and SDL returns
// the key without Shift. Shift then serves to produce the character, it no longer counts in the chord (shift
// becomes false). Also holds for a held key.
std::optional<core::Key> chord_key(const SDL_KeyboardEvent& event, bool& shift) {
  auto key = key_of(event.key);
  if (shift && (!key || (*key != core::Key::Period && *key != core::Key::Comma))) {
    const SDL_Keycode typed = SDL_GetKeyFromScancode(event.scancode, SDL_KMOD_SHIFT, false);
    if (typed == SDLK_PERIOD || typed == SDLK_COMMA) {
      key = key_of(typed);
      shift = false;
    }
  }
  return key;
}

// The audio delay on the keyboard, Ctrl + "-" and Ctrl + "+" (100 ms), like mpv. The key's character without
// modifier also counts: on AZERTY, SDL returns "6" for the "-" key. With Alt or Meta too, the shortcut is
// free for [keys] (core::fixed_chord).
std::optional<Input> audio_delay_step(const SDL_KeyboardEvent& event) {
  if ((event.mod & SDL_KMOD_CTRL) == 0 || (event.mod & (SDL_KMOD_ALT | SDL_KMOD_GUI)) != 0)
    return std::nullopt;
  const SDL_Keycode typed = SDL_GetKeyFromScancode(event.scancode, SDL_KMOD_NONE, false);
  for (const SDL_Keycode k : {event.key, typed}) {
    if (k == SDLK_MINUS || k == SDLK_KP_MINUS) return SubtitleDelayStep{.delta_ms = -100, .audio = true};
    if (k == SDLK_EQUALS || k == SDLK_PLUS || k == SDLK_KP_PLUS)
      return SubtitleDelayStep{.delta_ms = 100, .audio = true};
  }
  return std::nullopt;
}

// F11 and Alt + Enter, the two desktop gestures for full screen, when no key of [keys] has taken them.
std::optional<Input> fullscreen_shortcut(const SDL_KeyboardEvent& event) {
  if ((event.mod & (SDL_KMOD_CTRL | SDL_KMOD_GUI | SDL_KMOD_SHIFT)) != 0) return std::nullopt;
  const bool alt = (event.mod & SDL_KMOD_ALT) != 0;
  if (!alt && event.key == SDLK_F11) return ToggleFullscreen{};
  if (alt && (event.key == SDLK_RETURN || event.key == SDLK_KP_ENTER)) return ToggleFullscreen{};
  return std::nullopt;
}

// The key under Escape by its place, or the "`" of a layout that writes it elsewhere.
std::optional<Input> console_shortcut(const SDL_KeyboardEvent& event) {
  if ((event.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI | SDL_KMOD_SHIFT)) != 0) return std::nullopt;
  if (event.scancode == SDL_SCANCODE_GRAVE || event.key == SDLK_GRAVE) return ToggleConsole{};
  return std::nullopt;
}

// The key that started the seek burst; releasing another one (Shift, Ctrl) does not end it.
SDL_Scancode& held_seek_key() {
  static SDL_Scancode key = SDL_SCANCODE_UNKNOWN;
  return key;
}

// True, once, when the burst's key is released.
bool seek_key_released(SDL_Scancode released) {
  SDL_Scancode& key = held_seek_key();
  if (key == SDL_SCANCODE_UNKNOWN || key != released) return false;
  key = SDL_SCANCODE_UNKNOWN;
  return true;
}

// The keys the player keeps for itself (core::fixed_key), read before [keys]: without Ctrl, Alt or Meta;
// Shift changes n (previous episode) and s (screenshot without subtitles).
std::optional<Input> fixed_input(const SDL_KeyboardEvent& key) {
  if (auto step = audio_delay_step(key)) return step;
  if ((key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) != 0) return std::nullopt;
  const bool shift = (key.mod & SDL_KMOD_SHIFT) != 0;
  struct Fixed {
    SDL_Keycode code;
    Input input;
  };
  const std::array<Fixed, 16> fixed{{
      {SDLK_Q, Command{cmd::Quit{}}},
      {SDLK_F, ToggleFullscreen{}},
      {SDLK_ESCAPE, LeaveFullscreen{}},
      {SDLK_M, ToggleMute{}},
      {SDLK_J, CycleSubtitles{}},
      {SDLK_Z, SubtitleDelayStep{.delta_ms = -100}},
      {SDLK_X, SubtitleDelayStep{.delta_ms = 100}},
      {SDLK_A, CycleAudio{}},
      {SDLK_P, ToggleSettings{}},
      {SDLK_N, StepEpisode{.direction = shift ? -1 : 1}},
      {SDLK_O, SkipCredits{}},
      {SDLK_S, TakeScreenshot{.subtitles = !shift}},
      {SDLK_PAGEUP, StepChapter{.direction = 1}},
      {SDLK_PAGEDOWN, StepChapter{.direction = -1}},
      {SDLK_UP, VolumeStep{.delta = kVolumeStep}},
      {SDLK_DOWN, VolumeStep{.delta = -kVolumeStep}},
  }};
  for (const Fixed& entry : fixed)
    if (entry.code == key.key) return entry.input;
  return std::nullopt;
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::optional<Input> input_of(const SDL_Event& event, const core::KeyMap& keys) {
  // A held seek key jumps from keyframe to keyframe; on release, an exact seek to the position reached. Only
  // the window's thread reads the keys.
  if (event.type == SDL_EVENT_QUIT || event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED)
    return Command{cmd::Quit{}};
  if (event.type == SDL_EVENT_KEY_UP && seek_key_released(event.key.scancode))
    return Command{cmd::SeekRelative{.delta_us = 0, .exact = true}};
  if (event.type != SDL_EVENT_KEY_DOWN) return std::nullopt;
  if (event.key.repeat) {
    const SDL_Keymod held = event.key.mod;
    if ((held & (SDL_KMOD_CTRL | SDL_KMOD_ALT | SDL_KMOD_GUI)) == 0 &&
        (event.key.key == SDLK_UP || event.key.key == SDLK_DOWN))
      return VolumeStep{.delta = event.key.key == SDLK_UP ? kVolumeStep : -kVolumeStep};
    bool held_shift = (held & SDL_KMOD_SHIFT) != 0;
    const auto repeated = chord_key(event.key, held_shift);
    if (!repeated) return std::nullopt;
    auto command = keys.command_for(core::Chord{.key = *repeated,
                                                .ctrl = (held & SDL_KMOD_CTRL) != 0,
                                                .alt = (held & SDL_KMOD_ALT) != 0,
                                                .shift = held_shift,
                                                .meta = (held & SDL_KMOD_GUI) != 0});
    if (!command) return std::nullopt;
    if (auto* seek = std::get_if<cmd::SeekRelative>(&*command)) {
      seek->exact = false;
      held_seek_key() = event.key.scancode;
      return *command;
    }
    if (std::holds_alternative<cmd::StepFrame>(*command)) return *command;
    return std::nullopt;
  }
  const SDL_Keymod mod = event.key.mod;
  bool shift = (mod & SDL_KMOD_SHIFT) != 0;
  const auto key = chord_key(event.key, shift);
  const std::optional<core::Chord> chord = key ? std::optional(core::Chord{.key = *key,
                                                                           .ctrl = (mod & SDL_KMOD_CTRL) != 0,
                                                                           .alt = (mod & SDL_KMOD_ALT) != 0,
                                                                           .shift = shift,
                                                                           .meta = (mod & SDL_KMOD_GUI) != 0})
                                               : std::nullopt;
  // A kept key that came after user.toml (core::file_wins_key) stays on the action [keys] put there.
  const std::optional<Command> bound = chord ? keys.command_for(*chord) : std::nullopt;
  if (!(bound && core::file_wins_key(chord->key))) {
    if (auto fixed = fixed_input(event.key)) return fixed;
  }
  if (bound) return *bound;
  if (auto console = console_shortcut(event.key)) return console;
  return fullscreen_shortcut(event.key);
}

}  // namespace kirari::app::play
