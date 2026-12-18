// Keyboard shortcuts: the [keys] section of the profile, read by core like the rest.
//
// Keys have a neutral representation here, with no dependency on SDL: app translates its key codes to Key.
// Each action produces a Command; no script runs in the player.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/messages.h"
#include "core/types.h"

namespace kirari::core {

// Physical key. Letters, digits and function keys follow one another, in order.
enum class Key : std::uint8_t {
  Space,
  Tab,
  Enter,
  Escape,
  Backspace,
  Delete,
  Insert,
  Home,
  End,
  PageUp,
  PageDown,
  Left,
  Right,
  Up,
  Down,
  Period,
  Comma,
  Minus,
  Equals,
  Slash,
  Backslash,
  Semicolon,
  Apostrophe,
  LeftBracket,
  RightBracket,
  Grave,
  A,
  B,
  C,
  D,
  E,
  F,
  G,
  H,
  I,
  J,
  K,
  L,
  M,
  N,
  O,
  P,
  Q,
  R,
  S,
  T,
  U,
  V,
  W,
  X,
  Y,
  Z,
  Digit0,
  Digit1,
  Digit2,
  Digit3,
  Digit4,
  Digit5,
  Digit6,
  Digit7,
  Digit8,
  Digit9,
  F1,
  F2,
  F3,
  F4,
  F5,
  F6,
  F7,
  F8,
  F9,
  F10,
  F11,
  F12,
};

// A key and its modifiers, written "Ctrl+Shift+G".
struct Chord {
  Key key = Key::Space;
  bool ctrl = false;
  bool alt = false;
  bool shift = false;
  bool meta = false;  // Cmd on macOS, the Windows key elsewhere
  friend bool operator==(const Chord&, const Chord&) = default;
};

enum class Action : std::uint8_t {
  TogglePause,
  SeekBackward,
  SeekForward,
  StepForward,
  StepBackward,
  ProcessingOff,
  ToggleGrade,
  ToggleInterpolation,
  ToggleOsd,
  PreviousSubtitle,  // Ctrl+←: the previous line (mpv's sub-seek -1)
  NextSubtitle,      // Ctrl+→: the next line
};
inline constexpr std::size_t kActionCount = static_cast<std::size_t>(Action::NextSubtitle) + 1;

// Step of an arrow-key seek: exact, 5 s.
inline constexpr std::int64_t kSeekStepUs = 5'000'000;

// Name of the action in [keys]: "pause", "seek_forward", "toggle_grade"…
std::string_view action_name(Action action);
std::optional<Action> parse_action(std::string_view name);

// "Ctrl+G", "Space", "."; modifiers and names are case-insensitive.
std::expected<Chord, Refusal> parse_chord(std::string_view text);
// Canonical form: modifiers in the order Ctrl, Alt, Shift, Meta.
std::string format_chord(const Chord& chord);

Command command_for(Action action);

// At most one shortcut per action, at most one action per shortcut.
class KeyMap {
 public:
  // Space, arrows, "." and ",", Ctrl+0, Ctrl+G, Ctrl+I, Tab, Ctrl+← and Ctrl+→.
  static KeyMap defaults();

  const std::optional<Chord>& chord(Action action) const;
  std::optional<Action> action_for(const Chord& chord) const;
  std::optional<Command> command_for(const Chord& chord) const;

  // Map where action takes chord (std::nullopt: no shortcut). KeyConflict refusal if another action already
  // holds it: nothing is moved silently.
  std::expected<KeyMap, Refusal> rebind(Action action, std::optional<Chord> chord) const;

  friend bool operator==(const KeyMap&, const KeyMap&) = default;
  friend std::expected<KeyMap, Refusal> parse_keys(std::string_view profile_toml);
  friend struct KeysRead read_keys(std::string_view profile_toml);

 private:
  std::array<std::optional<Chord>, kActionCount> chords_{};
};

// Default shortcuts, redefined by the [keys] section of user.toml:
//   [keys]
//   toggle_osd = "F1"
//   pause = ""          # no shortcut
// The actions profile_1 to profile_9 (profiles, retired) are ignored.
std::expected<KeyMap, Refusal> parse_keys(std::string_view profile_toml);

// The keys the player keeps for itself (quit, fullscreen, sound, tracks, menu, episode, credits, screenshot,
// chapter, volume), read before [keys] when neither Ctrl, Alt nor Meta is held: a [keys] action put on one
// would never respond. read_keys ignores it and says so.
bool fixed_key(Key key);
// The same for a whole shortcut: fixed_key without a modifier, plus Ctrl+Minus and Ctrl+Plus (audio delay).
bool fixed_chord(const Chord& chord);

// The keys and default shortcuts that came after user.toml files already written: the file takes precedence
// over them. A reserved key of that kind (S, the screenshot) stays with the action that [keys] puts on it,
// read before the reserved key (input_of); a default shortcut of that kind (Ctrl+←/→, the subtitle lines) is
// removed when [keys] gives it to another action.
bool file_wins_key(Key key);
bool file_wins_default(Action action);

// The same reading, tolerant: a faulty entry (unknown action or key, type, conflict) is left out and named in
// `ignored`, the other redefinitions hold. An action whose key conflicts keeps its default shortcut if it is
// free, otherwise none. An unreadable file: the default shortcuts, and the refusal in `ignored`.
struct KeysRead {
  KeyMap map;
  // Untranslated: "zoom = Z", "pause = . (step_forward)" for a conflict, "pause = M (fixed)".
  std::vector<std::string> ignored;
};
KeysRead read_keys(std::string_view profile_toml);

}  // namespace kirari::core
