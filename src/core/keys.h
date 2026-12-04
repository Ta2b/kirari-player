// Raccourcis clavier : section [keys] du profil, lue par core comme le reste.
//
// Les touches ont ici une représentation neutre, sans dépendance à SDL : app
// traduit ses codes de touche vers Key. Chaque action produit une Command ;
// aucun script ne s'exécute dans le lecteur.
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

// Touche physique. Lettres, chiffres et touches de fonction se suivent, dans l'ordre.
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

// Une touche et ses modificateurs, écrite « Ctrl+Shift+G ».
struct Chord {
  Key key = Key::Space;
  bool ctrl = false;
  bool alt = false;
  bool shift = false;
  bool meta = false;  // Cmd sous macOS, touche Windows ailleurs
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
  PreviousSubtitle,  // Ctrl+← : la réplique d'avant (sub-seek -1 de mpv)
  NextSubtitle,      // Ctrl+→ : la réplique suivante
};
inline constexpr std::size_t kActionCount = static_cast<std::size_t>(Action::NextSubtitle) + 1;

// Pas d'un seek par les flèches : exact, 5 s.
inline constexpr std::int64_t kSeekStepUs = 5'000'000;

// Nom de l'action dans [keys] : « pause », « seek_forward », « toggle_grade »…
std::string_view action_name(Action action);
std::optional<Action> parse_action(std::string_view name);

// « Ctrl+G », « Space », « . » ; modificateurs et noms sans égard à la casse.
std::expected<Chord, Refusal> parse_chord(std::string_view text);
// Forme canonique : modificateurs dans l'ordre Ctrl, Alt, Shift, Meta.
std::string format_chord(const Chord& chord);

Command command_for(Action action);

// Un raccourci au plus par action, une action au plus par raccourci.
class KeyMap {
 public:
  // Espace, flèches, « . » et « , », Ctrl+0, Ctrl+G, Ctrl+I, Tab, Ctrl+← et Ctrl+→.
  static KeyMap defaults();

  const std::optional<Chord>& chord(Action action) const;
  std::optional<Action> action_for(const Chord& chord) const;
  std::optional<Command> command_for(const Chord& chord) const;

  // Carte où action prend chord (std::nullopt : sans raccourci). Refus KeyConflict
  // si une autre action le porte déjà : rien n'est déplacé en silence.
  std::expected<KeyMap, Refusal> rebind(Action action, std::optional<Chord> chord) const;

  friend bool operator==(const KeyMap&, const KeyMap&) = default;
  friend std::expected<KeyMap, Refusal> parse_keys(std::string_view profile_toml);
  friend struct KeysRead read_keys(std::string_view profile_toml);

 private:
  std::array<std::optional<Chord>, kActionCount> chords_{};
};

// Raccourcis par défaut, redéfinis par la section [keys] de user.toml :
//   [keys]
//   toggle_osd = "F1"
//   pause = ""          # sans raccourci
// Les actions profile_1 à profile_9 (les profils, retirés) sont ignorées.
std::expected<KeyMap, Refusal> parse_keys(std::string_view profile_toml);

// Les touches que le lecteur garde pour lui (quitter, plein écran, son, pistes, menu, épisode, générique,
// capture, chapitre, volume), lues avant [keys] quand ni Ctrl, ni Alt, ni Meta ne sont tenus : une action de
// [keys] posée dessus ne répondrait jamais (A24-06). read_keys l'ignore et le dit.
bool fixed_key(Key key);
// Idem pour un raccourci entier : fixed_key sans modificateur, plus Ctrl+Moins et Ctrl+Plus (délai audio).
bool fixed_chord(const Chord& chord);

// Les touches et les raccourcis par défaut venus après des user.toml déjà écrits : le fichier passe avant
// eux. Une touche gardée de ce genre (S, la capture) reste à l'action que [keys] y pose, lue avant la touche
// gardée (input_of) ; un raccourci par défaut de ce genre (Ctrl+←/→, les répliques) est retiré quand [keys]
// le donne à une autre action.
bool file_wins_key(Key key);
bool file_wins_default(Action action);

// La même lecture, tolérante (A24-07) : une entrée fautive (action ou touche inconnue, type, conflit) est
// laissée de côté et nommée dans `ignored`, les autres redéfinitions tiennent. Une action dont la touche est
// en conflit garde son raccourci par défaut s'il est libre, sinon aucun. Un fichier illisible : les
// raccourcis par défaut, et le refus dans `ignored`.
struct KeysRead {
  KeyMap map;
  // Sans langue : « zoom = Z », « pause = . (step_forward) » pour un conflit, « pause = M (fixed) ».
  std::vector<std::string> ignored;
};
KeysRead read_keys(std::string_view profile_toml);

}  // namespace kirari::core
