// Les touches du lecteur (app/play/session/input.h) : chaque touche de core::Key se lit d'un code SDL
// (A24-04), et le délai audio se lit aussi par la touche physique (A24-05).
#include "app/play/session/input.h"

#include <array>
#include <set>
#include <variant>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {

TEST_CASE("Touches : chaque touche de [keys] a un code SDL qui la rend (A24-04)", "[app][input]") {
  std::set<core::Key> seen;
  for (SDL_Keycode key = SDLK_A; key <= SDLK_Z; ++key) seen.insert(key_of(key).value());
  for (SDL_Keycode key = SDLK_0; key <= SDLK_9; ++key) seen.insert(key_of(key).value());
  for (SDL_Keycode key = SDLK_F1; key <= SDLK_F12; ++key) seen.insert(key_of(key).value());
  constexpr std::array named{
      SDLK_SPACE,        SDLK_TAB,   SDLK_RETURN,    SDLK_ESCAPE,    SDLK_BACKSPACE,  SDLK_DELETE,
      SDLK_INSERT,       SDLK_HOME,  SDLK_END,       SDLK_PAGEUP,    SDLK_PAGEDOWN,   SDLK_LEFT,
      SDLK_RIGHT,        SDLK_UP,    SDLK_DOWN,      SDLK_PERIOD,    SDLK_COMMA,      SDLK_MINUS,
      SDLK_EQUALS,       SDLK_SLASH, SDLK_BACKSLASH, SDLK_SEMICOLON, SDLK_APOSTROPHE, SDLK_LEFTBRACKET,
      SDLK_RIGHTBRACKET, SDLK_GRAVE};
  for (const SDL_Keycode key : named) {
    const auto read = key_of(key);
    REQUIRE(read);  // avant : « ; », « - », « [ »… lus dans user.toml, jamais rendus par le clavier
    CHECK(seen.insert(*read).second);  // deux codes ne rendent pas la même touche
  }
  // Toutes les touches de core::Key, de la première à la dernière.
  CHECK(seen.size() == static_cast<std::size_t>(core::Key::F12) + 1);
  CHECK_FALSE(key_of(SDLK_CAPSLOCK));
}

TEST_CASE("Touches : une touche redéfinie sur « ; » arrive au lecteur (A24-04)", "[app][input]") {
  const auto keys = core::parse_keys("[keys]\nstep_forward = \";\"\n");
  REQUIRE(keys);
  SDL_Event down{};
  down.type = SDL_EVENT_KEY_DOWN;
  down.key.key = SDLK_SEMICOLON;
  down.key.scancode = SDL_SCANCODE_SEMICOLON;
  const auto input = input_of(down, *keys);
  REQUIRE(input);
  const auto* command = std::get_if<Command>(&*input);
  REQUIRE(command != nullptr);
  CHECK(std::holds_alternative<cmd::StepFrame>(*command));
  // Maintenue : l'image suivante encore (la répétition passe par la même lecture de la touche, A24-05).
  down.key.repeat = true;
  const auto held = input_of(down, *keys);
  REQUIRE(held);
  CHECK(std::holds_alternative<cmd::StepFrame>(std::get<Command>(*held)));
}

TEST_CASE("Touches : Ctrl + la touche du « - » règle le délai audio, quel que soit le code rendu (A24-05)",
          "[app][input]") {
  const core::KeyMap keys = core::KeyMap::defaults();
  SDL_Event down{};
  down.type = SDL_EVENT_KEY_DOWN;
  down.key.mod = SDL_KMOD_LCTRL;
  // AZERTY avec les chiffres français de SDL 3.4 : la touche rend « 6 », son caractère reste « - ». Ici la
  // disposition par défaut de SDL donne « - » à la touche physique SDL_SCANCODE_MINUS.
  down.key.key = SDLK_6;
  down.key.scancode = SDL_SCANCODE_MINUS;
  const auto less = input_of(down, keys);
  REQUIRE(less);
  const auto* step = std::get_if<SubtitleDelayStep>(&*less);
  REQUIRE(step != nullptr);
  CHECK(step->audio);
  CHECK(step->delta_ms == -100);
  down.key.key = SDLK_KP_PLUS;
  down.key.scancode = SDL_SCANCODE_KP_PLUS;
  const auto more = input_of(down, keys);
  REQUIRE(more);
  CHECK(std::get<SubtitleDelayStep>(*more).delta_ms == 100);
  // Sans Ctrl, la touche n'est pas le délai audio.
  down.key.mod = SDL_KMOD_NONE;
  const auto plain = input_of(down, keys);
  CHECK((!plain || !std::holds_alternative<SubtitleDelayStep>(*plain)));
}

TEST_CASE("Touches : core::fixed_key dit exactement les touches lues avant [keys] (A24-06)", "[app][input]") {
  // Sans aucun raccourci, une touche seule ne fait quelque chose que si le lecteur la garde.
  const core::KeysRead none = core::read_keys(
      "[keys]\npause = \"\"\nseek_backward = \"\"\nseek_forward = \"\"\nstep_forward = \"\"\n"
      "step_backward = \"\"\nprocessing_off = \"\"\ntoggle_grade = \"\"\ntoggle_interpolation = \"\"\n"
      "toggle_osd = \"\"\n");
  REQUIRE(none.ignored.empty());
  int fixed = 0;
  for (SDL_Keycode code = SDLK_BACKSPACE; code <= SDLK_UP; ++code) {
    if (code == SDLK_DELETE + 1) code = SDLK_CAPSLOCK;  // des caractères aux touches sans caractère
    if (code == SDLK_F11) continue;  // plein écran : un raccourci du lecteur hors de fixed_key (B24-03)
    const auto key = key_of(code);
    if (!key) continue;
    SDL_Event down{};
    down.type = SDL_EVENT_KEY_DOWN;
    down.key.key = code;
    INFO("code SDL " << code);
    CHECK(input_of(down, none.map).has_value() == core::fixed_key(*key));
    if (core::fixed_key(*key)) ++fixed;
  }
  CHECK(fixed == 15);
}

}  // namespace kirari::app::play

namespace kirari::app::play {

TEST_CASE("Touches : F11 et Alt + Entrée basculent le plein écran (B24-03)", "[app][input]") {
  const core::KeyMap keys = core::KeyMap::defaults();
  const auto toggles = [&](SDL_Keycode key, SDL_Keymod mod) {
    SDL_Event down{};
    down.type = SDL_EVENT_KEY_DOWN;
    down.key.key = key;
    down.key.mod = mod;
    const auto input = input_of(down, keys);
    return input && std::holds_alternative<ToggleFullscreen>(*input);
  };
  CHECK(toggles(SDLK_F11, SDL_KMOD_NONE));
  CHECK(toggles(SDLK_RETURN, SDL_KMOD_LALT));
  CHECK(toggles(SDLK_KP_ENTER, SDL_KMOD_RALT));
  CHECK_FALSE(toggles(SDLK_RETURN, SDL_KMOD_NONE));
  CHECK_FALSE(toggles(SDLK_F11, SDL_KMOD_LCTRL));
  CHECK_FALSE(toggles(SDLK_F10, SDL_KMOD_NONE));
}

TEST_CASE("Touches : relâcher Maj en pleine rafale de seeks ne lance pas de seek exact (C24-05)",
          "[app][input]") {
  const core::KeyMap keys = core::KeyMap::defaults();
  SDL_Event right{};
  right.type = SDL_EVENT_KEY_DOWN;
  right.key.key = SDLK_RIGHT;
  right.key.scancode = SDL_SCANCODE_RIGHT;
  right.key.repeat = true;
  const auto burst = input_of(right, keys);
  REQUIRE(burst);
  REQUIRE(std::holds_alternative<Command>(*burst));
  REQUIRE(std::holds_alternative<cmd::SeekRelative>(std::get<Command>(*burst)));

  SDL_Event shift_up{};
  shift_up.type = SDL_EVENT_KEY_UP;
  shift_up.key.key = SDLK_LSHIFT;
  shift_up.key.scancode = SDL_SCANCODE_LSHIFT;
  CHECK_FALSE(input_of(shift_up, keys));  // avant : un seek exact « delta 0 » en pleine répétition

  SDL_Event right_up = shift_up;
  right_up.key.key = SDLK_RIGHT;
  right_up.key.scancode = SDL_SCANCODE_RIGHT;
  const auto done = input_of(right_up, keys);  // la touche du seek elle-même termine la rafale
  REQUIRE(done);
  const auto* seek = std::get_if<cmd::SeekRelative>(&std::get<Command>(*done));
  REQUIRE(seek != nullptr);
  CHECK(seek->exact);
  CHECK(seek->delta_us == 0);
  CHECK_FALSE(input_of(right_up, keys));
}

}  // namespace kirari::app::play
