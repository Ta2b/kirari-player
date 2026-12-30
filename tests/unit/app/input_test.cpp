// The player's keys (app/play/session/input.h): each core::Key key is read from an SDL code, and the audio
// delay is also read by the physical key.
#include "app/play/session/input.h"

#include <array>
#include <format>
#include <set>
#include <string_view>
#include <variant>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {

TEST_CASE("Keys: each key of [keys] has an SDL code that renders it (A24-04)", "[app][input]") {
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
    REQUIRE(read);  // before: ";", "-", "["… read from user.toml, never returned by the keyboard
    CHECK(seen.insert(*read).second);  // two codes do not return the same key
  }
  // All core::Key keys, from the first to the last.
  CHECK(seen.size() == static_cast<std::size_t>(core::Key::F12) + 1);
  CHECK_FALSE(key_of(SDLK_CAPSLOCK));
}

TEST_CASE("Keys: a key redefined to \";\" reaches the player (A24-04)", "[app][input]") {
  const core::KeysRead read = core::read_keys("[keys]\nstep_forward = \";\"\n");
  REQUIRE(read.ignored.empty());
  const core::KeyMap* keys = &read.map;
  SDL_Event down{};
  down.type = SDL_EVENT_KEY_DOWN;
  down.key.key = SDLK_SEMICOLON;
  down.key.scancode = SDL_SCANCODE_SEMICOLON;
  const auto input = input_of(down, *keys);
  REQUIRE(input);
  const auto* command = std::get_if<Command>(&*input);
  REQUIRE(command != nullptr);
  CHECK(std::holds_alternative<cmd::StepFrame>(*command));
  // Held: the next frame again (the repeat goes through the same key read).
  down.key.repeat = true;
  const auto held = input_of(down, *keys);
  REQUIRE(held);
  CHECK(std::holds_alternative<cmd::StepFrame>(std::get<Command>(*held)));
}

TEST_CASE("Keys: Ctrl + the \"-\" key sets the audio delay, whatever the code rendered (A24-05)",
          "[app][input]") {
  const core::KeyMap keys = core::KeyMap::defaults();
  SDL_Event down{};
  down.type = SDL_EVENT_KEY_DOWN;
  down.key.mod = SDL_KMOD_LCTRL;
  // AZERTY with SDL 3.4's French digits: the key returns "6", its character stays "-". Here SDL's default
  // layout gives "-" to the physical key SDL_SCANCODE_MINUS.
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
  // Without Ctrl, the key is not the audio delay.
  down.key.mod = SDL_KMOD_NONE;
  const auto plain = input_of(down, keys);
  CHECK((!plain || !std::holds_alternative<SubtitleDelayStep>(*plain)));
}

TEST_CASE("Keys: a shortcut [keys] accepts on \"-\" with Ctrl and Alt or Meta reaches its action",
          "[app][input]") {
  struct Case {
    std::string_view modifier;
    SDL_Keymod held;
  };
  for (const Case& c :
       {Case{.modifier = "Alt", .held = SDL_KMOD_LALT}, Case{.modifier = "Meta", .held = SDL_KMOD_LGUI}}) {
    INFO(c.modifier);
    const core::KeysRead read =
        core::read_keys(std::format("[keys]\ntoggle_osd = \"Ctrl+{}+-\"\n", c.modifier));
    REQUIRE(read.ignored.empty());
    SDL_Event down{};
    down.type = SDL_EVENT_KEY_DOWN;
    down.key.mod = static_cast<SDL_Keymod>(SDL_KMOD_LCTRL | c.held);
    down.key.key = SDLK_MINUS;
    down.key.scancode = SDL_SCANCODE_MINUS;
    const auto input = input_of(down, read.map);
    REQUIRE(input);
    const auto* command = std::get_if<Command>(&*input);
    REQUIRE(command != nullptr);
    CHECK(std::holds_alternative<cmd::ToggleOsd>(*command));
    CHECK_FALSE(input_of(down, core::KeyMap::defaults()));  // unbound, it does not move the sound either
  }
}

TEST_CASE("Keys: core::fixed_key states exactly the keys read before [keys] (A24-06)", "[app][input]") {
  // Without any shortcut, a lone key only does something if the player keeps it.
  const core::KeysRead none = core::read_keys(
      "[keys]\npause = \"\"\nseek_backward = \"\"\nseek_forward = \"\"\nstep_forward = \"\"\n"
      "step_backward = \"\"\nprocessing_off = \"\"\ntoggle_grade = \"\"\ntoggle_interpolation = \"\"\n"
      "toggle_osd = \"\"\n");
  REQUIRE(none.ignored.empty());
  int fixed = 0;
  for (SDL_Keycode code = SDLK_BACKSPACE; code <= SDLK_UP; ++code) {
    if (code == SDLK_DELETE + 1) code = SDLK_CAPSLOCK;  // from characters to keys without a character
    if (code == SDLK_F11) continue;                     // full screen: a player shortcut outside fixed_key
    if (code == SDLK_GRAVE) continue;                   // the console, likewise
    const auto key = key_of(code);
    if (!key) continue;
    SDL_Event down{};
    down.type = SDL_EVENT_KEY_DOWN;
    down.key.key = code;
    INFO("code SDL " << code);
    CHECK(input_of(down, none.map).has_value() == core::fixed_key(*key));
    if (core::fixed_key(*key)) ++fixed;
  }
  CHECK(fixed == 16);
}

}  // namespace kirari::app::play

namespace kirari::app::play {

TEST_CASE("Keys: F11 and Alt + Enter toggle full screen (B24-03)", "[app][input]") {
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

TEST_CASE("Keys: releasing Shift in a burst of seeks does not start an exact seek (C24-05)", "[app][input]") {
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
  CHECK_FALSE(input_of(shift_up, keys));  // before: an exact "delta 0" seek in the middle of a repeat

  SDL_Event right_up = shift_up;
  right_up.key.key = SDLK_RIGHT;
  right_up.key.scancode = SDL_SCANCODE_RIGHT;
  const auto done = input_of(right_up, keys);  // the seek key itself ends the burst
  REQUIRE(done);
  const auto* seek = std::get_if<cmd::SeekRelative>(&std::get<Command>(*done));
  REQUIRE(seek != nullptr);
  CHECK(seek->exact);
  CHECK(seek->delta_us == 0);
  CHECK_FALSE(input_of(right_up, keys));
}

TEST_CASE("Keys: the key under Escape opens the console, unless [keys] uses it", "[app][input]") {
  SDL_Event down{};
  down.type = SDL_EVENT_KEY_DOWN;
  down.key.key = 0xB2;  // "²", its character in AZERTY
  down.key.scancode = SDL_SCANCODE_GRAVE;
  const auto opened = input_of(down, core::KeyMap::defaults());
  REQUIRE(opened);
  CHECK(std::holds_alternative<ToggleConsole>(*opened));
  down.key.repeat = true;
  CHECK_FALSE(input_of(down, core::KeyMap::defaults()));  // held, it does not flicker
  down.key.repeat = false;

  const core::KeysRead read = core::read_keys("[keys]\npause = \"`\"\n");
  REQUIRE(read.ignored.empty());
  down.key.key = SDLK_GRAVE;
  const auto bound = input_of(down, read.map);
  REQUIRE(bound);
  CHECK(std::holds_alternative<Command>(*bound));
}

}  // namespace kirari::app::play
