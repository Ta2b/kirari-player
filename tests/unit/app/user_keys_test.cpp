// The shortcuts of user.toml (app/play/session/user_keys.h): what the screen says of a file that does not
// read.
#include "app/play/session/user_keys.h"

#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/ui/controls.h"
#include "french_ui.h"

namespace kirari::app::play {
namespace {

struct DefaultKeys {
  ~DefaultKeys() { apply_user_keys(""); }
};

// The first message of the interface after a read of user.toml.
std::optional<std::string> said() {
  Controls controls;
  note_ignored_keys(controls);
  controls.show_deferred(0);
  const auto toast = controls.toast(1);
  return toast ? std::optional<std::string>(*toast) : std::nullopt;
}

}  // namespace

TEST_CASE("user.toml: a file that is not TOML says that every shortcut is lost, and where",
          "[app][user_keys]") {
  const DefaultKeys back;
  const FrenchUi french;
  apply_user_keys("[keys]\ntoggle_osd = \"F1\"\npause = \"F2\nstep_forward = \"F3\"\n");
  CHECK(configured_keys() == core::KeyMap::defaults());
  CHECK(said() == "user.toml est invalide (ligne 3) : raccourcis par défaut");
  CHECK_FALSE(said());  // once

  apply_user_keys("[keys]\ntoggle_osd = \"F1\"\nzoom = \"Z\"\n");
  CHECK(said() == "Raccourci ignoré : zoom = Z");
  CHECK(key_name(core::Action::ToggleOsd) == "F1");
}

TEST_CASE("user.toml: a file that cannot be read says so, a missing one says nothing", "[app][user_keys]") {
  const DefaultKeys back;
  const kirari::test::ScratchDir dir("user-keys");
  load_user_keys(dir.path() / "user.toml");
  CHECK_FALSE(said());
  std::filesystem::create_directory(dir.path() / "user.toml");  // refuses any reading, whatever the account
  load_user_keys(dir.path() / "user.toml");
  CHECK(said() == "user.toml cannot be read: default shortcuts");
  CHECK(configured_keys() == core::KeyMap::defaults());
}

}  // namespace kirari::app::play
