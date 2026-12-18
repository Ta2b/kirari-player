// An update.toml that is present but cannot be read is neither taken as a new state nor rewritten (the
// revoked keys it keeps would otherwise be lost).
#include <filesystem>
#include <fstream>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/system/updater.h"

using namespace kirari::app::play;
namespace fs = std::filesystem;

TEST_CASE("mises à jour : un update.toml illisible est un refus, rien n'est réécrit (C36-03)", "[updater]") {
  const fs::path dir = kirari::test::scratch_root() / "kirari-update-unreadable";
  fs::remove_all(dir);
  const fs::path file = dir / "update.toml";
  fs::create_directories(file);  // present, unreadable
  CHECK_FALSE(read_update_state(file));
  bool changed = false;
  CHECK_FALSE(change_update_state(file, [&](UpdateState& state) {
    changed = true;
    state.last_check_unix = 42;
  }));
  CHECK_FALSE(changed);
  CHECK(fs::is_directory(file));
  // Missing: the new state, as before.
  fs::remove_all(file);
  const auto fresh = read_update_state(file);
  REQUIRE(fresh);
  CHECK(fresh->revoked_keys.empty());
  fs::remove_all(dir);
}
