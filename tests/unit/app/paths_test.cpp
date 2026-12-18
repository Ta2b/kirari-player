// The player's locations (paths.h): two roots, fixed names, a folder with non-ASCII characters kept as is.
// The separators are the system's: the test runs on all three.
#include "app/play/settings/paths.h"

#include <filesystem>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;
namespace fs = std::filesystem;

TEST_CASE("Chemins : le dossier des données et celui des réglages", "[app][paths]") {
  const fs::path root = fs::path(u8"données") / u8"アニメ";
  PlayerPaths p;
  p.engines = root / "engines";
  CHECK(paths::data_root(p) == root);
  CHECK(paths::derived_models(p) == root / "modeles");
  CHECK(paths::luts(p) == root / "luts");
  CHECK(paths::shader_cache(p) == root / "shaders.cache");
  CHECK(paths::shot_cache(p) == root / "plans");
  // Without --data-dir, settings live with the data; with it, in the given folder.
  CHECK(paths::settings_dir(p) == root);
  p.settings = fs::path("ailleurs");
  CHECK(paths::settings_dir(p) == fs::path("ailleurs"));
  CHECK(paths::play_settings(paths::settings_dir(p)) == fs::path("ailleurs") / "play.toml");
  CHECK(paths::engine_settings(root).filename() == "settings.toml");
  CHECK(paths::user_keys(root).filename() == "user.toml");
  CHECK(paths::bench(root).filename() == "bench.toml");
  CHECK(paths::resume(root).filename() == "resume.tsv");
  CHECK(paths::update_state(root) == root / "update.toml");
}

TEST_CASE("Chemins : les caches qui se refont seuls ont leur dossier (A36-08)", "[app][paths]") {
  PlayerPaths p;
  p.heavy = fs::path("local") / "kirari";
  p.cache = fs::path("cache") / "kirari";
  p.engines = p.cache / "engines";
  CHECK(paths::data_root(p) == p.heavy);  // not the parent of the built engines
  CHECK(paths::luts(p) == p.heavy / "luts");
  CHECK(paths::cache_root(p) == p.cache);
  CHECK(paths::derived_models(p) == p.cache / "modeles");
  CHECK(paths::shader_cache(p) == p.cache / "shaders.cache");
  CHECK(paths::shot_cache(p) == p.cache / "plans");
}
