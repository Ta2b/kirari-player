// Les données au lancement (launch_data.h) : un banc à XDG isolé ne déplace rien, la lecture normale range
// les caches du dossier des données dans celui de XDG.
#include "app/play/player/launch_data.h"

#include <filesystem>
#include <fstream>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

namespace fs = std::filesystem;

#if defined(__linux__)
TEST_CASE("Le banc à XDG isolé laisse le rangement des caches à la prochaine lecture normale",
          "[app][launch_data][migration_xdg]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-xdg-cache-migration";
  fs::remove_all(root);
  const auto home = root / "utilisateur";
  const auto data = home / ".local/share/kirari";
  const auto xdg = root / "autre-cache";
  fs::create_directories(data / "modeles");
  std::ofstream(data / "modeles/span.onnx") << "modele";
  const auto isolated = kirari::app::play::locate_launch_data(data, home, xdg, false);
  CHECK(isolated.cache == xdg / "kirari");
  CHECK_FALSE(fs::exists(isolated.cache));
  CHECK(fs::is_regular_file(data / "modeles/span.onnx"));

  const auto normal = kirari::app::play::locate_launch_data(data, home, xdg, true);
  CHECK(normal.cache == xdg / "kirari");
  CHECK(fs::is_regular_file(normal.cache / "modeles/span.onnx"));
  CHECK_FALSE(fs::exists(data / "modeles"));
  fs::remove_all(root);
}
#endif
