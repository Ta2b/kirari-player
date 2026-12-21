// Data at launch (launch_data.h): a bench with an isolated XDG moves nothing, normal playback moves the
// caches from the data folder into XDG's.
#include "app/play/player/launch_data.h"

#include <filesystem>
#include <fstream>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

namespace fs = std::filesystem;

#if defined(__linux__)
TEST_CASE("The bench with isolated XDG leaves the cache tidying to the next normal playback",
          "[app][launch_data][migration_xdg]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-xdg-cache-migration";
  fs::remove_all(root);
  const auto home = root / "user";
  const auto data = home / ".local/share/kirari";
  const auto xdg = root / "other-cache";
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

TEST_CASE("The TensorRT leftovers are removed before the moves, not copied (D57-03)",
          "[app][launch_data][migration_xdg]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-tensorrt-before-move";
  fs::remove_all(root);
  const auto home = root / "user";
  const auto data = home / ".local/share/kirari";
  const auto xdg = root / "other-cache";
  fs::create_directories(data / "backends/tensorrt");
  std::ofstream(data / "backends/tensorrt/libnvinfer.so") << "x";
  fs::create_directories(data / "engines");
  std::ofstream(data / "engines/aji-v3-span.engine") << "x";
  std::ofstream(data / "engines/span.ajpvk") << "vulkan";
  const auto places = kirari::app::play::locate_launch_data(data, home, xdg, true);
  CHECK_FALSE(fs::exists(places.heavy / "backends/tensorrt"));
  CHECK_FALSE(fs::exists(places.cache / "engines/aji-v3-span.engine"));
  CHECK_FALSE(fs::exists(places.heavy / "engines/aji-v3-span.engine"));
  CHECK(fs::is_regular_file(places.cache / "engines/span.ajpvk"));
  fs::remove_all(root);
}
#endif
