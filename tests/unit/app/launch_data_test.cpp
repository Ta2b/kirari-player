// Data at launch (launch_data.h, data_dirs.h): a bench with an isolated XDG moves nothing, normal playback
// moves the caches from the data folder into XDG's; the purges of earlier versions' leftovers.
#include "app/play/player/launch_data.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/settings/data_dirs.h"
#include "media/bench_clip.h"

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

// --- Purges and moves of the data folders (D35-07, D35-08, D35-12) ---

TEST_CASE("D35-12: bench leftovers go after a day, today's sequence stays", "[app][launch_data]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-bench-leftovers";
  fs::remove_all(root);
  fs::create_directories(root / "calibration-essais-old");
  fs::create_directories(root / "calibration-essais-new");
  fs::last_write_time(root / "calibration-essais-old",
                      fs::file_time_type::clock::now() - std::chrono::hours(30));
  std::ofstream(root / "bench-clip-v1.mkv") << "old";
  std::ofstream(root / std::string(kirari::media::kBenchClipName)) << "today";
  CHECK(kirari::app::play::purge_bench_leftovers(root) == 2);
  CHECK_FALSE(fs::exists(root / "calibration-essais-old"));
  CHECK(fs::exists(root / "calibration-essais-new"));
  CHECK_FALSE(fs::exists(root / "bench-clip-v1.mkv"));
  CHECK(fs::exists(root / std::string(kirari::media::kBenchClipName)));
  fs::remove_all(root);
}

TEST_CASE("D35-12: the TensorRT packages go, and backends with them once empty", "[app][launch_data]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-trt-packages";
  fs::remove_all(root);
  fs::create_directories(root / "backends/tensorrt/10.0");
  std::ofstream(root / "backends/tensorrt/10.0/libnvinfer.so") << "x";
  CHECK(kirari::app::play::purge_tensorrt_packages(root) == 1);
  CHECK_FALSE(fs::exists(root / "backends"));
  fs::remove_all(root);
}

TEST_CASE("D35-07, D35-08: a diagnostic left beside its moved copy is removed", "[app][launch_data]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-diagnostics-move";
  fs::remove_all(root);
  const fs::path roaming = root / "roaming";
  const fs::path local = root / "local";
  fs::create_directories(roaming);
  fs::create_directories(local);
  const std::string clip(kirari::media::kBenchClipName);
  std::ofstream(roaming / "kirari.log") << "old log";
  std::ofstream(roaming / clip) << "made again in the roaming folder";
  std::ofstream(local / clip) << "the one in use";
  kirari::app::play::move_diagnostics(roaming, local);
  CHECK(fs::exists(local / "kirari.log"));
  CHECK_FALSE(fs::exists(roaming / "kirari.log"));
  CHECK_FALSE(fs::exists(roaming / clip));
  std::string text;
  {
    // Closed before the cleanup: Windows does not remove a file another handle holds open.
    std::ifstream kept(local / clip);
    std::getline(kept, text);
  }
  CHECK(text == "the one in use");
  fs::remove_all(root);
}

TEST_CASE("D35-07: personal data left beside its moved copy stays", "[app][launch_data]") {
  const fs::path root = kirari::test::scratch_root() / "kirari-heavy-move";
  fs::remove_all(root);
  fs::create_directories(root / "from/luts");
  fs::create_directories(root / "to/luts");
  std::ofstream(root / "from/luts/a.cube") << "x";
  kirari::app::play::move_heavy_data(root / "from", root / "to");
  CHECK(fs::exists(root / "from/luts/a.cube"));
  fs::remove_all(root);
}
