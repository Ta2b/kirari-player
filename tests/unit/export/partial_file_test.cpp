// Le temporaire d'un export et le ménage des exports interrompus (export/partial_file.h, P3.88).
#include "export/partial_file.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <system_error>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

namespace kirari::exporter {
namespace {

std::filesystem::path touch(const std::filesystem::path& path, std::chrono::hours age) {
  std::ofstream(path, std::ios::binary) << "x";
  std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now() - age);
  return path;
}

}  // namespace

TEST_CASE("Export : le temporaire donné est celui que le ménage reconnaît", "[export]") {
  const auto first = partial_path_for("dossier/Episode 01 [kirari].mkv");
  const auto second = partial_path_for("dossier/Episode 01 [kirari].mkv");
  CHECK(first.parent_path() == "dossier");
  CHECK(first != second);
  CHECK(is_partial_file(first));
  // Le nom des versions qui écrivaient « <destination>.partial » reste reconnu.
  CHECK(is_partial_file("dossier/Episode 01 [kirari SPAN].mkv.partial"));
  CHECK_FALSE(is_partial_file("dossier/Episode 01.mkv.partial"));
  CHECK_FALSE(is_partial_file("dossier/.kirari-export-1-2.mkv"));
}

TEST_CASE("Export : seuls les temporaires d'export de plus d'un jour sont retirés", "[export]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-export-partials";
  std::error_code ignored;
  std::filesystem::remove_all(dir, ignored);
  std::filesystem::create_directories(dir);
  const auto stale = touch(partial_path_for(dir / "a.mkv"), std::chrono::hours(48));
  const auto legacy = touch(dir / "b [kirari SPAN].mkv.partial", std::chrono::hours(48));
  const auto fresh = touch(partial_path_for(dir / "c.mkv"), std::chrono::hours(1));
  const auto foreign = touch(dir / "download.partial", std::chrono::hours(48));

  CHECK(purge_stale_partials(dir) == 2);
  CHECK_FALSE(std::filesystem::exists(stale));
  CHECK_FALSE(std::filesystem::exists(legacy));
  CHECK(std::filesystem::exists(fresh));
  CHECK(std::filesystem::exists(foreign));
  std::filesystem::remove_all(dir, ignored);
}

}  // namespace kirari::exporter
