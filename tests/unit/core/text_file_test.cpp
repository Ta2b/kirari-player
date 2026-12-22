// Whole text files (text_file.h): reading, optional file, and atomic replacement.
#include "core/text_file.h"

#include <filesystem>
#include <iterator>
#include <optional>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

using kirari::RefusalCode;
using namespace kirari::core;
namespace fs = std::filesystem;

namespace {

fs::path scratch(const std::string& name) {
  const fs::path dir = kirari::test::scratch_root() / ("kirari-text-file-" + name);
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

}  // namespace

TEST_CASE("Text files: whole read and atomic replacement", "[text_file]") {
  const fs::path dir = scratch("text-files");
  const fs::path path = dir / "new" / "file.toml";
  REQUIRE(write_text_atomically(path, "one"));
  REQUIRE(write_text_atomically(path, "two\n"));
  auto text = read_text_file(path);
  REQUIRE(text);
  CHECK(*text == "two\n");
  CHECK(std::distance(fs::directory_iterator(path.parent_path()), fs::directory_iterator{}) == 1);

  auto missing = read_text_file(dir / "absent");
  REQUIRE_FALSE(missing);
  CHECK(missing.error().code == RefusalCode::FileUnreadable);
  auto folder = read_text_file(dir);
  REQUIRE_FALSE(folder);
  CHECK(folder.error().code == RefusalCode::FileUnreadable);

  // Optional: missing is not an error, present is read, a directory stays refused.
  auto absent = read_text_file_if_present(dir / "absent");
  REQUIRE(absent);
  CHECK_FALSE(*absent);
  auto present = read_text_file_if_present(path);
  REQUIRE(present);
  CHECK(*present == std::optional<std::string>{"two\n"});
  CHECK_FALSE(read_text_file_if_present(dir));
  auto under_file = read_text_file_if_present(path / "sub-file");
  REQUIRE(under_file);
  CHECK_FALSE(*under_file);
  // A directory instead of the file: the rename fails, nothing is left behind.
  fs::create_directories(dir / "folder");
  auto blocked = write_text_atomically(dir / "folder", "x");
  REQUIRE_FALSE(blocked);
  CHECK(blocked.error().code == RefusalCode::FileUnwritable);
  CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 2);
}

TEST_CASE("Text files: a file past the bound is refused, not read whole (F56-04)", "[text_file]") {
  const fs::path dir = scratch("bound");
  const fs::path path = dir / "store.tsv";
  REQUIRE(write_text_atomically(path, std::string(100, 'x')));
  CHECK(read_text_file(path, 100));
  const auto over = read_text_file(path, 99);
  REQUIRE_FALSE(over);
  CHECK(over.error().code == RefusalCode::FileUnreadable);
  CHECK_FALSE(read_text_file_if_present(path, 99));
  // The default bound: far above what the player writes, far below a file that would exhaust memory.
  CHECK(kMaxTextFileBytes >= (std::uintmax_t{1} << 20U));
  REQUIRE(write_text_atomically(path, std::string(kMaxTextFileBytes + 1, 'x')));
  CHECK_FALSE(read_text_file(path));
}
