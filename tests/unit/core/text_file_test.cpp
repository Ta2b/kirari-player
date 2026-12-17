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

TEST_CASE("Fichiers texte : lecture entière et remplacement atomique", "[text_file]") {
  const fs::path dir = scratch("text-files");
  const fs::path path = dir / "neuf" / "fichier.toml";
  REQUIRE(write_text_atomically(path, "un"));
  REQUIRE(write_text_atomically(path, "deux\n"));
  auto text = read_text_file(path);
  REQUIRE(text);
  CHECK(*text == "deux\n");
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
  CHECK(*present == std::optional<std::string>{"deux\n"});
  CHECK_FALSE(read_text_file_if_present(dir));
  auto under_file = read_text_file_if_present(path / "sous-fichier");
  REQUIRE(under_file);
  CHECK_FALSE(*under_file);
  // A directory instead of the file: the rename fails, nothing is left behind.
  fs::create_directories(dir / "dossier");
  auto blocked = write_text_atomically(dir / "dossier", "x");
  REQUIRE_FALSE(blocked);
  CHECK(blocked.error().code == RefusalCode::FileUnwritable);
  CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 2);
}
