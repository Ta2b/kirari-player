// The private file of the list tokens (private_file.h): reserved to the user, replaced whole, a link kept,
// the scratch files of a hard stop removed.
#include "app/play/system/private_file.h"

#include <cerrno>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

std::string read(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

int entries(const fs::path& dir) {
  int count = 0;
  for ([[maybe_unused]] const auto& entry : fs::directory_iterator(dir)) ++count;
  return count;
}

}  // namespace

TEST_CASE("private file: written whole, reserved to the user, no scratch left", "[private-file]") {
  const kirari::test::ScratchDir dir("private-file");
  const fs::path file = dir / "list-accounts.tsv";
  REQUIRE(write_private_file(file, "anilist\tT\n"));
  REQUIRE(write_private_file(file, "anilist\tU\n"));
  CHECK(read(file) == "anilist\tU\n");
  CHECK(entries(dir.path()) == 1);
#if !defined(_WIN32)
  const fs::perms perms = fs::status(file).permissions();
  CHECK((perms & (fs::perms::group_all | fs::perms::others_all)) == fs::perms::none);
#endif
}

TEST_CASE("private file: a symbolic link stays a link (D33-02)", "[private-file]") {
  const kirari::test::ScratchDir dir("private-link");
  const fs::path real = dir / "dotfiles" / "list-accounts.tsv";
  REQUIRE(write_private_file(real, "a\n"));
  std::error_code linked;
  fs::create_symlink(fs::path("dotfiles") / "list-accounts.tsv", dir / "list-accounts.tsv", linked);
  if (linked) SKIP("symbolic links refused here: " << linked.message());
  REQUIRE(write_private_file(dir / "list-accounts.tsv", "b\n"));
  CHECK(fs::is_symlink(dir / "list-accounts.tsv"));
  CHECK(read(real) == "b\n");
}

TEST_CASE("private file: the scratch files of a hard stop are removed (D57-09)", "[private-file]") {
  const kirari::test::ScratchDir dir("private-orphans");
  const fs::path old_scratch = dir / ".list-accounts.tsv.0123456789abcdef.tmp";
  const fs::path fresh_scratch = dir / ".list-accounts.tsv.fedcba9876543210.tmp";
  for (const fs::path& file : {old_scratch, fresh_scratch}) std::ofstream(file) << "token";
  fs::last_write_time(old_scratch, fs::file_time_type::clock::now() - std::chrono::hours(2));
  REQUIRE(write_private_file(dir / "list-accounts.tsv", "x\n"));
  CHECK_FALSE(fs::exists(old_scratch));
  CHECK(fs::exists(fresh_scratch));  // another writer may be writing it right now
}

#ifndef _WIN32
TEST_CASE("private file: a failure says why (E33-05)", "[private-file]") {
  const kirari::test::ScratchDir dir("private-file-cause");
  // A folder that is a file: the system's cause goes into the refusal, for both writes.
  std::ofstream(dir / "not-a-folder") << "x";
  const std::string cause = std::generic_category().message(ENOTDIR);
  const auto file = write_private_file(dir / "not-a-folder" / "tokens.toml", "secret");
  REQUIRE_FALSE(file);
  CHECK(file.error().detail.contains(cause));
  const auto scratch = write_private_scratch(dir / "not-a-folder" / "scratch", "secret");
  REQUIRE_FALSE(scratch);
  CHECK(scratch.error().detail.contains(cause));
  CHECK(scratch.error().code == kirari::RefusalCode::FileUnwritable);
}
#endif
