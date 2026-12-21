// The neighbouring episode: natural name order, video extensions only, list ends.
#include "app/play/session/episodes.h"

#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/session/folder_scan.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Natural order: numbers count by their value, case does not", "[app][episodes]") {
  CHECK(natural_compare("ep2.mkv", "ep10.mkv") < 0);
  CHECK(natural_compare("ep10.mkv", "ep2.mkv") > 0);
  CHECK(natural_compare("Ep02.mkv", "ep2.mkv") == 0);
  CHECK(natural_compare("a.mkv", "B.mkv") < 0);
  CHECK(natural_compare("ep1", "ep1b") < 0);
}

TEST_CASE("Neighbouring episode: next, previous, and nothing at the end", "[app][episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* name : {"Show - 2.mkv", "Show - 10.mkv", "Show - 1.MKV", "Show - 1.srt", "notes.txt"})
    std::ofstream(dir / name) << "x";

  CHECK(sibling_episode(dir / "Show - 1.MKV", 1) == dir / "Show - 2.mkv");
  CHECK(sibling_episode(dir / "Show - 2.mkv", 1) == dir / "Show - 10.mkv");
  CHECK(sibling_episode(dir / "Show - 10.mkv", -1) == dir / "Show - 2.mkv");
  CHECK_FALSE(sibling_episode(dir / "Show - 10.mkv", 1));
  CHECK_FALSE(sibling_episode(dir / "Show - 1.MKV", -1));
  CHECK_FALSE(sibling_episode(dir / "absent.mkv", 1));
  std::filesystem::remove_all(dir);
}

TEST_CASE("Neighbouring episode: a Mac's AppleDouble file is not an episode (F25-09)", "[app][episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-appledouble";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* name : {"Show - 01.mkv", "Show - 02.mkv", "._Show - 02.mkv"})
    std::ofstream(dir / name) << "x";
  CHECK(sibling_episode(dir / "Show - 01.mkv", 1) == dir / "Show - 02.mkv");
  std::filesystem::remove_all(dir);
}

TEST_CASE("Neighbouring episode: 12 before 12.5, extras apart, a single version (P3.81)", "[app][episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-p381";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* name : {"Show - 12.mkv", "Show - 12.5.mkv", "Show - 13.mkv", "Show - 13v2.mkv",
                           "Show - 14.mkv", "Show - NCOP1.mkv", "Show - NCED1.mkv"})
    std::ofstream(dir / name) << "x";
  CHECK(sibling_episode(dir / "Show - 12.mkv", 1) == dir / "Show - 12.5.mkv");
  CHECK(sibling_episode(dir / "Show - 12.5.mkv", 1) == dir / "Show - 13v2.mkv");  // the v2, only once
  CHECK(sibling_episode(dir / "Show - 13v2.mkv", 1) == dir / "Show - 14.mkv");
  CHECK(sibling_episode(dir / "Show - 13.mkv", 1) == dir / "Show - 14.mkv");
  CHECK(sibling_episode(dir / "Show - 14.mkv", -1) == dir / "Show - 13v2.mkv");
  CHECK_FALSE(sibling_episode(dir / "Show - 14.mkv", 1));  // no NCOP after the end
  CHECK(sibling_episode(dir / "Show - NCED1.mkv", 1) == dir / "Show - NCOP1.mkv");
  std::filesystem::remove_all(dir);
}

TEST_CASE(
    "Neighbouring episode: an extras word in an episode title does not take it out of the list (A13-03)",
    "[app][episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-a1303";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* name :
       {"Soma - 04 - The Dessert.mkv", "Soma - 05 - The Menu.mkv", "Soma - 06 - The Duel.mkv",
        "Soma - PV 01.mkv", "Soma (2015) - Menu.mkv", "Soma Vol 1 Menu.mkv"})
    std::ofstream(dir / name) << "x";
  CHECK(sibling_episode(dir / "Soma - 04 - The Dessert.mkv", 1) == dir / "Soma - 05 - The Menu.mkv");
  CHECK(sibling_episode(dir / "Soma - 05 - The Menu.mkv", 1) == dir / "Soma - 06 - The Duel.mkv");
  CHECK_FALSE(
      sibling_episode(dir / "Soma - 06 - The Duel.mkv", 1));  // the PV, the year and the volume: extras
  std::filesystem::remove_all(dir);
}

TEST_CASE("Neighbouring episode: an extra stuck to its number is not an episode (C13-01)",
          "[app][episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-c1301";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* name : {"Show - 11.mkv", "Show - 12.mkv", "Show - CM01.mkv", "Show - PV01.mkv",
                           "Show - Menu01.mkv", "Show - Trailer2.mkv", "Show - CMYK.mkv"})
    std::ofstream(dir / name) << "x";
  // After the last episode, chaining stops instead of opening the commercials and the menus. A word that
  // starts like an extra without being one ("CMYK") stays a title.
  CHECK(sibling_episode(dir / "Show - 12.mkv", 1) == dir / "Show - CMYK.mkv");
  std::filesystem::remove(dir / "Show - CMYK.mkv");
  CHECK_FALSE(sibling_episode(dir / "Show - 12.mkv", 1));
  CHECK(sibling_episode(dir / "Show - CM01.mkv", 1) == dir / "Show - Menu01.mkv");  // from extra to extra
  std::filesystem::remove_all(dir);
}

TEST_CASE("Neighbouring episode: a folder past the scan cap names no wrong neighbour (D50-10)",
          "[app][episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-d5010";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (std::size_t i = 0; i <= kMaxScannedEntries; ++i)
    std::ofstream(dir / std::format("{:05}.mkv", i)) << "";
  CHECK_FALSE(sibling_episode(dir / "00010.mkv", 1).has_value());
  std::filesystem::remove_all(dir);
}

TEST_CASE("Neighbouring episode: two releases of one episode differ only by their trailing groups",
          "[app][episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-crc";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* name :
       {"[Group] Show - 05 [1080p][BBBB2222].mkv", "[Group] Show - 05v2 [1080p][CCCC3333].mkv",
        "[Group] Show - 06 [1080p][DDDD4444].mkv", "Other [05][1080p].mkv", "Other [06][1080p].mkv"})
    std::ofstream(dir / name) << "x";
  CHECK(sibling_episode(dir / "[Group] Show - 05 [1080p][BBBB2222].mkv", 1) ==
        dir / "[Group] Show - 06 [1080p][DDDD4444].mkv");
  CHECK(sibling_episode(dir / "[Group] Show - 06 [1080p][DDDD4444].mkv", -1) ==
        dir / "[Group] Show - 05v2 [1080p][CCCC3333].mkv");
  // The number in its own brackets stays in the key.
  CHECK(sibling_episode(dir / "Other [05][1080p].mkv", 1) == dir / "Other [06][1080p].mkv");
  std::filesystem::remove_all(dir);
}

TEST_CASE("Neighbouring episode: mixed fansub groups follow the episode numbers (E25-01)",
          "[app][episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-e2501";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* name : {"[A] Show - 01.mkv", "[B] Show - 02.mkv", "[A] Show - 03.mkv", "Show S01E04.mkv"})
    std::ofstream(dir / name) << "x";
  CHECK(sibling_episode(dir / "[A] Show - 01.mkv", 1) == dir / "[B] Show - 02.mkv");
  CHECK(sibling_episode(dir / "[B] Show - 02.mkv", 1) == dir / "[A] Show - 03.mkv");
  CHECK(sibling_episode(dir / "[A] Show - 03.mkv", 1) == dir / "Show S01E04.mkv");
  CHECK_FALSE(sibling_episode(dir / "Show S01E04.mkv", 1));
  CHECK(sibling_episode(dir / "Show S01E04.mkv", -1) == dir / "[A] Show - 03.mkv");
  CHECK(sibling_episode(dir / "[A] Show - 03.mkv", -1) == dir / "[B] Show - 02.mkv");
  CHECK(sibling_episode(dir / "[B] Show - 02.mkv", -1) == dir / "[A] Show - 01.mkv");
  std::filesystem::remove_all(dir);
}

TEST_CASE("Neighbouring episode: one episode from two groups is played once, the same group first (E25-01)",
          "[app][episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-e2501-copies";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* name : {"[A] Show - 01.mkv", "[B] Show - 01.mkv", "[A] Show - 02.mkv", "[B] Show - 02.mkv",
                           "[B] Show - 02.5.mkv", "[B] Show - 03.mkv"})
    std::ofstream(dir / name) << "x";
  CHECK(sibling_episode(dir / "[B] Show - 01.mkv", 1) == dir / "[B] Show - 02.mkv");
  CHECK(sibling_episode(dir / "[A] Show - 01.mkv", 1) == dir / "[A] Show - 02.mkv");
  CHECK(sibling_episode(dir / "[A] Show - 02.mkv", 1) == dir / "[B] Show - 02.5.mkv");
  CHECK(sibling_episode(dir / "[B] Show - 02.5.mkv", 1) == dir / "[B] Show - 03.mkv");
  CHECK(sibling_episode(dir / "[B] Show - 03.mkv", -1) == dir / "[B] Show - 02.5.mkv");
  CHECK(sibling_episode(dir / "[A] Show - 02.mkv", -1) == dir / "[A] Show - 01.mkv");
  std::filesystem::remove_all(dir);
}

TEST_CASE("Natural order: full-width digits read as numbers (A13-04)", "[app][episodes]") {
  CHECK(natural_compare("第２話", "第１０話") < 0);
  CHECK(natural_compare("第１０話", "第２話") > 0);
  CHECK(natural_compare("第０２話", "第2話") == 0);
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-a1304";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* name : {"第１話.mkv", "第２話.mkv", "第１０話.mkv"})
    std::ofstream(dir / std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(name)))) << "x";
  const auto next = sibling_episode(dir / std::filesystem::path(u8"第１話.mkv"), 1);
  REQUIRE(next);
  CHECK(next->filename() == std::filesystem::path(u8"第２話.mkv"));
  std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace kirari::app::play
