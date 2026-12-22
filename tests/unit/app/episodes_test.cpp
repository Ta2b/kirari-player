// The neighbouring episode: natural name order, video extensions only, list ends.
#include "app/play/session/episodes.h"

#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <string>
#include <system_error>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/session/folder_scan.h"

namespace kirari::app::play {
namespace {

// A folder of videos named without their extension, and the names played one after the other from one of
// them.
struct Shelf {
  std::filesystem::path dir;

  Shelf(const char* name, std::initializer_list<const char*> videos)
      : dir(kirari::test::scratch_root() / "kirari-episodes" / name) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    for (const char* video : videos) std::ofstream(dir / (std::string(video) + ".mkv")) << "x";
  }
  ~Shelf() {
    std::error_code error;
    std::filesystem::remove_all(dir, error);
  }
  Shelf(const Shelf&) = delete;
  Shelf& operator=(const Shelf&) = delete;

  std::vector<std::string> played(const char* first, int direction = 1) const {
    std::vector<std::string> names{first};
    for (auto next = sibling_episode(dir / (names.back() + ".mkv"), direction); next && names.size() < 20;
         next = sibling_episode(*next, direction))
      names.push_back(next->stem().string());
    return names;
  }
};
using Names = std::vector<std::string>;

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

TEST_CASE("Neighbouring episode: the specials of season 0 are a list of their own", "[app][episodes]") {
  const Shelf shelf(
      "specials", {"Show.S00E01", "Show.S00E02", "Show.S01E01", "Show.S01E02", "Show.S02E01", "Show - SP03"});
  CHECK(shelf.played("Show.S01E01") == Names{"Show.S01E01", "Show.S01E02", "Show.S02E01"});
  CHECK(shelf.played("Show.S02E01", -1) == Names{"Show.S02E01", "Show.S01E02", "Show.S01E01"});
  CHECK(shelf.played("Show.S00E01") == Names{"Show.S00E01", "Show.S00E02", "Show - SP03"});
  CHECK(shelf.played("Show.S00E01", -1) == Names{"Show.S00E01"});
}

TEST_CASE("Neighbouring episode: the number in brackets, the title holds another one", "[app][episodes]") {
  const Shelf shelf("brackets", {"[VCB-Studio] Mob Psycho 100 [01][Ma10p_1080p][x265_flac]",
                                 "[VCB-Studio] Mob Psycho 100 [02][Ma10p_1080p][x265_flac]",
                                 "[VCB-Studio] Mob Psycho 100 [03][Ma10p_1080p][x265_flac]",
                                 "[VCB-Studio] Mob Psycho 100 [Menu01][Ma10p_1080p][x265_flac]",
                                 "[VCB-Studio] Mob Psycho 100 [PV01][Ma10p_1080p][x265_flac]",
                                 "[VCB-Studio] Mob Psycho 100 [SP01][Ma10p_1080p][x265_flac]"});
  CHECK(shelf.played("[VCB-Studio] Mob Psycho 100 [01][Ma10p_1080p][x265_flac]") ==
        Names{"[VCB-Studio] Mob Psycho 100 [01][Ma10p_1080p][x265_flac]",
              "[VCB-Studio] Mob Psycho 100 [02][Ma10p_1080p][x265_flac]",
              "[VCB-Studio] Mob Psycho 100 [03][Ma10p_1080p][x265_flac]"});
  CHECK(shelf.played("[VCB-Studio] Mob Psycho 100 [02][Ma10p_1080p][x265_flac]", -1) ==
        Names{"[VCB-Studio] Mob Psycho 100 [02][Ma10p_1080p][x265_flac]",
              "[VCB-Studio] Mob Psycho 100 [01][Ma10p_1080p][x265_flac]"});
}

TEST_CASE("Neighbouring episode: two versions of a series, told apart by their year", "[app][episodes]") {
  const Shelf two("years", {"Fruits Basket (2001) - 01", "Fruits Basket (2001) - 02",
                            "Fruits Basket (2019) - 01", "Fruits Basket (2019) - 02"});
  CHECK(two.played("Fruits Basket (2001) - 01") ==
        Names{"Fruits Basket (2001) - 01", "Fruits Basket (2001) - 02", "Fruits Basket (2019) - 01",
              "Fruits Basket (2019) - 02"});
  // A single version, whose year only one group writes.
  const Shelf one("year", {"[A] Dororo (2019) - 01", "[B] Dororo - 02", "[A] Dororo (2019) - 03"});
  CHECK(one.played("[A] Dororo (2019) - 01") ==
        Names{"[A] Dororo (2019) - 01", "[B] Dororo - 02", "[A] Dororo (2019) - 03"});
}

TEST_CASE("Neighbouring episode: episode 00 opens the series", "[app][episodes]") {
  const Shelf shelf("zero", {"Fate Strange Fake - 00", "Fate Strange Fake - 01", "Fate Strange Fake - 02"});
  CHECK(shelf.played("Fate Strange Fake - 00") ==
        Names{"Fate Strange Fake - 00", "Fate Strange Fake - 01", "Fate Strange Fake - 02"});
}

TEST_CASE("Neighbouring episode: a file of two episodes, then the third", "[app][episodes]") {
  const Shelf shelf("double", {"Show.S01E01E02.1080p", "Show.S01E03.1080p", "Show.S01E04-E05.1080p"});
  CHECK(shelf.played("Show.S01E01E02.1080p") ==
        Names{"Show.S01E01E02.1080p", "Show.S01E03.1080p", "Show.S01E04-E05.1080p"});
  // The same episodes from another group, one by one: never played twice.
  const Shelf mixed("double-mixed",
                    {"[A] Show - 01-02", "[A] Show - 03", "[B] Show - 01", "[B] Show - 02", "[B] Show - 03"});
  CHECK(mixed.played("[A] Show - 01-02") == Names{"[A] Show - 01-02", "[A] Show - 03"});
  CHECK(mixed.played("[A] Show - 03", -1) == Names{"[A] Show - 03", "[A] Show - 01-02"});
  CHECK(mixed.played("[B] Show - 01") == Names{"[B] Show - 01", "[B] Show - 02", "[B] Show - 03"});
  CHECK(mixed.played("[B] Show - 03", -1) == Names{"[B] Show - 03", "[B] Show - 02", "[B] Show - 01"});
}

TEST_CASE("Neighbouring episode: a number in the title of an episode", "[app][episodes]") {
  const Shelf first("first", {"02 - Beta", "03 - The 7 Blades", "04 - Delta"});
  CHECK(first.played("02 - Beta") == Names{"02 - Beta", "03 - The 7 Blades", "04 - Delta"});
  const Shelf after("after", {"Naruto 02 - Kakashi", "Naruto 03 - Room 10", "Naruto 04 - Zabuza"});
  CHECK(after.played("Naruto 02 - Kakashi") ==
        Names{"Naruto 02 - Kakashi", "Naruto 03 - Room 10", "Naruto 04 - Zabuza"});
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
