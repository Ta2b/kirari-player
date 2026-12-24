// The neighbouring episode: natural name order, video extensions only, list ends.
#include "app/play/session/episodes.h"

#include <array>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/session/folder_scan.h"

namespace kirari::app::play {
namespace {

// The neighbour that way: +1 the next one, -1 the previous one.
std::optional<std::filesystem::path> sibling_episode(const std::filesystem::path& current, int direction) {
  const EpisodesBeside beside = episodes_beside(current);
  return direction > 0 ? beside.next : beside.previous;
}

// A folder of videos named without their extension, and the names played one after the other from one of
// them.
struct Shelf {
  std::filesystem::path dir;

  Shelf(const char* name, const std::vector<std::string>& videos)
      : dir(kirari::test::scratch_root() / "kirari-episodes" / name) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    for (const std::string& video : videos) std::ofstream(dir / (video + ".mkv")) << "x";
  }
  ~Shelf() {
    std::error_code error;
    std::filesystem::remove_all(dir, error);
  }
  Shelf(const Shelf&) = delete;
  Shelf& operator=(const Shelf&) = delete;

  std::vector<std::string> played(const std::string& first, int direction = 1) const {
    std::vector<std::string> names{first};
    for (auto next = sibling_episode(dir / (names.back() + ".mkv"), direction); next && names.size() < 40;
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

TEST_CASE("Neighbouring episode: a theme or an extra written otherwise is not an episode",
          "[app][episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-extras";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const auto touch = [&](const char* name) { std::ofstream(dir / name) << "x"; };
  touch("Show - 12.mkv");
  for (const char* name :
       {"Show - Clean Opening.mkv", "Show - Textless Ending.mkv", "Show - Clean ED2.mkv", "Show - OP01.mkv",
        "Show - ED01.mkv", "Show ED2 [1080p].mkv", "Show - OP 1.mkv", "Show - Extra 1.mkv", "Extra1.mkv"}) {
    INFO(name);
    touch(name);
    CHECK_FALSE(sibling_episode(dir / "Show - 12.mkv", 1));
    CHECK(sibling_episode(dir / name, -1) != dir / "Show - 12.mkv");
    std::filesystem::remove(dir / name);
  }
  // The same words in a title.
  for (const char* name : {"Show - 13 - Clean Opening.mkv", "Show - Clean Freak.mkv", "Show - Opening.mkv",
                           "Show - Ed and Al.mkv"}) {
    INFO(name);
    touch(name);
    CHECK(sibling_episode(dir / "Show - 12.mkv", 1) == dir / name);
    std::filesystem::remove(dir / name);
  }
  touch("Fate Extra - 05.mkv");
  touch("Fate Extra - 06.mkv");
  CHECK(sibling_episode(dir / "Fate Extra - 05.mkv", 1) == dir / "Fate Extra - 06.mkv");
  touch("Fate Extra 07.mkv");
  CHECK(sibling_episode(dir / "Fate Extra - 06.mkv", 1) == dir / "Fate Extra 07.mkv");
  std::filesystem::remove_all(dir);
}

TEST_CASE("Neighbouring episode: an extra's word after an episode's mark is in its title",
          "[app][episodes]") {
  for (const Names& all : {Names{"Show S01E03", "Show S01E04 - Extra 1", "Show S01E05"},
                           Names{"Show S02E01", "Show S02E02 - Op 3", "Show S02E03"},
                           Names{"Show S01E01", "Show S01E02 - Clean Ending", "Show S01E03"},
                           Names{"Show EP01", "Show EP02 - The Menu", "Show EP03"},
                           Names{"Show E01", "Show E02 - Preview", "Show E03"},
                           Names{"Show 1x01", "Show 1x02 - Trailer 1", "Show 1x03"},
                           Names{"Show - 01v2", "Show - 02v2 - Extra 1", "Show - 03v2"},
                           Names{"Show - 05A", "Show - 05B - Extra 1", "Show - 06"},
                           Names{"Show S00E01 - Prologue", "Show S00E02 - Extra 1", "Show S00E03"}}) {
    INFO(all[1]);
    const Shelf shelf("extra-word-title", all);
    CHECK(shelf.played(all.front()) == all);
    CHECK(shelf.played(all.back(), -1) == Names(all.rbegin(), all.rend()));
  }
  // Right after the mark, it is the extra of that episode.
  const Shelf preview("extra-word-preview", {"Show Ep01", "Show Ep01 Preview (Uncut)", "Show Ep02"});
  CHECK(preview.played("Show Ep01") == Names{"Show Ep01", "Show Ep02"});
  CHECK(preview.played("Show Ep01 Preview (Uncut)") == Names{"Show Ep01 Preview (Uncut)"});
  // A season is not an episode.
  const Shelf shelf("extra-word-season", {"Show S2 - 12", "Show S2 - Extra 1", "Show S2 Menu 2"});
  CHECK(shelf.played("Show S2 - 12") == Names{"Show S2 - 12"});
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

// One way to join the season and the episode, and the name it gives.
struct Joined {
  const char* what;
  std::string (*name)(int season, int episode);
};

// The end of the last episode of a series starts nothing of another one; N still opens it.
TEST_CASE("Neighbouring episode: continuous playback stays in the series", "[app][episodes]") {
  struct Pair {
    const char* from;
    const char* to;  // the next file of the folder
    bool goes_on = false;
  };
  int folder = 0;
  for (const Pair& pair : {
           Pair{"Akira Quest - 11", "Akira Quest - 12", true},
           Pair{"[A] Akira Quest - 11 [1080p]", "[B] Akira.Quest.S01E12", true},
           Pair{"Akira Quest - 12", "Banana Fish - 01"},
           Pair{"[A] Frieren - 05 [1080p]", "[A] Oshi no Ko - 05 [1080p]"},
           // The next season, and the sequels that keep the title.
           Pair{"Akira Quest S01E12", "Akira Quest S02E01", true},
           Pair{"Overlord - 13", "Overlord II - 01", true},
           Pair{"Dragon Ball - 153", "Dragon Ball Z - 01", true},
           Pair{"ドラゴンボール - 153", "ドラゴンボール超 - 01", true},
           Pair{"ドラゴンボール - 153", "ドラゴンボールZ - 01", true},
           Pair{"K - 13", "Kanon - 01"},
           Pair{"Overlord II - 13", "Overlord III - 01", true},
           Pair{"Gintama - 201", "Gintama° - 01", true},
           Pair{"进击的巨人 第一季 - 25", "进击的巨人 第二季 - 01", true},
           Pair{"Haikyuu!! Second Season - 25", "Haikyuu!! Third Season - 01", true},
           Pair{"Strike Witches 2 - 12", "Strike Witches 3 - 01", true},
           Pair{"Akira Quest Part 2 - 12", "Akira Quest Part 3 - 01", true},
           Pair{"Shingeki no Kyojin Season 3 Part 2 - 10", "Shingeki no Kyojin The Final Season - 01", true},
           // Two arcs of one series.
           Pair{"Kimetsu no Yaiba - Mugen Ressha-hen - 07", "Kimetsu no Yaiba - Yuukaku-hen - 01", true},
           // Two versions of a series.
           Pair{"Hunter x Hunter (1999) - 62", "Hunter x Hunter (2011) - 01"},
           // The years that go up within a series.
           Pair{"One Piece Movie 01 (2000)", "One Piece Movie 02 (2001)", true},
           Pair{"Sousou no Frieren - 16 [2023]", "Sousou no Frieren - 17 [2024]", true},
           Pair{"Mushoku Tensei (2021) S01E23", "Mushoku Tensei (2023) S02E01", true},
           Pair{"Overlord (2015) - 13", "Overlord II (2018) - 01", true},
           Pair{"Evangelion 3.33 You Can (Not) Redo (2012)", "Evangelion 3.0+1.11 Thrice Upon a Time (2021)",
                true},
           // A number read in the title: a date, the episode itself.
           Pair{"202310062300010001-葬送のフリーレン 第5話", "202310132300010001-葬送のフリーレン 第6話",
                true},
           Pair{"2023-10-06 Sousou no Frieren - 05", "2023-10-13 Sousou no Frieren - 06", true},
           Pair{"1 Mob Psycho 100", "2 Mob Psycho 100", true},
           Pair{"Bocchi the Rock 01 1080p HEVC 10 bit", "Bocchi the Rock 02 1080p HEVC 10 bit", true},
           Pair{"86 - 23", "91 Days - 01"},
           // Two spellings, by two groups.
           Pair{"DAN.DA.DAN.S01E05", "[SubsPlease] Dandadan - 06", true},
           // The film of the series, and another one.
           Pair{"Akira Quest - 12", "Akira Quest The Movie", true},
           Pair{"Akira Quest - 12", "Your Name (2016)"},
           Pair{"Akira (1988)", "Banana Fish - 01"},
           // Nothing tells of names without a number.
           Pair{"Holidays, the beach", "Holidays, the mountain", true},
           Pair{"Akira (1988)", "Your Name (2016)", true},
       }) {
    INFO(pair.from << " then " << pair.to);
    const Shelf shelf(std::format("goes-on-{}", ++folder).c_str(), {pair.from, pair.to});
    const EpisodesBeside beside = episodes_beside(shelf.dir / (std::string(pair.from) + ".mkv"));
    CHECK(beside.next == shelf.dir / (std::string(pair.to) + ".mkv"));
    CHECK(beside.goes_on == pair.goes_on);
    CHECK_FALSE(episodes_beside(shelf.dir / (std::string(pair.to) + ".mkv")).goes_on);
  }
}

TEST_CASE("Neighbouring episode: the videos opened together follow each other", "[app][episodes]") {
  const Shelf shelf("together", {"Akira Quest - 11", "Akira Quest - 12", "Banana Fish - 01", "Zeta - 03"});
  const auto beside = [&](const char* name, const std::vector<std::filesystem::path>& together) {
    return episodes_beside(shelf.dir / name, together);
  };
  const std::vector<std::filesystem::path> chosen{shelf.dir / "Zeta - 03.mkv",
                                                  shelf.dir / "Akira Quest - 11.mkv"};
  // The series goes on first, then the next one chosen, over another series.
  CHECK(beside("Akira Quest - 11.mkv", chosen).next == shelf.dir / "Akira Quest - 12.mkv");
  CHECK(beside("Akira Quest - 12.mkv", chosen).next == shelf.dir / "Zeta - 03.mkv");
  CHECK(beside("Akira Quest - 12.mkv", chosen).goes_on);
  CHECK(beside("Akira Quest - 12.mkv", {}).next == shelf.dir / "Banana Fish - 01.mkv");
  CHECK_FALSE(beside("Akira Quest - 12.mkv", {}).goes_on);
  CHECK_FALSE(beside("Zeta - 03.mkv", chosen).next);
  // Going back before a video opened alone does not come to it by itself.
  const std::vector<std::filesystem::path> alone{shelf.dir / "Zeta - 03.mkv"};
  CHECK(beside("Akira Quest - 12.mkv", alone).next == shelf.dir / "Banana Fish - 01.mkv");
  CHECK_FALSE(beside("Akira Quest - 12.mkv", alone).goes_on);
}

// Its version is read, and its group is the whole name.
TEST_CASE("Neighbouring episode: a name all in brackets with a version", "[app][episodes]") {
  const Shelf shelf("bracketed-version", {"[Akira Quest_01v2]", "Akira Quest - 02"});
  CHECK(episodes_beside(shelf.dir / "[Akira Quest_01v2].mkv").next == shelf.dir / "Akira Quest - 02.mkv");
}

TEST_CASE("Neighbouring episode: the arcs of a series under their own titles", "[app][episodes]") {
  const std::vector<std::string> arcs{"Kimetsu no Yaiba Mugen Ressha-hen - 07",
                                      "Kimetsu no Yaiba Yuukaku-hen - 01"};
  const auto goes_on = [](const std::filesystem::path& dir) {
    return episodes_beside(dir / "Kimetsu no Yaiba Mugen Ressha-hen - 07.mkv").goes_on;
  };
  // The names alone do not tell them from two series that begin alike.
  const Shelf alone("arcs-alone", arcs);
  CHECK_FALSE(goes_on(alone.dir));
  // The folder holds the series.
  std::vector<std::string> with_series = arcs;
  with_series.emplace_back("[A] Kimetsu no Yaiba - 26 [1080p]");
  const Shelf beside("arcs-beside", with_series);
  CHECK(goes_on(beside.dir));
  // The folder has its name.
  const Shelf named("arcs-named", {});
  const std::filesystem::path dir = named.dir / "[A] Kimetsu no Yaiba (2019) [1080p]";
  std::filesystem::create_directory(dir);
  for (const std::string& arc : arcs) std::ofstream(dir / (arc + ".mkv")) << "x";
  CHECK(goes_on(dir));
}

TEST_CASE("Neighbouring episode: season and number joined by a dash", "[app][episodes]") {
  static constexpr std::array kNames = {
      Joined{"Show 1-05", [](int s, int e) { return std::format("Show {}-{:02}", s, e); }},
      Joined{"Show 1-5", [](int s, int e) { return std::format("Show {}-{}", s, e); }},
      Joined{"Show 01-05", [](int s, int e) { return std::format("Show {:02}-{:02}", s, e); }},
      Joined{"Show - 1-05 - Name", [](int s, int e) { return std::format("Show - {}-{:02} - Name", s, e); }},
      Joined{"Show - 01-05 - Name",
             [](int s, int e) { return std::format("Show - {:02}-{:02} - Name", s, e); }},
      Joined{"Show Season 1-05", [](int s, int e) { return std::format("Show Season {}-{:02}", s, e); }},
      Joined{"Show [1-05]", [](int s, int e) { return std::format("[Group] Show [{}-{:02}][1080p]", s, e); }},
      Joined{"1-05", [](int s, int e) { return std::format("{}-{:02}", s, e); }},
      Joined{"01-05", [](int s, int e) { return std::format("{:02}-{:02}", s, e); }},
  };
  for (const Joined& joined : kNames) {
    INFO(joined.what);
    Names all;
    for (int season = 1; season <= 2; ++season)
      for (int episode = 1; episode <= 12; ++episode) all.push_back(joined.name(season, episode));
    const Shelf shelf("season-dash", all);
    CHECK(shelf.played(all.front()) == all);
    CHECK(shelf.played(all.back(), -1) == Names(all.rbegin(), all.rend()));
  }
  const Shelf recap("season-dash-recap", {"Show 1-12", "Show 1-12.5", "Show 2-01"});
  CHECK(recap.played("Show 1-12") == Names{"Show 1-12", "Show 1-12.5", "Show 2-01"});
  // The specials of season 0 stay apart, and the other groups' files take their place.
  const Shelf mixed("season-dash-mixed", {"Show 0-01", "Show 0-02", "[A] Show 1-09", "[B] Show S01E10",
                                          "[A] Show 1-10", "[A] Show 1-11", "[B] Show S02E01"});
  CHECK(mixed.played("[A] Show 1-09") ==
        Names{"[A] Show 1-09", "[A] Show 1-10", "[A] Show 1-11", "[B] Show S02E01"});
  CHECK(mixed.played("Show 0-01") == Names{"Show 0-01", "Show 0-02"});
}

TEST_CASE("Neighbouring episode: a number out of the total of the season", "[app][episodes]") {
  Names all;
  for (int episode = 1; episode <= 24; ++episode) all.push_back(std::format("Show {:02}-24", episode));
  const Shelf shelf("total", all);
  CHECK(shelf.played(all.front()) == all);
  CHECK(shelf.played(all.back(), -1) == Names(all.rbegin(), all.rend()));
  // Another group writes the number alone: the same episodes, played once.
  const Shelf mixed("total-mixed", {"[A] Show - 01-03", "[A] Show - 02-03", "[A] Show - 03-03",
                                    "[B] Show - 02", "[B] Show - 04"});
  CHECK(mixed.played("[A] Show - 01-03") ==
        Names{"[A] Show - 01-03", "[A] Show - 02-03", "[A] Show - 03-03", "[B] Show - 04"});
  // The season written beside the number stays.
  const Shelf seasons("total-seasons",
                      {"Show S1 01-02", "Show S1 02-02", "Show S2 01-03", "Show S2 02-03", "Show S2 03-03"});
  CHECK(seasons.played("Show S1 01-02") ==
        Names{"Show S1 01-02", "Show S1 02-02", "Show S2 01-03", "Show S2 02-03", "Show S2 03-03"});
}

TEST_CASE("Neighbouring episode: files of two episodes named by their numbers alone", "[app][episodes]") {
  const Shelf padded("ranges", {"Show 01-02", "Show 03-04", "Show 05", "Show 06-07", "Show 08-09"});
  CHECK(padded.played("Show 01-02") ==
        Names{"Show 01-02", "Show 03-04", "Show 05", "Show 06-07", "Show 08-09"});
  const Shelf bare("ranges-bare",
                   {"Show 1-2", "Show 3-4", "Show 5-6", "Show 7-8", "Show 9-10", "Show 11-12"});
  CHECK(bare.played("Show 1-2") ==
        Names{"Show 1-2", "Show 3-4", "Show 5-6", "Show 7-8", "Show 9-10", "Show 11-12"});
  const Shelf batches("batches", {"[A] Show 01-12 batch", "[B] Show 01-12 batch", "[A] Show 13-24 batch",
                                  "[A] Show 25", "[B] Show 13"});
  CHECK(batches.played("[A] Show 01-12 batch") ==
        Names{"[A] Show 01-12 batch", "[A] Show 13-24 batch", "[A] Show 25"});
}

TEST_CASE("Neighbouring episode: a number in the title of an episode", "[app][episodes]") {
  const Shelf first("first", {"02 - Beta", "03 - The 7 Blades", "04 - Delta"});
  CHECK(first.played("02 - Beta") == Names{"02 - Beta", "03 - The 7 Blades", "04 - Delta"});
  const Shelf after("after", {"Naruto 02 - Kakashi", "Naruto 03 - Room 10", "Naruto 04 - Zabuza"});
  CHECK(after.played("Naruto 02 - Kakashi") ==
        Names{"Naruto 02 - Kakashi", "Naruto 03 - Room 10", "Naruto 04 - Zabuza"});
}

TEST_CASE("Neighbouring episode: the number first, a title that ends with another one", "[app][episodes]") {
  const std::vector<Names> folders{
      {"11 - Toys in the Attic", "12 - Jupiter Jazz 1", "13 - Jupiter Jazz 2", "14 - Bohemian Rhapsody"},
      {"12 - Jupiter Jazz 1", "13 - Jupiter Jazz 2"},
      {"002 - My Name is Konohamaru", "003 - Team 7", "004 - Pass or Fail"},
      {"23 - The Long Night", "24 - Apollo 13", "25 - The Return"},
      {"11 - Prologue [1080p]", "12 - Agent 47 [1080p]", "13 - Epilogue [1080p]"},
      {"101 - Arrival VOSTFR", "102 - Zone 51 VOSTFR", "103 - Departure VOSTFR"},
      {"Naruto 011 - Haku", "Naruto 012 - Room 10", "Naruto 013 - Zabuza"},
      {"11 - The Duel", "12 - 7 Blades", "13 - The Return"},
      {"11 - The Duel [10][1080p]", "12 - The Return [10][1080p]", "13 - The End [10][1080p]"},
  };
  for (const Names& all : folders) {
    INFO(all.front());
    const Shelf shelf("title-ends-with-number", all);
    CHECK(shelf.played(all.front()) == all);
    CHECK(shelf.played(all.back(), -1) == Names(all.rbegin(), all.rend()));
  }
  // The recap between two episodes is not the episode it follows.
  const std::vector<Names> recaps{
      {"11 - Toys in the Attic", "12 - Jupiter Jazz 1", "12.5 - Recap", "13 - Jupiter Jazz 2",
       "14 - Bohemian Rhapsody"},
      {"11 - Toys in the Attic", "12 - Jupiter Jazz 1", "12.5 - Digest 2", "13 - Jupiter Jazz 2",
       "14 - Bohemian Rhapsody"},
  };
  for (const Names& all : recaps) {
    INFO(all[2]);
    const Shelf shelf("title-number-recap", all);
    CHECK(shelf.played(all.front()) == all);
    CHECK(shelf.played(all.back(), -1) == Names(all.rbegin(), all.rend()));
  }
  // The first number repeats: it is the title's.
  const std::vector<Names> series{
      {"86 - Eighty Six 09", "86 - Eighty Six 10", "86 - Eighty Six 11"},
      {"Zom 100 - Bucket List of the Dead 9", "Zom 100 - Bucket List of the Dead 10",
       "Zom 100 - Bucket List of the Dead 11"},
      {"Mob Psycho 100 - 11", "Mob Psycho 100 - 12"},
      // A single episode of the second season, the first beside it.
      {"Show - 01", "Show - 02", "Show - 03", "Show 2 - Phantom Bullet 01"},
      {"Show - 01", "Show - 02", "Show - 03", "Show 2 - 01"},
  };
  for (const Names& all : series) {
    INFO(all.front());
    const Shelf shelf("title-starts-with-number", all);
    CHECK(shelf.played(all.front()) == all);
    CHECK(shelf.played(all.back(), -1) == Names(all.rbegin(), all.rend()));
  }
  // Beside the 85th episode of the folder too.
  const Shelf mixed("title-number-mixed", {"85 - Prologue", "86 - Eighty Six 10", "86 - Eighty Six 11"});
  CHECK(mixed.played("86 - Eighty Six 10") ==
        Names{"86 - Eighty Six 10", "86 - Eighty Six 11", "85 - Prologue"});
}

TEST_CASE("Neighbouring episode: files of two episodes in a season named by its rank", "[app][episodes]") {
  for (const char* const season : {"Final Season", "2nd Season"}) {
    INFO(season);
    Names all;
    for (const char* const number : {"01", "02", "03-04", "05"})
      all.push_back(std::format("Show {} {}", season, number));
    const Shelf shelf("named-season", all);
    CHECK(shelf.played(all.front()) == all);
    CHECK(shelf.played(all.back(), -1) == Names(all.rbegin(), all.rend()));
  }
}

TEST_CASE("Neighbouring episode: an episode whose number is also a codec's, after a number in the title",
          "[app][episodes]") {
  const Names all{"Conan 2 263", "Conan 2 264", "Conan 2 265", "Conan 2 266"};
  const Shelf shelf("codec-number", all);
  CHECK(shelf.played(all.front()) == all);
  CHECK(shelf.played(all.back(), -1) == Names(all.rbegin(), all.rend()));
  // The same number after each episode is the picture's.
  const Names heights{"Show 104 720", "Show 105 720", "Show 106 720"};
  const Shelf picture("picture-height", heights);
  CHECK(picture.played(heights.front()) == heights);
  CHECK(picture.played(heights.back(), -1) == Names(heights.rbegin(), heights.rend()));
  // The season of the file whose number only the folder tells.
  const Names seasons{"Conan 2 S2 263", "Conan 2 S2 264", "Conan 2 S3 01"};
  const Shelf seasonal("codec-number-season", seasons);
  CHECK(seasonal.played(seasons.front()) == seasons);
}

TEST_CASE("Neighbouring episode: a part out of the total in an episode's title", "[app][episodes]") {
  const Names all{"Cowboy Bebop - 11 - Toys in the Attic", "Cowboy Bebop - 12 - Jupiter Jazz Part 1 of 2",
                  "Cowboy Bebop - 13 - Jupiter Jazz Part 2 of 2", "Cowboy Bebop - 14 - Bohemian Rhapsody",
                  "Cowboy Bebop - 15 - My Funny Valentine"};
  const Shelf shelf("part-of-total", all);
  CHECK(shelf.played(all.front()) == all);
  CHECK(shelf.played(all.back(), -1) == Names(all.rbegin(), all.rend()));
}

TEST_CASE("Neighbouring episode: a number in the title after \"02 of 12\" (P72-01)", "[app][episodes]") {
  const Names all{"[Grp]_Show_01_of_12_Awakening", "[Grp]_Show_02_of_12_The_War_Part_1",
                  "[Grp]_Show_03_of_12_The_War_Part_2", "[Grp]_Show_04_of_12_Farewell"};
  const Shelf shelf("counted-title-number", all);
  CHECK(shelf.played(all.front()) == all);
  CHECK(shelf.played(all.back(), -1) == Names(all.rbegin(), all.rend()));
}

TEST_CASE("Neighbouring episode: a version of ten digits is the latest", "[app][episodes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-episodes-long-version";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  for (const char* name : {"Show - 01.mkv", "Show - 02v2.mkv", "Show - 02v3000000000.mkv"})
    std::ofstream(dir / name) << "x";
  CHECK(sibling_episode(dir / "Show - 01.mkv", 1) == dir / "Show - 02v3000000000.mkv");
  std::filesystem::remove_all(dir);
}

TEST_CASE("Natural order: full-width digits read as numbers (A13-04)", "[app][episodes]") {
  CHECK(natural_compare("第２話", "第１０話") < 0);
  CHECK(natural_compare("第１０話", "第２話") > 0);
  CHECK(natural_compare("第０２話", "第2話") == 0);
  // Before what is not a digit too: an order without a cycle.
  CHECK(natural_compare("Show - (3)", "Show - 1") < 0);
  CHECK(natural_compare("Show - 1", "Show - ２") < 0);
  CHECK(natural_compare("Show - (3)", "Show - ２") < 0);
  CHECK(natural_compare("Show - ２", "Show - (3)") > 0);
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
