// The series a file name means among AniList's candidates (series_match.h), and its search in the background
// (series_lookup.h). The candidates are cut from AniList's answers to these searches, in its order.
#include "app/play/session/series_match.h"

#include <atomic>
#include <chrono>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/session/discord_presence.h"
#include "app/play/session/series_folders.h"
#include "app/play/session/series_lookup.h"
#include "app/play/session/tsv_store.h"
#include "app/play/system/json_scan.h"
#include "core/utf8_path.h"

using namespace kirari::app::play;
namespace core = kirari::core;

namespace {

SeriesCandidate candidate(int mal, int year, std::vector<std::string> titles,
                          std::vector<std::string> synonyms = {}) {
  return {.series = {.title = titles.front(), .mal_id = mal, .id = mal, .year = year},
          .titles = std::move(titles),
          .synonyms = std::move(synonyms)};
}

SeriesCandidate for_adults(SeriesCandidate one) {
  one.adult = true;
  return one;
}

SeriesCandidate of_episodes(int episodes, SeriesCandidate one) {
  one.series.episodes = episodes;
  return one;
}

SeriesCandidate of_format(std::string format, int episodes, SeriesCandidate one) {
  one.series.format = std::move(format);
  return of_episodes(episodes, std::move(one));
}

// AniList's answer that holds these series.
std::string answer_of(const std::vector<SeriesCandidate>& series) {
  std::string media;
  for (const SeriesCandidate& one : series) {
    std::string synonyms;
    for (const std::string& name : one.synonyms)
      synonyms += (synonyms.empty() ? "" : ",") + json_quoted(name);
    media += std::format(
        R"({}{{"id":{},"idMal":{},"title":{{"userPreferred":{},"romaji":{},"english":{}}},"synonyms":[{}],)"
        R"("isAdult":{},"seasonYear":{},"episodes":{},"format":{}}})",
        media.empty() ? "" : ",", one.series.id, one.series.id, json_quoted(one.titles.front()),
        json_quoted(one.titles.front()), json_quoted(one.titles.back()), synonyms, one.adult, one.series.year,
        one.series.episodes, one.series.format.empty() ? "null" : json_quoted(one.series.format));
  }
  return std::format(R"({{"data":{{"Page":{{"media":[{}]}}}}}})", media);
}

// AniList with what it answers to each search; nothing to the others.
struct FakeAniList {
  std::map<std::string, std::vector<SeriesCandidate>> answers;
  std::vector<std::string> asked;
  std::mutex mutex;

  WebQueries queries() {
    return {.open = [this](auto, std::optional<std::string_view> body, auto,
                           auto) -> std::expected<std::string, kirari::Refusal> {
              const std::scoped_lock lock(mutex);
              asked.push_back(json_text(body.value_or(""), "s").value_or(""));
              const auto found = answers.find(asked.back());
              return answer_of(found == answers.end() ? std::vector<SeriesCandidate>() : found->second);
            },
            .with_token = {}};
  }
};

// The series found for a file name, without any series confirmed by the user.
std::optional<FoundSeries> found_for(FakeAniList& anilist, std::string_view stem) {
  SeriesLookup lookup(core::path_from_utf8(std::format("/nowhere/x/{}.mkv", stem)), "/nowhere/series.tsv",
                      anilist.queries());
  return lookup.wait_for({}, std::chrono::seconds(20));
}

// The MyAnimeList number of the series this file means; 0 for none.
int chosen(std::string_view file, const std::vector<SeriesCandidate>& candidates) {
  const auto name = episode_name(file);
  REQUIRE(name);
  const auto match = match_series(*name, candidates);
  return match ? match->series.mal_id.value_or(0) : 0;
}

std::vector<SeriesCandidate> hunter_x_hunter() {
  return {candidate(136, 1999, {"HUNTER×HUNTER", "Hunter x Hunter"}, {"HxH"}),
          candidate(11061, 2011, {"HUNTER×HUNTER (2011)", "Hunter x Hunter (2011)"}, {"HxH"}),
          candidate(138, 2003, {"HUNTER×HUNTER: Greed Island"}, {"Hunter x Hunter OVA 2", "HxH"})};
}

std::vector<SeriesCandidate> frieren() {
  return {candidate(52991, 2023, {"Sousou no Frieren", "Frieren: Beyond Journey’s End", "葬送のフリーレン"},
                    {"Frieren at the Funeral", "Frieren - Oltre la Fine del Viaggio"}),
          candidate(63816, 2027, {"Sousou no Frieren 3rd Season", "葬送のフリーレン 第3期"}),
          candidate(56885, 2023, {"Sousou no Frieren: ●● no Mahou"},
                    {"Sousou no Frieren Mini Anime", "Frieren: Beyond Journey's End: Magic of ??"}),
          candidate(59978, 2026, {"Sousou no Frieren 2nd Season", "Frieren: Beyond Journey’s End Season 2"}),
          candidate(1, 2026, {"Sousou no Frieren: ●● no Mahou Part 3"},
                    {"Sousou no Frieren 2nd Season Mini Anime"})};
}

}  // namespace

TEST_CASE("AniList search: the year of the name picks the version", "[app][series_match]") {
  CHECK(chosen("Hunter x Hunter (2011) - 01", hunter_x_hunter()) == 11061);
  CHECK(chosen("Hunter.x.Hunter.2011.S01E01.1080p", hunter_x_hunter()) == 11061);
  CHECK(chosen("Hunter x Hunter (1999) - 01", hunter_x_hunter()) == 136);
  CHECK(chosen("Hunter x Hunter - 01", hunter_x_hunter()) == 136);
  const std::vector<SeriesCandidate> fruits = {
      candidate(120, 2001, {"Fruits Basket"}, {"Furuba"}),
      candidate(38680, 2019, {"Fruits Basket: 1st Season", "Fruits Basket (2019)"}, {"Furuba"}),
      candidate(42938, 2021, {"Fruits Basket: The Final", "Fruits Basket The Final Season"},
                {"Fruits Basket Season 3"}),
      candidate(40417, 2020, {"Fruits Basket: 2nd Season", "Fruits Basket Season 2"},
                {"Fruits Basket (2019) 2"})};
  CHECK(chosen("Fruits Basket (2019) - 05", fruits) == 38680);
  CHECK(chosen("Fruits Basket 2019 - 05", fruits) == 38680);
  CHECK(chosen("Fruits Basket (2001) - 05", fruits) == 120);
  // The year of a series is the one of its first season.
  CHECK(chosen("Fruits Basket (2019) - S02E05", fruits) == 40417);
  CHECK(chosen("Fruits Basket (2019) - S03E05", fruits) == 42938);
  // No candidate of that year: none.
  CHECK(chosen("Fruits Basket (2030) - 05", fruits) == 0);
  // The folder writes it for its files.
  const auto name = file_episode_name(std::filesystem::path("Hunter x Hunter (2011)") / "05.mkv");
  REQUIRE(name);
  CHECK(name->year == 2011);
  CHECK(
      file_episode_name(std::filesystem::path("Hunter x Hunter (2011)/Season 1") / "Hunter x Hunter - 05.mkv")
          ->year == 2011);
  CHECK(file_episode_name(std::filesystem::path("Winter (2011)") / "Hunter x Hunter - 05.mkv")->year == 0);
}

TEST_CASE("AniList search: a series that is not the file's is refused", "[app][series_match]") {
  CHECK(chosen("Friends.S01E01.1080p",
               {for_adults(
                    candidate(830, 2004, {"Sexfriend", "セックスフレンド"}, {"Sex Friend", "Sex Friends"})),
                candidate(33089, 2017, {"Kemono Friends", "けものフレンズ"}),
                candidate(32663, 2016, {"Tama & Friends: Uchi no Tama Shirimasen ka?"})}) == 0);
  // A title for adults can be the very words of the file.
  CHECK(chosen("Dark.S01E01.1080p", {for_adults(candidate(3393, 2000, {"Daraku", "Dark"})),
                                     candidate(4531, 1991, {"Dark Cat"})}) == 0);
  CHECK(chosen("Heroes.S01E01", {candidate(1120, 2002, {"Pokémon Heroes"}, {"Pokemon Movie 5"}),
                                 candidate(36288, 2017, {"Glamorous Heroes"})}) == 0);
  CHECK(chosen("Sherlock.S01E01", {candidate(1972, 1984, {"Meitantei Holmes", "Sherlock Hound"})}) == 0);
}

TEST_CASE("AniList search: the season of the name", "[app][series_match]") {
  CHECK(chosen("Frieren - 05", frieren()) == 52991);
  CHECK(chosen("Sousou no Frieren - S01E05", frieren()) == 52991);
  CHECK(chosen("Frieren Beyond Journeys End - S02E05", frieren()) == 59978);
  CHECK(chosen("Sousou no Frieren 2nd Season - 05", frieren()) == 59978);
  // Numerals: the season is written "II" and "Ⅱ".
  const std::vector<SeriesCandidate> mushoku = {
      candidate(
          51179, 2023,
          {"Mushoku Tensei II: Isekai Ittara Honki Dasu", "Mushoku Tensei: Jobless Reincarnation Season 2"}),
      candidate(55888, 2024, {"Mushoku Tensei II: Isekai Ittara Honki Dasu Part 2"}),
      candidate(45576, 2021, {"Mushoku Tensei: Isekai Ittara Honki Dasu Part 2"})};
  CHECK(chosen("Mushoku Tensei S02E05", mushoku) == 51179);
  const std::vector<SeriesCandidate> overlord = {
      candidate(35073, 2018, {"Overlord II", "オーバーロードⅡ"}, {"Over Lord 2"}),
      candidate(37675, 2018, {"Overlord III", "オーバーロードⅢ"}, {"Over Lord 3"})};
  CHECK(chosen("Overlord II - 05", overlord) == 35073);
  CHECK(chosen("Overlord S3 - 05", overlord) == 37675);
  CHECK(chosen("Overlord - 05", overlord) == 0);
  CHECK(chosen("Mob Psycho 100 S03E05",
               {candidate(50172, 2022, {"Mob Psycho 100 III", "モブサイコ100 Ⅲ"})}) == 50172);
  // A digit of the title is not a season.
  CHECK(chosen("Kaiju No. 8 - 05",
               {candidate(52588, 2024, {"Kaijuu 8-gou", "Kaiju No. 8"}),
                candidate(59177, 2025, {"Kaijuu 8-gou 2nd Season", "Kaiju No. 8 Season 2"})}) == 52588);
}

TEST_CASE("AniList search: the ways of writing one title", "[app][series_match]") {
  // The advertisement has the title of the film among its other names.
  CHECK(chosen(
            "Kimi no Na wa 2016 1080p",
            {candidate(33902, 2016, {"Suntory Minami Alps no Tennen Mizu"}, {"Kimi no Na wa.", "Your Name."}),
             candidate(32281, 2016, {"Kimi no Na wa.", "Your Name."})}) == 32281);
  CHECK(chosen("Kono Subarashii Sekai ni Shukufuku o - 05",
               {candidate(32380, 2016, {"Kono Subarashii Sekai ni Shukufuku wo!: Kono Subarashii Choker"}),
                candidate(30831, 2016, {"Kono Subarashii Sekai ni Shukufuku wo!"})}) == 30831);
  CHECK(chosen("Shingeki no Kyojin The Final Season - 05",
               {candidate(40028, 2021, {"Shingeki no Kyojin: The Final Season"},
                          {"Attack on Titan Season 4"})}) == 40028);
  CHECK(chosen("Spy x Family S02E05", {candidate(53887, 2023, {"SPY×FAMILY Season 2"}),
                                       candidate(50602, 2022, {"SPY×FAMILY Part 2"})}) == 53887);
  CHECK(chosen("Ranma 1-2 - 05", {candidate(210, 1989, {"Ranma 1/2", "Ranma ½"})}) == 210);
  CHECK(chosen("Shippūden - 05", {candidate(1, 2007, {"Shippuuden"})}) == 1);
  CHECK(chosen("葬送のフリーレン - 05", frieren()) == 52991);
}

TEST_CASE("AniList search: a season no candidate says", "[app][series_match]") {
  const std::vector<SeriesCandidate> piece = {
      candidate(21, 1999, {"ONE PIECE"}, {"OP"}),
      candidate(459, 2000, {"ONE PIECE (Movie)", "ONE PIECE: The Movie"})};
  const auto match = match_series({.title = "One Piece", .season = 21, .episode = 1085}, piece);
  REQUIRE(match);
  CHECK(match->series.mal_id == 21);
  CHECK_FALSE(match->season_found);
  // The second OVA is not the second season.
  const auto hunter =
      match_series({.title = "Hunter x Hunter", .season = 2, .episode = 5}, hunter_x_hunter());
  REQUIRE(hunter);
  CHECK(hunter->series.mal_id == 136);
  CHECK_FALSE(hunter->season_found);
  // A candidate of another season is not it either.
  CHECK_FALSE(match_series({.title = "Overlord", .season = 4, .episode = 5},
                           std::vector{candidate(35073, 2018, {"Overlord II"})}));
}

TEST_CASE("AniList search: a franchise's name is no series of an unknown season", "[app][series_match]") {
  const std::vector<SeriesCandidate> digimon = {
      candidate(874, 2001, {"Digimon Tamers"}, {"Digimon: Digital Monsters 03"})};
  CHECK(chosen("Digimon.S02E05", digimon) == 0);
  CHECK(chosen("Digimon Tamers S02E05", digimon) == 874);
  CHECK(chosen("Gundam S01E05", {candidate(95, 1999, {"∀ Gundam", "Turn A Gundam"})}) == 0);
}

TEST_CASE("Discord: a series that is not the file's keeps the file's title", "[app][series_match]") {
  constexpr std::string_view kAnswer =
      R"({"data":{"Page":{"media":[{"id":830,"idMal":830,"title":{"userPreferred":"Sexfriend","romaji":"Sexfriend",)"
      R"("english":null,"native":"\u30bb"},"synonyms":["Sex Friend","Sex \"Friends\""],"isAdult":true,)"
      R"("seasonYear":2004,"episodes":2}]}}})";
  const std::vector<SeriesCandidate> found = anilist_candidates(kAnswer);
  REQUIRE(found.size() == 1);
  CHECK(found[0].adult);
  CHECK(found[0].titles == std::vector<std::string>{"Sexfriend", "\u30bb"});
  CHECK(found[0].synonyms == std::vector<std::string>{"Sex Friend", "Sex \"Friends\""});

  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-series-lookup";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "Friends");
  const WebQueries web{.open = [&](auto, auto, auto, auto) -> std::expected<std::string, kirari::Refusal> {
                         return std::string(kAnswer);
                       },
                       .with_token = {}};
  const std::filesystem::path file = dir / "Friends" / "Friends.S01E01.1080p.mkv";
  SeriesLookup lookup(file, dir / "series.tsv", web);
  CHECK_FALSE(lookup.wait_for({}, std::chrono::seconds(20)));
  CHECK(discord_lines(file, lookup.name(), std::nullopt, false).details == "Friends");

  // Confirmed for the folder by the user, it is the file's, without a question.
  REQUIRE(remember_folder_series(dir / "series.tsv", dir / "Friends",
                                 {.anilist_id = 830,
                                  .mal_id = 830,
                                  .title = "Sexfriend",
                                  .name_title = "Friends",
                                  .name_season = 1,
                                  .offset = 12}));
  std::atomic<bool> asked = false;
  const WebQueries watched{
      .open = [&](auto, auto, auto, auto) -> std::expected<std::string, kirari::Refusal> {
        asked = true;
        return std::string(kAnswer);
      },
      .with_token = {}};
  SeriesLookup confirmed(dir / "Friends" / "Friends.S01E15.mkv", dir / "series.tsv", watched);
  const auto series = confirmed.wait_for({}, std::chrono::seconds(20));
  REQUIRE(series);
  CHECK(series->series.title == "Sexfriend");
  CHECK(series->episode == 3);
  CHECK_FALSE(asked);
  std::filesystem::remove_all(dir);
}

TEST_CASE("Series of a file: its title alone when AniList has no such season", "[app][series_match]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-series-alone";
  constexpr std::string_view kPiece =
      R"({"data":{"Page":{"media":[{"id":21,"idMal":21,"title":{"userPreferred":"ONE PIECE","romaji":"ONE PIECE"},)"
      R"("synonyms":[],"isAdult":false,"seasonYear":1999,"episodes":null}]}}})";
  std::atomic<int> asked = 0;
  const WebQueries web{.open = [&](auto, std::optional<std::string_view> body, auto,
                                   auto) -> std::expected<std::string, kirari::Refusal> {
                         ++asked;
                         const bool alone = body && body->contains(R"("s":"One Piece")");
                         return std::string(alone ? kPiece : R"({"data":{"Page":{"media":[]}}})");
                       },
                       .with_token = {}};
  // The number counts from the first episode of the series: AniSkip knows it.
  SeriesLookup absolute(dir / "One Piece - S21E1085.mkv", dir / "series.tsv", web);
  const auto found = absolute.wait_for({}, std::chrono::seconds(20));
  REQUIRE(found);
  CHECK(found->series.mal_id == 21);
  CHECK(found->episode == 1085);
  CHECK(asked == 2);
  // Here it counts from an unknown season: its times would be those of the first one.
  SeriesLookup seasonal(dir / "One Piece - S02E05.mkv", dir / "series.tsv", web);
  const auto unsure = seasonal.wait_for({}, std::chrono::seconds(20));
  REQUIRE(unsure);
  CHECK(unsure->series.mal_id == 21);
  CHECK_FALSE(unsure->episode);
}

TEST_CASE("Series of a file: one kept without its name's title says nothing of the other files",
          "[app][series_match]") {
  const kirari::test::ScratchDir dir("series-old-line");
  std::filesystem::create_directories(dir / "Downloads");
  const auto folder = tsv::path_field(dir / "Downloads");
  REQUIRE(folder);
  std::ofstream(dir / "series.tsv") << "1\t154587\t52991\t28\tSousou no Frieren\t" << *folder << "\n";
  FakeAniList anilist;
  anilist.answers["Dandadan"] = {of_episodes(12, candidate(57334, 2024, {"Dandadan"}))};
  const auto series_of = [&](const char* name) {
    SeriesLookup lookup(dir / "Downloads" / name, dir / "series.tsv", anilist.queries());
    const auto found = lookup.wait_for({}, std::chrono::seconds(20));
    return found ? found->series.mal_id.value_or(0) : 0;
  };
  CHECK(series_of("[SubsPlease] Dandadan - 05 (1080p).mkv") == 57334);
  CHECK(series_of("Friends.S01E01.1080p.mkv") == 0);
  CHECK(anilist.asked == std::vector<std::string>{"Dandadan", "Friends"});
}

TEST_CASE("Series of a file: the season of a spin-off is not the one of the series", "[app][series_match]") {
  FakeAniList anilist;
  const SeriesCandidate re2 = of_episodes(12, candidate(37799, 2018, {"Tokyo Ghoul:re 2"}));
  anilist.answers["Tokyo Ghoul Season 2"] = {re2};
  anilist.answers["Tokyo Ghoul"] = {of_episodes(12, candidate(22319, 2014, {"Tokyo Ghoul"})), re2};
  const SeriesCandidate knights =
      of_episodes(12, candidate(58511, 2024,
                                {"Nanatsu no Taizai: Mokushiroku no Yonkishi 2nd Season",
                                 "The Seven Deadly Sins: Four Knights of the Apocalypse Season 2"}));
  anilist.answers["The Seven Deadly Sins Season 2"] = {knights};
  anilist.answers["The Seven Deadly Sins"] = {
      of_episodes(24, candidate(23755, 2014, {"Nanatsu no Taizai", "The Seven Deadly Sins"}))};
  // The name of no series by itself: short for all of them.
  const SeriesCandidate r2 = of_episodes(25, candidate(2904, 2008, {"Code Geass: Hangyaku no Lelouch R2"},
                                                       {"Code Geass: Hangyaku no Lelouch 2nd Season"}));
  anilist.answers["Code Geass Season 2"] = {r2};
  anilist.answers["Code Geass"] = {
      of_episodes(25, candidate(1575, 2006, {"Code Geass: Hangyaku no Lelouch"}))};
  // Another title of the series that "Re:Zero" names, before the season.
  const SeriesCandidate zero2 =
      of_episodes(13, candidate(39587, 2020,
                                {"Re:Zero kara Hajimeru Isekai Seikatsu 2nd Season",
                                 "Re:ZERO -Starting Life in Another World- Season 2"}));
  const SeriesCandidate breaks =
      of_episodes(13, candidate(42364, 2020, {"Re:Zero kara Hajimeru Kyuukei Jikan (Break Time) 2nd Season"},
                                {"Re:ZERO ~Starting Break Time From Zero~ Season 2"}));
  anilist.answers["Re Zero Season 2"] = {breaks, zero2};
  anilist.answers["Re Zero"] = {of_episodes(
      25, candidate(31240, 2016,
                    {"Re:Zero kara Hajimeru Isekai Seikatsu", "Re:ZERO -Starting Life in Another World-"},
                    {"Re Zero"}))};
  // "ZEXAL II" is the second season of ZEXAL.
  anilist.answers["Yu-Gi-Oh! Season 2"] = {
      of_episodes(73, candidate(15489, 2012, {"Yu-Gi-Oh! ZEXAL II"}, {"Yugioh"}))};
  anilist.answers["Yu-Gi-Oh!"] = {of_episodes(224, candidate(481, 2000, {"Yu-Gi-Oh!"}, {"Yugioh"}))};
  // The series of 2014 says its seasons behind another title of the one of 1992.
  for (const char* search : {"Bishoujo Senshi Sailor Moon", "Sailor Moon", "Sailor Moon Crystal"})
    anilist.answers[search] = {
        of_episodes(46, candidate(530, 1992, {"Bishoujo Senshi Sailor Moon", "Sailor Moon"},
                                  {"Pretty Soldier Sailor Moon"})),
        of_episodes(26, candidate(14751, 2014,
                                  {"Bishoujo Senshi Sailor Moon: Crystal",
                                   "Pretty Guardian Sailor Moon Crystal: Seasons 1-2"},
                                  {"Sailor Moon Crystal"}))};
  struct Season {
    std::string_view stem;
    int mal = 0;
    std::optional<int> episode;
  };
  for (const Season& one :
       {Season{"Tokyo.Ghoul.S02E05.1080p", 22319, std::nullopt},
        Season{"The.Seven.Deadly.Sins.S02E05.1080p", 23755, std::nullopt},
        Season{"Code.Geass.S02E05.1080p", 2904, 5}, Season{"Re.Zero.S02E05.1080p", 39587, 5},
        Season{"Yu-Gi-Oh!.S02E05", 481, std::nullopt},
        Season{"Bishoujo Senshi Sailor Moon S02E05", 530, std::nullopt},
        Season{"Bishoujo Senshi Sailor Moon (1992) S02E05", 530, std::nullopt},
        Season{"Sailor.Moon.S02E05", 530, std::nullopt}, Season{"Sailor.Moon.Crystal.S02E05", 14751, 5}}) {
    INFO(one.stem);
    const auto found = found_for(anilist, one.stem);
    CHECK((found ? found->series.mal_id : std::nullopt) == one.mal);
    CHECK((found ? found->episode : std::nullopt) == one.episode);
  }
}

TEST_CASE("Series of a file: a synonym is not worth the title of another franchise", "[app][series_match]") {
  FakeAniList anilist;
  const SeriesCandidate train = of_episodes(
      7,
      candidate(49926, 2021,
                {"Kimetsu no Yaiba: Mugen Ressha-hen (TV)", "Demon Slayer: Kimetsu no Yaiba Mugen Train Arc"},
                {"KnY 2", "Demon Slayer: Kimetsu no Yaiba season 2"}));
  anilist.answers["Demon Slayer Season 2"] = {
      train, of_episodes(1, candidate(62546, 0,
                                      {"Kimetsu no Yaiba: Mugenjou-hen Movie 2",
                                       "Demon Slayer: Kimetsu no Yaiba Infinity Castle Part 2"}))};
  anilist.answers["Demon Slayer"] = {
      of_episodes(13, candidate(32606, 2016, {"Onigiri"}, {"Demon Slayer", "Demon Cutter"})),
      of_format("MOVIE", 1,
                candidate(40456, 2020,
                          {"Kimetsu no Yaiba: Mugen Ressha-hen",
                           "Demon Slayer -Kimetsu no Yaiba- The Movie: Mugen Train"})),
      of_episodes(26, candidate(38000, 2019, {"Kimetsu no Yaiba", "Demon Slayer: Kimetsu no Yaiba"})), train};
  // The first season has the short name among its synonyms only, and a sequel in its title.
  anilist.answers["Higurashi When They Cry"] = {
      of_episodes(
          24, candidate(41006, 2020, {"Higurashi no Naku Koro ni Gou", "Higurashi: When They Cry - GOU"})),
      of_episodes(26, candidate(934, 2006, {"Higurashi no Naku Koro ni", "When They Cry"},
                                {"Higurashi: When They Cry"}))};
  anilist.answers["Ace of Diamond"] = {
      of_episodes(75, candidate(18689, 2013, {"Diamond no Ace", "Ace of the Diamond"}, {"Ace of Diamond"})),
      of_episodes(2, candidate(34349, 2016,
                               {"Diamond no Ace Second Season OVA", "Ace of Diamond: Second Season OVA"}))};
  struct File {
    std::string_view stem;
    int mal = 0;  // 0: the title of the file
    std::optional<int> episode;
  };
  for (const File& one :
       {File{"Demon Slayer S01E05 VOSTFR", 38000, 5}, File{"Demon Slayer - 01", 38000, 1},
        File{"Demon Slayer S02E05 VOSTFR", 49926, 5}, File{"Demon Slayer S03E05 VOSTFR", 0, std::nullopt},
        File{"Higurashi When They Cry - 05", 934, 5}, File{"Ace of Diamond S01E05", 18689, 5}}) {
    INFO(one.stem);
    const auto found = found_for(anilist, one.stem);
    CHECK((found ? found->series.mal_id.value_or(0) : 0) == one.mal);
    CHECK((found ? found->episode : std::nullopt) == one.episode);
  }
  // Alone with its synonym, it is the file's.
  CHECK(chosen("Demon Slayer - 05", {candidate(32606, 2016, {"Onigiri"}, {"Demon Slayer"})}) == 32606);
}

TEST_CASE("Series of a file: a first episode that AniList makes a series of", "[app][series_match]") {
  FakeAniList anilist;
  anilist.answers["JoJo no Kimyou na Bouken - Steel Ball Run"] = {
      of_format("ONA", 1, candidate(61469, 2026, {"JoJo no Kimyou na Bouken: Steel Ball Run - 1st STAGE"})),
      of_format("ONA", 12,
                candidate(220622, 2027, {"JoJo no Kimyou na Bouken: Steel Ball Run - 4th-6th STAGE"})),
      of_format("ONA", 11,
                candidate(210482, 2026, {"JoJo no Kimyou na Bouken: Steel Ball Run - 2nd & 3rd STAGE"}))};
  auto found = found_for(anilist, "JoJo no Kimyou na Bouken - Steel Ball Run - 01");
  REQUIRE(found);
  CHECK(found->series.mal_id == 61469);
  CHECK(found->episode == 1);
  // The stages that follow it, and not the ones of the year after.
  found = found_for(anilist, "JoJo no Kimyou na Bouken - Steel Ball Run - 05");
  REQUIRE(found);
  CHECK(found->series.mal_id == 210482);
}

TEST_CASE("AniList search: what AniList puts before the first series", "[app][series_match]") {
  // An OVA of one episode.
  const std::vector<SeriesCandidate> honzuki{
      of_format(
          "OVA", 1,
          candidate(40841, 2020,
                    {"Honzuki no Gekokujou: Shisho ni Naru Tame ni wa Shudan wo Erandeiraremasen OVA"})),
      of_format("TV", 24, candidate(57466, 2026, {"Honzuki no Gekokujou: Ryoushu no Youjo"})),
      of_format("TV", 14,
                candidate(39468, 2019,
                          {"Honzuki no Gekokujou: Shisho ni Naru Tame ni wa Shudan wo Erandeiraremasen",
                           "Ascendance of a Bookworm"}))};
  CHECK(chosen("Honzuki no Gekokujou - 01", honzuki) == 39468);
  CHECK(chosen("Honzuki no Gekokujou S01E05", honzuki) == 39468);
  // Specials of several episodes.
  const std::vector<SeriesCandidate> arise{
      of_format(
          "SPECIAL", 4,
          candidate(21575, 2013, {"Koukaku Kidoutai ARISE Specials", "Ghost in the Shell: Arise Specials"})),
      of_format(
          "ONA", 1,
          candidate(29255, 0,
                    {"Koukaku Kidoutai ARISE - EPISODE:[.jp]", "Ghost in the Shell: Arise - EPISODE:[.jp]"})),
      of_format("TV", 10,
                candidate(29325, 2015,
                          {"Koukaku Kidoutai ARISE: ALTERNATIVE ARCHITECTURE",
                           "Ghost in the Shell Arise: Alternative Architecture"}))};
  CHECK(chosen("Ghost in the Shell - Arise - 05", arise) == 29325);
  CHECK(chosen("Koukaku Kidoutai Arise - 01", arise) == 29325);
  // The last season, or a spin-off.
  const std::vector<SeriesCandidate> kaguya{
      of_format("TV", 13,
                candidate(43608, 2022, {"Kaguya-sama wa Kokurasetai: Ultra Romantic"},
                          {"Kaguya-sama wa Kokurasetai 3rd Season"})),
      of_format("TV", 0, candidate(1, 0, {"Kaguya-sama wa Kokurasetai: Kanketsu-hen"})),
      of_format("TV", 12,
                candidate(37999, 2019, {"Kaguya-sama wa Kokurasetai: Tensaitachi no Renai Zunousen"}))};
  CHECK(chosen("Kaguya-sama wa Kokurasetai - 05", kaguya) == 37999);
  CHECK(chosen("Kaguya-sama wa Kokurasetai S03E05", kaguya) == 43608);
  CHECK(chosen("Kaguya-sama wa Kokurasetai (2022) - 05", kaguya) == 43608);
  CHECK(chosen("Code Geass S01E01",
               {of_format("ONA", 12, candidate(56835, 2024, {"Code Geass: Dakkan no Rozé"})),
                of_format("TV", 25, candidate(1575, 2006, {"Code Geass: Hangyaku no Lelouch"}))}) == 1575);
}

// The short name of a franchise, cut from the rest in the title of a sequel only.
TEST_CASE("AniList search: a short name is not the one of a sequel", "[app][series_match]") {
  const std::vector<SeriesCandidate> harlock{
      of_format("TV", 42,
                candidate(1000, 1978, {"Uchuu Kaizoku Captain Harlock", "Captain Harlock Space Pirate"})),
      of_format("MOVIE", 1,
                candidate(2202, 1982, {"Waga Seishun no Arcadia", "Captain Harlock: Arcadia of my Youth"})),
      of_format("TV", 22,
                candidate(2203, 1982,
                          {"Waga Seishun no Arcadia: Mugen Kidou SSX",
                           "Captain Harlock: Arcadia of my Youth - Endless Orbit SSX"}))};
  CHECK(chosen("Captain Harlock S01E05", harlock) == 1000);
  CHECK(chosen("Captain Harlock - 01", harlock) == 1000);
  CHECK(chosen("Captain Harlock Arcadia of my Youth (1982)", harlock) == 2202);
  // Its year says the sequel.
  CHECK(chosen("Captain Harlock (1982) - 05", harlock) == 2203);
  const std::vector<SeriesCandidate> higurashi{
      of_format(
          "TV", 26,
          candidate(934, 2006, {"Higurashi no Naku Koro ni", "When They Cry"}, {"Higurashi: When They Cry"})),
      of_format("TV", 24,
                candidate(41006, 2020, {"Higurashi no Naku Koro ni Gou", "Higurashi: When They Cry - GOU"}))};
  CHECK(chosen("Higurashi S01E05", higurashi) == 934);
  CHECK(chosen("Higurashi When They Cry - GOU - 05", higurashi) == 41006);
  // Nor the one of a special of one episode, or of a music video.
  CHECK(chosen("Tales of Zestiria - 01",
               {of_format("TV", 13, candidate(30911, 2016, {"Tales of Zestiria the X"})),
                of_format("SPECIAL", 1, candidate(26213, 2014, {"Tales of Zestiria: Doushi no Yoake"}))}) ==
        30911);
  CHECK(chosen("Hypnosis Mic - 01",
               {of_format("MUSIC", 1, candidate(0, 2021, {"Glory or Dust"}, {"Hypnosis Mic: Glory or Dust"})),
                of_format("MUSIC", 1, candidate(1, 2024, {"Hypnosis Mic -Division Rap Battle- FINAL"})),
                of_format("TV", 13,
                          candidate(40803, 2020, {"Hypnosis Mic -Division Rap Battle- Rhyme Anima"}))}) ==
        40803);
  // A newer series that AniList puts first is not the one the others follow.
  CHECK(chosen("Slayers - 05", {of_format("TV", 13, candidate(1172, 2008, {"Slayers Revolution"})),
                                of_format("TV", 26, candidate(534, 1995, {"Slayers: The First Quest"}))}) ==
        534);
}

TEST_CASE("Series of a file: the end of a range is not a season", "[app][series_match]") {
  FakeAniList anilist;
  anilist.answers["JoJo's Bizarre Adventure Season 3"] = {
      of_episodes(24, candidate(20899, 2014,
                                {"JoJo no Kimyou na Bouken: Stardust Crusaders",
                                 "JoJo's Bizarre Adventure: Stardust Crusaders"},
                                {"JoJo's Bizarre Adventure Part 3: Stardust Crusaders"})),
      of_episodes(11, candidate(61469, 2026,
                                {"JoJo no Kimyou na Bouken: Steel Ball Run - 2nd & 3rd STAGE",
                                 "STEEL BALL RUN JoJo's Bizarre Adventure 2nd - 3rd STAGE"},
                                {"JoJo's Bizarre Adventure: Part 7–Steel Ball Run",
                                 "สตีล บอล รัน: โจโจ้ ล่าข้ามศตวรรษ ด่านที่ 2-3"}))};
  anilist.answers["JoJo's Bizarre Adventure"] = {
      of_episodes(6, candidate(666, 1993, {"JoJo no Kimyou na Bouken", "JoJo's Bizarre Adventure"}))};
  // AniList counts by part of the story: no season is told.
  const auto found = found_for(anilist, "JoJo's Bizarre Adventure S03E05");
  REQUIRE(found);
  CHECK(found->series.mal_id == 666);
  CHECK_FALSE(found->episode);
}

TEST_CASE("Series of a file: a film is neither a season nor a fifth episode", "[app][series_match]") {
  FakeAniList anilist;
  const SeriesCandidate stone =
      of_episodes(1, candidate(936, 2005,
                               {"NARUTO: Dai Gekitotsu! Maboroshi no Chitei Iseki Dattebayo",
                                "Naruto the Movie: Legend of the Stone of Gelel"},
                               {"Naruto THE Movie vol.2", "Naruto Movie 2"}));
  anilist.answers["Naruto Season 2"] = {stone};
  anilist.answers["Naruto"] = {of_episodes(220, candidate(20, 2002, {"NARUTO"})), stone};
  // A long series AniList does not cut by seasons, which its first question answers with a film.
  anilist.answers["Bleach Season 2"] = {
      of_episodes(1, candidate(2889, 2007, {"BLEACH: The DiamondDust Rebellion - Mou Hitotsu no Hyourinmaru"},
                               {"Bleach Movie 2"}))};
  anilist.answers["Bleach"] = {of_episodes(366, candidate(269, 2004, {"BLEACH"}))};
  anilist.answers["InuYasha Season 2"] = {
      of_episodes(1, candidate(450, 2002, {"Inuyasha: Kagami no Naka no Mugenjo"}))};
  anilist.answers["InuYasha"] = {of_episodes(167, candidate(249, 2000, {"Inuyasha"}))};
  for (const auto& [stem, mal] : {std::pair{"Naruto.S02E05", 20}, std::pair{"Naruto.S02E01", 20},
                                  std::pair{"Bleach.S02E05", 269}, std::pair{"InuYasha.S02E05", 249}}) {
    INFO(stem);
    const auto found = found_for(anilist, stem);
    CHECK((found ? found->series.mal_id : std::nullopt) == mal);
    CHECK_FALSE((found ? found->episode : std::nullopt));
  }
  // An advertisement for the series, of one episode, has its very title.
  CHECK(chosen("Castle.S01E05", {of_episodes(1, candidate(52195, 0, {"Castle"}))}) == 0);
  // And a name without a number is not one of the episodes of a series.
  CHECK(chosen("Suzume (2022) [1080p]", {of_episodes(1, candidate(50594, 2022, {"Suzume"}))}) == 50594);
  CHECK(chosen("Fruits Basket (2019) [Interview]",
               {of_episodes(25, candidate(38680, 2019, {"Fruits Basket (2019)"}))}) == 0);
}

TEST_CASE("Series of a file: a film AniList cuts into its shorts", "[app][series_match]") {
  const auto film = [](std::string_view file, const SeriesCandidate& one) { return chosen(file, {one}); };
  CHECK(film("Memories (1995) [1080p]", of_format("MOVIE", 3, candidate(1462, 1995, {"MEMORIES"}))) == 1462);
  CHECK(film("Modest Heroes 2018 1080p",
             of_format("MOVIE", 3,
                       candidate(37623, 2018,
                                 {"Chiisana Eiyuu: Kani to Tamago to Toumei Ningen",
                                  "Modest Heroes: Ponoc Short Films Theatre, Volume 1"}))) == 37623);
  CHECK(film("Five Centimeters Per Second 2007 1080p",
             of_format("MOVIE", 3,
                       candidate(1689, 2007, {"Byousoku 5 Centimeter", "5 Centimeters per Second"},
                                 {"Five Centimeters Per Second"}))) == 1689);
  CHECK(film("The.Animatrix.2003.1080p.BluRay",
             of_format("OVA", 9, candidate(1303, 2003, {"Animatrix", "The Animatrix"}))) == 1303);
  CHECK(film("Halo.Legends.2010.1080p.BluRay",
             of_format("ONA", 9, candidate(6867, 2009, {"Halo Legends"}))) == 6867);
  // The extras of a series are neither the series nor one of its short ones.
  CHECK(film("Black Rock Shooter (2012) [Interview]",
             of_format("TV", 8, candidate(11285, 2012, {"Black★Rock Shooter (TV)"}))) == 0);
  CHECK(film("Attack on Titan (2013) [Interview]",
             of_format("OVA", 3,
                       candidate(18397, 2013, {"Shingeki no Kyojin OVA", "Attack on Titan OVA"},
                                 {"Attack on Titan: Ilse's Journal"}))) == 0);
}

TEST_CASE("Series of a file: a film of several shorts, once confirmed", "[app][series_match]") {
  const kirari::test::ScratchDir dir("series-film");
  const auto confirmed = [&](std::string_view stem, const FolderSeries& series) {
    REQUIRE(remember_folder_series(dir / "series.tsv", dir / "Films", series));
    FakeAniList nothing;
    SeriesLookup lookup(dir / "Films" / (std::string(stem) + ".mkv"), dir / "series.tsv", nothing.queries());
    const auto found = lookup.wait_for({}, std::chrono::seconds(20));
    return found ? found->series.title : std::string();
  };
  CHECK(confirmed("Memories (1995) [1080p]", {.anilist_id = 1462,
                                              .episodes = 3,
                                              .title = "MEMORIES",
                                              .name_title = "Memories",
                                              .name_year = 1995}) == "MEMORIES");
  CHECK(confirmed("Fruits Basket (2019) [Interview]", {.anilist_id = 105334,
                                                       .episodes = 25,
                                                       .title = "Fruits Basket",
                                                       .name_title = "Fruits Basket",
                                                       .name_year = 2019})
            .empty());
}

TEST_CASE("Series of a file: a season said in another language", "[app][series_match]") {
  FakeAniList anilist;
  // The first season has a title in that language, or none.
  const SeriesCandidate second = of_episodes(12, candidate(27787, 2015, {"Nisekoi:"}, {"รักลวงป่วนใจ ภาค 2"}));
  anilist.answers["Nisekoi Season 2"] = {second};
  anilist.answers["Nisekoi"] = {of_episodes(20, candidate(18897, 2014, {"Nisekoi"}, {"รักลวงป่วนใจ"})), second};
  anilist.answers["Non Non Biyori"] = {
      of_episodes(12, candidate(17549, 2013, {"Non Non Biyori"})),
      of_episodes(12, candidate(39808, 2021, {"Non Non Biyori: Nonstop"}, {"สาวใสหัวใจบ้านทุ่ง ภาค 3"})),
      of_episodes(12, candidate(23623, 2015, {"Non Non Biyori: Repeat"}))};
  for (const auto& [stem, mal] :
       {std::pair{"[G] Nisekoi S2 - 05", 27787}, std::pair{"[G] Non Non Biyori S3 - 05", 39808}}) {
    INFO(stem);
    const auto found = found_for(anilist, stem);
    CHECK((found ? found->series.mal_id : std::nullopt) == mal);
    CHECK((found ? found->episode : std::nullopt) == 5);
  }
  // It is no more than a digit at the end for a name without a season.
  CHECK(chosen("Hell Girl Futakomori - 05",
               {of_episodes(26, candidate(1741, 2006, {"Jigoku Shoujo Futakomori"},
                                          {"Hell Girl: Futakomori", "สัญญามรณะธิดาอเวจี ภาค 2"}))}) == 1741);
}

TEST_CASE("Series of a file: the card proposes the next season before the first", "[app][series_match]") {
  FakeAniList anilist;
  const SeriesCandidate gig = of_episodes(
      26, candidate(801, 2004,
                    {"Koukaku Kidoutai S.A.C. 2nd GIG", "Ghost in the Shell: Stand Alone Complex 2nd GIG"}));
  anilist.answers["Ghost in the Shell Stand Alone Complex Season 2"] = {gig};
  anilist.answers["Ghost in the Shell Stand Alone Complex"] = {
      of_episodes(26, candidate(467, 2002,
                                {"Koukaku Kidoutai: STAND ALONE COMPLEX",
                                 "Ghost in the Shell: Stand Alone Complex"})),
      gig};
  // A single series there, long enough to hold every season.
  anilist.answers["Bleach Season 2"] = {
      of_episodes(1, candidate(2889, 2007, {"BLEACH: The DiamondDust Rebellion"}, {"Bleach Movie 2"})),
      of_episodes(13, candidate(53998, 2023, {"BLEACH: Sennen Kessen-hen - Ketsubetsu-tan"}))};
  anilist.answers["Bleach"] = {of_episodes(366, candidate(269, 2004, {"BLEACH"}))};
  // Neither a film nor a series for adults, even when AniList puts them first.
  anilist.answers["Full Metal Panic Season 2"] = {
      of_episodes(1, candidate(36343, 2018, {"Full Metal Panic!: One Night Stand"})),
      for_adults(of_episodes(4, candidate(4, 2018, {"Furifure 2"})))};
  anilist.answers["Full Metal Panic"] = {of_episodes(24, candidate(71, 2002, {"Full Metal Panic!"}))};
  for (const auto& [stem, mal] :
       {std::pair{"Ghost in the Shell Stand Alone Complex S02E05", 801}, std::pair{"Bleach S02E05", 269},
        std::pair{"Full Metal Panic S02E05", 71}}) {
    INFO(stem);
    const auto name = episode_name(stem);
    REQUIRE(name);
    const auto candidates = series_candidates(*name, anilist.queries(), {});
    REQUIRE(candidates);
    REQUIRE_FALSE(candidates->empty());
    CHECK(candidates->front().series.mal_id == mal);
  }
}

TEST_CASE("Series of a file: the version of its year is asked for", "[app][series_match]") {
  FakeAniList anilist;
  const SeriesCandidate first = of_episodes(18, candidate(210, 1989, {"Ranma 1/2", "Ranma ½"}));
  anilist.answers["Ranma ½"] = {first,
                                of_episodes(12, candidate(10823, 0, {"Ranma 1/2: 1994 Music Calendar"}))};
  anilist.answers["Ranma ½ (2024)"] = {of_episodes(12, candidate(59145, 2024, {"Ranma 1/2 (2024)"}))};
  const auto found = found_for(anilist, "Ranma ½ (2024) - 05");
  REQUIRE(found);
  CHECK(found->series.mal_id == 59145);
  CHECK(found->episode == 5);
  // The card of the lists proposes it first.
  const auto name = episode_name("Ranma ½ (2024) - 05");
  REQUIRE(name);
  const auto candidates = series_candidates(*name, anilist.queries(), {});
  REQUIRE(candidates);
  REQUIRE(candidates->size() == 3);
  CHECK(candidates->front().series.mal_id == 59145);
  // A series without a known year is only the one whose very title the name is.
  anilist.answers.erase("Ranma ½ (2024)");
  CHECK_FALSE(found_for(anilist, "Ranma ½ (2024) - 05"));
  // The question a right answer settles is the only one.
  anilist.asked.clear();
  CHECK(found_for(anilist, "Ranma ½ (1989) - 05"));
  CHECK(anilist.asked == std::vector<std::string>{"Ranma ½"});
}

TEST_CASE("AniList search: the year of a series out of the seasons", "[app][series_match]") {
  const std::vector<SeriesCandidate> found = anilist_candidates(
      R"({"data":{"Page":{"media":[{"id":10823,"idMal":10823,"title":{"userPreferred":"Music Calendar"},)"
      R"("synonyms":[],"isAdult":false,"seasonYear":null,"episodes":1,"format":"SPECIAL","startDate":{"year":1994}},)"
      R"({"id":2,"idMal":2,"title":{"userPreferred":"Winter"},"synonyms":[],"isAdult":false,)"
      R"("seasonYear":2022,"episodes":11,"startDate":{"year":2021}}]}}})");
  REQUIRE(found.size() == 2);
  CHECK(found[0].series.year == 1994);
  CHECK(found[0].series.format == "SPECIAL");
  CHECK(found[1].series.year == 2022);
}

TEST_CASE("AniList search: \"and\" and \"&\" are the same word", "[app][series_match]") {
  const std::vector<SeriesCandidate> chunibyo = {
      candidate(14741, 2012, {"Chuunibyou demo Koi ga Shitai!", "Love, Chunibyo & Other Delusions!"})};
  for (const std::string_view stem :
       {"Love.Chunibyo.and.Other.Delusions.S01E05", "Love, Chunibyo & Other Delusions! - 05",
        "Love.Chunibyo.Other.Delusions.S01E05", "Love, Chunibyo ＆ Other Delusions - 05"}) {
    INFO(stem);
    CHECK(chosen(stem, chunibyo) == 14741);
  }
  CHECK(chosen("Spice & Wolf - 05", {candidate(2966, 2008, {"Ookami to Koushinryou", "Spice and Wolf"})}) ==
        2966);
}

TEST_CASE("AniList search: a name that leaves the season out of the middle of its title",
          "[app][series_match]") {
  const SeriesCandidate first = candidate(52299, 2024, {"Ore dake Level Up na Ken"});
  const SeriesCandidate shadow =
      candidate(58567, 2025, {"Ore dake Level Up na Ken: Season 2 - Arise from the Shadow"});
  CHECK(chosen("Ore dake Level Up na Ken - Arise from the Shadow - 05", {first, shadow}) == 58567);
  CHECK(chosen("Ore dake Level Up na Ken - 05", {shadow}) == 0);
  // The first season has the whole title.
  CHECK(chosen("Mushoku Tensei - Isekai Ittara Honki Dasu - 05",
               {candidate(51179, 2023, {"Mushoku Tensei II: Isekai Ittara Honki Dasu"}),
                candidate(39535, 2021, {"Mushoku Tensei: Isekai Ittara Honki Dasu"})}) == 39535);
}

TEST_CASE("Series of a file: two versions of one series in a folder", "[app][series_match]") {
  const kirari::test::ScratchDir dir("series-years");
  std::filesystem::create_directories(dir / "Downloads");
  const std::filesystem::path old_one = dir / "Downloads" / "Hunter x Hunter (1999) - 03.mkv";
  const std::filesystem::path new_one = dir / "Downloads" / "Hunter x Hunter (2011) - 01.mkv";
  FolderSeries kept{
      .anilist_id = 136, .mal_id = 136, .title = "HUNTER×HUNTER", .name_title = "Hunter x Hunter"};
  const auto series_of = [&](const std::filesystem::path& file) {
    const auto found = folder_series(dir / "series.tsv", dir / "Downloads", *file_episode_name(file));
    return found ? found->anilist_id : 0;
  };
  // Kept before the year was: it holds for both, as it did.
  REQUIRE(remember_folder_series(dir / "series.tsv", dir / "Downloads", kept));
  CHECK(series_of(old_one) == 136);
  CHECK(series_of(new_one) == 136);
  std::filesystem::remove(dir / "series.tsv");
  kept.name_year = 1999;
  REQUIRE(remember_folder_series(dir / "series.tsv", dir / "Downloads", kept));
  CHECK(series_of(old_one) == 136);
  CHECK(series_of(new_one) == 0);
  // A name that does not write the year follows the version confirmed.
  const std::filesystem::path undated = dir / "Downloads" / "Hunter x Hunter - 04.mkv";
  CHECK(series_of(undated) == 136);
  kept = {.anilist_id = 11061,
          .title = "HUNTER×HUNTER (2011)",
          .name_title = "Hunter x Hunter",
          .name_year = 2011};
  REQUIRE(remember_folder_series(dir / "series.tsv", dir / "Downloads", kept));
  CHECK(series_of(old_one) == 136);
  CHECK(series_of(new_one) == 11061);
  // Its own answer comes first, and leaves theirs to the two versions.
  kept = {.anilist_id = 137, .title = "OVA", .name_title = "Hunter x Hunter"};
  REQUIRE(remember_folder_series(dir / "series.tsv", dir / "Downloads", kept));
  CHECK(series_of(undated) == 137);
  CHECK(series_of(old_one) == 136);
  CHECK(series_of(new_one) == 11061);
}
