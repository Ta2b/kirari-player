// Continuous numbering in the lists (list_numbering.h) and the parts AniList gives before a series
// (anilist_parts.h): real series, answers played by the test.
#include "app/play/session/list_numbering.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/session/anilist_parts.h"
#include "app/play/session/series_folders.h"

using namespace kirari::app::play;

TEST_CASE("Numbering: only a number that is not the next episode needs its offset", "[app][list_numbering]") {
  CHECK_FALSE(needs_offset({.episode = 5, .progress = 4, .episodes = 12}));
  CHECK_FALSE(needs_offset({.episode = 12, .progress = 11, .episodes = 12}));
  CHECK_FALSE(needs_offset({.episode = 3, .progress = 5, .episodes = 12}));
  CHECK(needs_offset({.episode = 12, .progress = 0, .episodes = 12}));
  CHECK(needs_offset({.episode = 14, .progress = 13, .episodes = 12}));
}

TEST_CASE("Numbering: a second cour numbered on starts where the first ended", "[app][list_numbering]") {
  // Spy x Family: 12 episodes, then a second part of 13, released as 13 to 25.
  const EarlierParts first{.before = {12}, .complete = true};
  CHECK(numbering_of({.episode = 13, .episodes = 13, .lowest = 13, .highest = 13}, first).offset == 12);
  CHECK(numbering_of({.episode = 20, .episodes = 13, .lowest = 13, .highest = 25}, first).offset == 12);
  // Its files numbered from 1: the folder says so.
  CHECK(numbering_of({.episode = 13, .episodes = 13, .lowest = 1, .highest = 13}, first).offset == 0);
  // Airing, two episodes out: 13 can only be the first one.
  CHECK(numbering_of({.episode = 14, .lowest = 14, .highest = 14}, {.before = {12}, .aired = 2}).offset ==
        12);
  // The whole anime in one folder: a file of the first part is not of the second.
  CHECK_FALSE(numbering_of({.episode = 5, .episodes = 13, .lowest = 1, .highest = 25}, first).fits);
}

TEST_CASE("Numbering: counted from the season or from the first episode of all", "[app][list_numbering]") {
  // Dr. STONE NEW WORLD Part 2: 11 episodes, after 11, 11 then 24.
  const EarlierParts parts{.before = {11, 22, 46}, .complete = true};
  CHECK(numbering_of({.episode = 12, .episodes = 11, .lowest = 12, .highest = 12}, parts).offset == 11);
  CHECK(numbering_of({.episode = 48, .episodes = 11, .lowest = 47, .highest = 57}, parts).offset == 46);
}

TEST_CASE("Numbering: nothing is deduced from a doubt", "[app][list_numbering]") {
  // 15 of 24 after a first season of 12: the third episode or the fifteenth.
  const EarlierParts first{.before = {12}, .complete = true};
  CHECK(numbering_of({.episode = 15, .episodes = 24, .lowest = 15, .highest = 15}, first) == Numbering{});
  // Counted from 1, unless a part AniList does not measure explains the number.
  CHECK(
      numbering_of({.episode = 12, .episodes = 12, .lowest = 12, .highest = 12}, {.complete = true}).offset ==
      0);
  CHECK(numbering_of({.episode = 12, .episodes = 12, .lowest = 12, .highest = 12}, {}) == Numbering{});
  CHECK_FALSE(numbering_of({.episode = 25, .episodes = 12, .lowest = 25, .highest = 25}, first).fits);
}

TEST_CASE("Numbering: beyond the series, the folder's first file decides, or it is said",
          "[app][list_numbering]") {
  // A third part of 25 episodes after two of 12, numbered on: 30 is its 18th or its 6th.
  const EarlierParts parts{.before = {12, 24}, .complete = true};
  CHECK(numbering_of({.episode = 30, .episodes = 25, .lowest = 25, .highest = 30}, parts).offset == 24);
  CHECK(numbering_of({.episode = 30, .episodes = 25, .lowest = 13, .highest = 37}, parts).offset == 12);
  // Tracked from the middle: nothing can be written, and the list is behind.
  CHECK(numbering_of({.episode = 30, .episodes = 25, .lowest = 28, .highest = 30}, parts) ==
        Numbering{.fits = false});
  // A list already past both readings has nothing to be told.
  CHECK(numbering_of({.episode = 30, .progress = 20, .episodes = 25, .lowest = 28, .highest = 30}, parts) ==
        Numbering{});
}

TEST_CASE("Numbering: the parts before a series, films and specials left out", "[app][list_numbering]") {
  const auto media = [](const std::string& edges, const std::string& next = "null") {
    return R"({"data":{"Media":{"nextAiringEpisode":)" + next + R"(,"relations":{"edges":[)" + edges +
           "]}}}}";
  };
  const auto prequel = [](int id, const std::string& format, const std::string& episodes) {
    return R"({"relationType":"PREQUEL","node":{"id":)" + std::to_string(id) +
           R"(,"type":"ANIME","format":")" + format + R"(","episodes":)" + episodes + "}}";
  };
  const std::string sequel =
      R"({"relationType":"SEQUEL","node":{"id":9,"type":"ANIME","format":"TV","episodes":12}})";
  CHECK_FALSE(anilist_prequel(media(sequel)));
  CHECK(anilist_prequel(media(prequel(1, "MOVIE", "1") + "," + prequel(2, "TV", "24"))) ==
        Prequel{.id = 2, .episodes = 24});
  CHECK(anilist_aired(media("", R"({"episode":3})")) == 2);
  CHECK(anilist_aired(media("")) == 0);

  int questions = 0;
  const WebQueries web{.open = [&](std::string_view, std::optional<std::string_view> body, int,
                                   const std::stop_token&) -> std::expected<std::string, kirari::Refusal> {
    ++questions;
    if (body->contains("Media(id:5)")) return media(prequel(4, "TV", "11"), R"({"episode":2})");
    if (body->contains("Media(id:4)")) return media(prequel(3, "SPECIAL", "1"));
    if (body->contains("Media(id:3)")) return media(prequel(2, "TV", "11"));
    if (body->contains("Media(id:2)")) return media(prequel(1, "TV", "24"));
    if (body->contains("Media(id:1)")) return media("");
    return kirari::refuse(kirari::RefusalCode::DecodeFailed, "no network");
  }};
  const auto all = ask_earlier_parts(5, 60, web, {});
  REQUIRE(all);
  CHECK(all->before == std::vector<int>{11, 22, 46});
  CHECK(all->complete);
  CHECK(all->aired == 1);
  CHECK(questions == 5);
  // No further back than the number needs.
  questions = 0;
  const auto near = ask_earlier_parts(5, 12, web, {});
  REQUIRE(near);
  CHECK(near->before == std::vector<int>{11, 22});
  CHECK(near->complete);
  CHECK(questions == 3);
  CHECK_FALSE(ask_earlier_parts(6, 12, web, {}));
}

TEST_CASE("Numbering: the offset is kept with the folder", "[app][list_numbering]") {
  const kirari::test::ScratchDir dir("list-numbering");
  const std::filesystem::path store = dir / "series.tsv";
  FolderSeries series{.anilist_id = 142838, .episodes = 13, .title = "Part 2", .name_title = "Spy x Family"};
  REQUIRE(remember_folder_series(store, dir.path(), series));
  CHECK(folder_series(store, dir.path(), {.title = "Spy x Family", .episode = 13}) == series);
  series.offset = 12;
  REQUIRE(remember_folder_series(store, dir.path(), series));
  CHECK(folder_series(store, dir.path(), {.title = "Spy x Family", .episode = 13}) == series);
}
