// List tracking: rules (list_sync.h), folder series (series_folders.h), AniList candidates.
#include "app/play/session/list_sync.h"

#include <filesystem>
#include <format>
#include <fstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/session/anilist.h"
#include "app/play/session/list_client.h"
#include "app/play/session/list_queue.h"
#include "app/play/session/series_folders.h"
#include "app/play/session/tsv_store.h"
#include "core/text_file.h"
#include "onnx/key_lock.h"

using namespace kirari::app::play;

TEST_CASE("Tracking: an episode watched at 85%, a list that only moves forward", "[app][list_sync]") {
  CHECK_FALSE(episode_watched(84'000'000, 100'000'000, 84'000'000));
  CHECK(episode_watched(85'000'000, 100'000'000, 85'000'000));
  CHECK_FALSE(episode_watched(85'000'000, 0, 85'000'000));
  CHECK(list_update(5, {.progress = 4}, 12) == ListUpdate{.progress = 5, .completed = false});
  CHECK(list_update(12, {.progress = 11}, 12) == ListUpdate{.progress = 12, .completed = true});
  CHECK(list_update(7, {}, 0) == ListUpdate{.progress = 7, .completed = false});
  CHECK_FALSE(list_update(3, {.progress = 5}, 12));  // rewatched: the list stays at 5
  CHECK_FALSE(list_update(5, {.progress = 5}, 12));
  CHECK_FALSE(list_update(15, {.progress = 4}, 12));  // continuous numbering from another season: nothing
  // The last number of the series reached by a jump: completed only when its place in the series is sure.
  CHECK(list_update(13, {}, 13) == ListUpdate{.progress = 13, .completed = false});
  CHECK(list_update(13, {}, 13, true) == ListUpdate{.progress = 13, .completed = true});
}

TEST_CASE("Tracking: an episode clicked near its end is not watched", "[app][list_sync]") {
  constexpr std::int64_t kSecond = 1'000'000;
  constexpr std::int64_t kEpisode = 24 * 60 * kSecond;
  CHECK_FALSE(episode_watched(kEpisode * 9 / 10, kEpisode, 0));
  CHECK_FALSE(episode_watched(kEpisode * 9 / 10, kEpisode, 119 * kSecond));
  CHECK(episode_watched(kEpisode * 9 / 10, kEpisode, 120 * kSecond));
  // A short asks for a tenth of itself, not for two minutes it may not have.
  constexpr std::int64_t kShort = 3 * 60 * kSecond;
  CHECK_FALSE(episode_watched(kShort * 9 / 10, kShort, 17 * kSecond));
  CHECK(episode_watched(kShort * 9 / 10, kShort, 18 * kSecond));
  // Resumed just before 85 %, then played to the end: counted, whatever the length.
  for (const std::int64_t length : {kShort, 12 * 60 * kSecond, kEpisode, 120 * 60 * kSecond})
    CHECK(episode_watched(length, length, length * 15 / 100));
}

TEST_CASE("Tracking: AniList and MyAnimeList messages", "[app][list_sync]") {
  CHECK(anilist_save_request(154587, {.progress = 5})
            .find("SaveMediaListEntry(mediaId:154587,progress:5,status:CURRENT)") != std::string::npos);
  CHECK(anilist_save_request(1, {.progress = 12, .completed = true}).find("status:COMPLETED") !=
        std::string::npos);
  CHECK(anilist_entry(R"({"data":{"Media":{"mediaListEntry":{"progress":4}}}})").progress == 4);
  CHECK(anilist_entry(R"({"data":{"Media":{"mediaListEntry":null}}})") == ListEntry{});
  CHECK(mal_status_body({.progress = 5}) == "status=watching&num_watched_episodes=5");
  CHECK(
      mal_entry(R"({"id":52991,"my_list_status":{"status":"watching","num_episodes_watched":3}})").progress ==
      3);
  CHECK(mal_entry(R"({"id":52991})") == ListEntry{});
}

TEST_CASE("Tracking: each answer says how many episodes the series has", "[app][list_sync]") {
  CHECK(anilist_progress_request(154587).contains("Media(id:154587){episodes mediaListEntry{"));
  CHECK(anilist_entry(R"({"data":{"Media":{"episodes":28,"mediaListEntry":{"progress":4}}}})") ==
        ListEntry{.progress = 4, .episodes = 28});
  CHECK(anilist_entry(R"({"data":{"Media":{"episodes":null,"mediaListEntry":{"progress":4}}}})").episodes ==
        0);
  CHECK(kMalEntryFields.starts_with("num_episodes,"));
  CHECK(mal_entry(R"({"id":52991,"num_episodes":28,"my_list_status":{"num_episodes_watched":3}})") ==
        ListEntry{.progress = 3, .episodes = 28});
}

TEST_CASE("Tracking: a rewatch stays a rewatch (F26-03)", "[app][list_sync]") {
  const ListEntry repeating = anilist_entry(R"({"data":{"Media":{"mediaListEntry":{"progress":3,)"
                                            R"("status":"REPEATING","repeat":1}}}})");
  CHECK(repeating == ListEntry{.progress = 3, .rewatching = true, .rewatches = 1});
  const auto fourth = list_update(4, repeating, 12);
  REQUIRE(fourth);
  CHECK(anilist_save_request(1, *fourth).find("progress:4,status:REPEATING)") != std::string::npos);
  // Its last episode completes it, and counts one rewatch more.
  const auto last = list_update(12, {.progress = 11, .rewatching = true, .rewatches = 1}, 12);
  REQUIRE(last);
  CHECK(anilist_save_request(1, *last).find("progress:12,status:COMPLETED,repeat:2)") != std::string::npos);
  // MyAnimeList: "completed" with is_rewatching, its counter back to zero.
  const ListEntry mal =
      mal_entry(R"({"id":52991,"my_list_status":{"status":"completed","is_rewatching":true,)"
                R"("num_episodes_watched":0,"num_times_rewatched":2}})");
  CHECK(mal == ListEntry{.progress = 0, .rewatching = true, .rewatches = 2});
  const auto first = list_update(1, mal, 12);
  REQUIRE(first);
  CHECK(mal_status_body(*first) == "is_rewatching=true&num_watched_episodes=1");
  CHECK(mal_status_body(*list_update(12, {.progress = 11, .rewatching = true, .rewatches = 2}, 12)) ==
        "status=completed&is_rewatching=false&num_times_rewatched=3&num_watched_episodes=12");
  // An answer without the counter: it is not written, rather than put back to one.
  CHECK(kMalEntryFields.find("num_times_rewatched") != std::string_view::npos);
  const ListEntry silent = mal_entry(
      R"({"my_list_status":{"status":"completed","num_episodes_watched":11,"is_rewatching":true}})");
  CHECK_FALSE(silent.rewatches);
  CHECK(mal_status_body(*list_update(12, silent, 12)) ==
        "status=completed&is_rewatching=false&num_watched_episodes=12");
  CHECK(anilist_save_request(1, *list_update(12, silent, 12)).find("status:COMPLETED)") != std::string::npos);
  // A plain entry is written as before.
  CHECK(anilist_save_request(1, *list_update(4, {.progress = 3}, 12)).find("status:CURRENT)") !=
        std::string::npos);
}

TEST_CASE("Tracking: another title in the same folder is not sent (F26-02)", "[app][list_sync]") {
  const FolderSeries frieren{
      .anilist_id = 154587, .title = "Sousou no Frieren", .name_title = "Sousou no Frieren"};
  CHECK(tracks_file(frieren, EpisodeName{.title = "sousou no frieren", .episode = 3}));
  CHECK_FALSE(tracks_file(frieren, EpisodeName{.title = "Dandadan", .episode = 7}));
  CHECK_FALSE(tracks_file(frieren, EpisodeName{.title = "Sousou no Frieren", .season = 2, .episode = 1}));
  // A line kept before the name was noted follows its folder, as it did.
  CHECK(tracks_file(FolderSeries{.anilist_id = 154587}, EpisodeName{.title = "Dandadan", .episode = 7}));
}

TEST_CASE("Tracking: a recap or a special does not count as an episode", "[app][list_sync]") {
  CHECK(counts_in_list(episode_place("Show - 12")));
  CHECK(counts_in_list(episode_place("Show S02E05")));
  CHECK_FALSE(counts_in_list(episode_place("Show - 12.5")));
  CHECK_FALSE(counts_in_list(episode_place("Show.S00E02")));
}

TEST_CASE("Tracking: the queue keeps the highest episode of each series (F26-04)", "[app][list_sync]") {
  const auto watched = [](std::string_view title, int episode) {
    return ListWatch{.file = std::format("/v/{} - {:02}.mkv", title, episode),
                     .name = EpisodeName{.title = std::string(title), .episode = episode},
                     .anilist = true};
  };
  const FolderSeries a{.anilist_id = 1};
  const FolderSeries b{.anilist_id = 2};
  ListQueue queue;
  queue.add({.watch = watched("A", 5), .series = a});
  // The send of 5 fails; 6 and 7 are watched meanwhile.
  const auto failed = queue.next();
  REQUIRE(failed);
  queue.add({.watch = watched("A", 6), .series = a});
  queue.add({.watch = watched("A", 7), .series = a});
  queue.add({.watch = watched("A", 4), .series = a});  // a rewatched episode does not take its place
  REQUIRE(queue.next());
  CHECK(queue.next()->watch.name->episode == 7);
  // The failed send of 5, ended later, does not drop 7.
  queue.done(*failed);
  REQUIRE(queue.next());
  CHECK(queue.next()->watch.name->episode == 7);
  // A series refused for good leaves; another series is not held behind it.
  queue.add({.watch = watched("B", 2), .series = b});
  queue.done(*queue.next());
  REQUIRE(queue.next());
  CHECK(queue.next()->series == b);
  queue.done(*queue.next());
  CHECK(queue.empty());
  // No answer from MyAnimeList: A waits behind B, and AniList, which answered, is not asked again.
  ListWatch both = watched("A", 8);
  both.mal = true;
  queue.add({.watch = both, .series = a});
  queue.add({.watch = watched("B", 3), .series = b});
  queue.retry_later(*queue.next(), false, true);
  REQUIRE(queue.next());
  CHECK(queue.next()->series == b);
  queue.done(*queue.next());
  REQUIRE(queue.next());
  CHECK_FALSE(queue.next()->watch.anilist);
  CHECK(queue.next()->watch.mal);
  // The same episode again, its account corrected: both are asked.
  queue.add({.watch = both, .series = a});
  CHECK(queue.next()->watch.anilist);
  queue.done(*queue.next());
  CHECK(queue.empty());
  // AniList turned off: what waits is for MyAnimeList alone, and what only AniList wanted leaves. A send
  // under way at that moment does not bring AniList back.
  queue.add({.watch = both, .series = a});
  queue.add({.watch = watched("B", 4), .series = b});
  const auto under_way = queue.next();
  queue.keep_to(false, true);
  REQUIRE(queue.next());
  CHECK(queue.next()->series == a);
  CHECK_FALSE(queue.next()->watch.anilist);
  CHECK(queue.next()->watch.mal);
  queue.retry_later(*under_way, true, true);
  CHECK_FALSE(queue.next()->watch.anilist);
  queue.done(*queue.next());
  CHECK(queue.empty());
  // Only a 4xx that asking again cannot change.
  CHECK(refused_for_good(404));
  CHECK(refused_for_good(400));
  CHECK_FALSE(refused_for_good(401));
  CHECK_FALSE(refused_for_good(403));
  CHECK_FALSE(refused_for_good(408));
  CHECK_FALSE(refused_for_good(429));
  CHECK_FALSE(refused_for_good(500));
}

TEST_CASE("Tracking: the name's title is kept with the folder's series", "[app][list_sync]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-series-name";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "Downloads");
  const std::filesystem::path store = dir / "series.tsv";
  const FolderSeries kept{.anilist_id = 154587,
                          .title = "Sousou no Frieren",
                          .name_title = "Sousou no Frieren",
                          .name_season = 2,
                          .name_year = 2023};
  const EpisodeName second{.title = "sousou no frieren", .season = 2, .episode = 1, .year = 2023};
  REQUIRE(remember_folder_series(store, dir / "Downloads", kept));
  CHECK(folder_series(store, dir / "Downloads", second) == kept);
  // A line from before (six fields) is still read: the path as the store writes it, which Windows gives in
  // its long form where the temporary folder has a short one.
  const auto path = kirari::app::play::tsv::path_field(dir / "Downloads");
  REQUIRE(path);
  std::filesystem::remove(store);
  {
    std::ofstream old(store);
    old << "1\t154587\t-1\t28\tFrieren\t" << *path << "\n";
  }
  const auto read = folder_series(store, dir / "Downloads", second);
  REQUIRE(read);
  CHECK(read->anilist_id == 154587);
  CHECK(read->name_title.empty());
  std::filesystem::remove_all(dir);
}

TEST_CASE("Tracking: the candidate series of an AniList search", "[app][list_sync]") {
  constexpr std::string_view kAnswer =
      R"({"data":{"Page":{"media":[{"id":154587,"idMal":52991,"title":{"userPreferred":"Sousou no Frieren"},)"
      R"("seasonYear":2023,"episodes":28},{"id":182255,"idMal":59978,"title":{"userPreferred":"Sousou no )"
      R"(Frieren 2nd Season"},"seasonYear":2026,"episodes":null}]}}})";
  const auto found = anilist_candidates(kAnswer);
  REQUIRE(found.size() == 2);
  CHECK(found[0].series ==
        AniListSeries{
            .title = "Sousou no Frieren", .mal_id = 52991, .id = 154587, .year = 2023, .episodes = 28});
  CHECK(found[1].series.title == "Sousou no Frieren 2nd Season");
  CHECK(found[1].series.episodes == 0);
  CHECK(anilist_candidates_request("Frieren").find("Page(perPage:6)") != std::string::npos);
}

TEST_CASE("Tracking: a folder's series kept, \"not this folder\" too", "[app][list_sync]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-series-folders";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "Frieren");
  std::filesystem::create_directories(dir / "Other");
  const std::filesystem::path store = dir / "series.tsv";
  const EpisodeName name{.title = "Sousou no Frieren", .episode = 1};
  CHECK_FALSE(folder_series(store, dir / "Frieren", name));
  const FolderSeries frieren{
      .anilist_id = 154587, .mal_id = 52991, .episodes = 28, .title = "Sousou\tno Frieren"};
  REQUIRE(remember_folder_series(store, dir / "Frieren", frieren));
  REQUIRE(remember_folder_series(store, dir / "Other", FolderSeries{.track = false}));
  auto read = folder_series(store, dir / "Frieren", name);
  REQUIRE(read);
  CHECK(read->anilist_id == 154587);
  CHECK(read->mal_id == 52991);
  CHECK(read->title == "Sousou no Frieren");  // the tab does not break the line
  CHECK(folder_series(store, dir / "Other", name) == FolderSeries{.track = false});
  std::filesystem::remove_all(dir);
}

// Two folders of one series, the second one counting from its first episode.
TEST_CASE("Tracking: an offset is kept for its folder and its answer alone", "[app][list_sync]") {
  const kirari::test::ScratchDir dir("series-offset");
  const std::filesystem::path store = dir / "series.tsv";
  const EpisodeName name{.title = "Show", .episode = 14};
  const FolderSeries show{.anilist_id = 1, .title = "Show", .name_title = "Show"};
  for (const char* folder : {"A", "B"}) REQUIRE(remember_folder_series(store, dir / folder, show));
  const auto path = kirari::app::play::tsv::path_field(dir / "B");
  REQUIRE(path);
  CHECK_FALSE(folder_offset(store, *path, show));
  REQUIRE(remember_folder_offset(store, *path, show, 13));
  CHECK(folder_offset(store, *path, show) == 13);
  CHECK_FALSE(folder_offset(store, *path, {.anilist_id = 2, .title = "Show", .name_title = "Show"}));
  CHECK(folder_series(store, dir / "A", name) == show);
  CHECK(folder_series(store, dir / "B", name).value_or(show).offset == 13);
  REQUIRE(remember_folder_offset(store, *path, show, 12));  // no longer the answer it was found for
  CHECK(folder_series(store, dir / "B", name).value_or(show).offset == 13);
}

// A flat folder: one line per series, which an earlier version reads as the lines it knows.
TEST_CASE("Tracking: a folder keeps an answer for each of its series", "[app][list_sync]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-series-flat";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "Downloads");
  const std::filesystem::path folder = dir / "Downloads";
  const std::filesystem::path store = dir / "series.tsv";
  const auto named = [](std::string title, int season = 0) {
    return EpisodeName{.title = std::move(title), .season = season, .episode = 3};
  };
  const FolderSeries first{.anilist_id = 1, .title = "First", .name_title = "First"};
  const FolderSeries second{.anilist_id = 2, .title = "Second", .name_title = "Second"};
  const FolderSeries sequel{.anilist_id = 3, .title = "First II", .name_title = "First", .name_season = 2};
  for (const FolderSeries& one : {first, second, sequel}) REQUIRE(remember_folder_series(store, folder, one));
  CHECK(folder_series(store, folder, named("first")) == first);
  CHECK(folder_series(store, folder, named("Second")) == second);
  CHECK(folder_series(store, folder, named("First", 2)) == sequel);
  CHECK_FALSE(folder_series(store, folder, named("Third")));
  // Each line stands by itself, with the fields and the order of the earlier versions.
  const auto path = kirari::app::play::tsv::path_field(folder);
  REQUIRE(path);
  CHECK(kirari::core::read_text_file(store).value() ==
        "1\t1\t-1\t0\tFirst\t" + *path + "\tFirst\t0\t-1\t0\n" + "1\t2\t-1\t0\tSecond\t" + *path +
            "\tSecond\t0\t-1\t0\n" + "1\t3\t-1\t0\tFirst II\t" + *path + "\tFirst\t2\t-1\t0\n");
  // The same title again replaces its own line alone.
  const FolderSeries corrected{.anilist_id = 9, .title = "Other", .name_title = "SECOND"};
  REQUIRE(remember_folder_series(store, folder, corrected));
  CHECK(folder_series(store, folder, named("Second")) == corrected);
  CHECK(folder_series(store, folder, named("First")) == first);
  // "Not this folder" holds for all of them, until a series is confirmed again.
  REQUIRE(remember_folder_series(store, folder, FolderSeries{.track = false, .name_title = "First"}));
  CHECK_FALSE(folder_series(store, folder, named("Second")).value_or(first).track);
  REQUIRE(remember_folder_series(store, folder, second));
  CHECK(folder_series(store, folder, named("Second")) == second);
  CHECK_FALSE(folder_series(store, folder, named("First")));
  // A line of an earlier version, without the title of a name, holds for every file of the folder.
  {
    std::ofstream old(store);
    old << "1\t154587\t-1\t28\tFrieren\t" << *path << "\n";
  }
  CHECK(folder_series(store, folder, named("First")).value_or(first).anilist_id == 154587);
  CHECK(folder_series(store, folder, named("Second", 4)).value_or(first).anilist_id == 154587);
  std::filesystem::remove_all(dir);
}

// Another player rewriting the file at the same instant: its answer is not lost.
TEST_CASE("Tracking: an answer waits for the other player's write", "[app][list_sync]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-series-two-players";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "Frieren");
  const std::filesystem::path store = dir / "series.tsv";
  {
    const auto held = kirari::onnx::KeyLock::acquire(dir / "series.tsv.lock");
    REQUIRE(held);
    const auto refused = remember_folder_series(store, dir / "Frieren", FolderSeries{.anilist_id = 154587});
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == kirari::RefusalCode::CacheBusy);
  }
  CHECK(remember_folder_series(store, dir / "Frieren", FolderSeries{.anilist_id = 154587}));
  std::filesystem::remove_all(dir);
}

// The series the user confirmed are not rebuilt: a file present but unreadable is not rewritten as a single
// line. Here, a folder in place of the file.
TEST_CASE("Tracking: an unreadable series file is not rewritten", "[app][list_sync]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-series-unreadable";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "Frieren");
  const std::filesystem::path store = dir / "series.tsv";
  std::filesystem::create_directories(store);
  const auto refused = remember_folder_series(store, dir / "Frieren", FolderSeries{.anilist_id = 154587});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::FileUnreadable);
  CHECK_FALSE(folder_series(store, dir / "Frieren", {.title = "Sousou no Frieren", .episode = 1}));
  std::filesystem::remove_all(dir);
}
