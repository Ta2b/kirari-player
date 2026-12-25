// List tracking from the player's round to the services (list_tracker.h), AniList and MyAnimeList played by
// the test: nothing goes over the network.
#include "app/play/session/list_tracker.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/player/list_notices.h"
#include "app/play/session/episode_name.h"
#include "app/play/session/list_accounts.h"
#include "app/play/session/list_queue_store.h"
#include "app/play/session/series_folders.h"
#include "app/play/ui/controls.h"

using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

// The services: a question is answered by the first answer whose text it holds, and kept.
class FakeServices {
 public:
  void answer(std::string holds, std::string body, int status = 200) {
    answers_.push_back({.holds = std::move(holds), .body = std::move(body), .status = status});
  }
  // The same question is answered otherwise from now on.
  void replace(std::string_view holds, std::string body) {
    const std::scoped_lock lock(mutex_);
    for (Answer& one : answers_)
      if (one.holds == holds) one = {.holds = one.holds, .body = std::move(body)};
  }
  WebQueries queries() {
    return {
        .open = [this](std::string_view, std::optional<std::string_view> body, int,
                       const std::stop_token&) -> std::expected<std::string, kirari::Refusal> {
          const PrivateAnswer got = ask(std::string(body.value_or("")));
          if (got.status != 200) return kirari::refuse(kirari::RefusalCode::DecodeFailed, "no answer");
          return got.body;
        },
        .with_token = [this](const PrivateQuery& query, const fs::path&, int,
                             const std::stop_token& stop) -> std::expected<PrivateAnswer, kirari::Refusal> {
          if (held_) {
            ++holding_;
            while (!stop.stop_requested()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            return kirari::refuse(kirari::RefusalCode::Cancelled, "request cancelled");
          }
          return ask(std::format("{} {} {}", query.method, query.url, query.body));
        }};
  }
  // The network goes away, then comes back.
  void cut(bool cut) {
    const std::scoped_lock lock(mutex_);
    cut_ = cut;
  }
  // The services do not answer any more: a request lasts until the tracker stops.
  void hold() { held_ = true; }
  bool holding() const { return holding_ > 0; }
  int asked(std::string_view text) const {
    const std::scoped_lock lock(mutex_);
    return static_cast<int>(
        std::ranges::count_if(asked_, [&](const std::string& one) { return one.contains(text); }));
  }

 private:
  struct Answer {
    std::string holds;
    std::string body;
    int status = 200;
  };
  PrivateAnswer ask(std::string question) {
    const std::scoped_lock lock(mutex_);
    asked_.push_back(question);
    if (cut_) return {.status = 503};
    const auto found =
        std::ranges::find_if(answers_, [&](const Answer& one) { return question.contains(one.holds); });
    if (found == answers_.end()) return {.status = 500};
    return {.status = found->status, .body = found->body};
  }

  std::vector<Answer> answers_;
  mutable std::mutex mutex_;
  std::vector<std::string> asked_;
  bool cut_ = false;
  std::atomic<bool> held_ = false;
  std::atomic<int> holding_ = 0;
};

bool eventually(const std::function<bool()>& what, int patience_ms = 5000) {
  for (int waited = 0; waited < patience_ms; waited += 10) {
    if (what()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

// Both accounts connected, a folder of episodes whose series is already confirmed.
struct Scene {
  kirari::test::ScratchDir dir{"list-tracker"};
  FakeServices services;
  fs::path folder = dir / "Series";

  Scene() {
    fs::create_directories(folder);
    REQUIRE(save_list_accounts(dir / "list-accounts.tsv", {.anilist = ListAccount{.token = "a", .user = "t"},
                                                           .mal = ListAccount{.token = "m", .user = "t"}}));
  }
  void confirmed(const FolderSeries& series) {
    REQUIRE(remember_folder_series(dir / "series.tsv", folder, series));
  }
  // The next videos are of another folder, its series confirmed too.
  void move_to(const std::string& name, const FolderSeries& series) {
    folder = dir / name;
    fs::create_directories(folder);
    confirmed(series);
  }
  // An episode watched while the network is cut: asked for once, still waiting.
  void watch_cut(ListTracker& tracker, const std::string& name, int lists = 2) {
    services.cut(true);
    tracker.follow(at(name, 0.01));
    REQUIRE(eventually([&] { return tracker.folder_series().has_value(); }));
    const int before = services.asked("");
    tracker.follow(at(name, 0.9));
    REQUIRE(eventually([&] { return services.asked("") >= before + lists; }));
  }
  ListWatch at(const std::string& name, double share) const {
    const fs::path file = folder / (name + ".mkv");
    return {.file = file,
            .name = file_episode_name(file),
            .position_us = static_cast<std::int64_t>(share * 1'400'000'000),
            .duration_us = 1'400'000'000,
            .played_us = static_cast<std::int64_t>(share * 1'400'000'000),
            .anilist = true,
            .mal = true};
  }
  // An episode opened then watched to its end; what the tracker had to say.
  std::vector<ListSent> watch(ListTracker& tracker, const std::string& name) const {
    tracker.follow(at(name, 0.01));
    REQUIRE(eventually([&] { return tracker.folder_series().has_value(); }));
    tracker.follow(at(name, 0.9));
    std::vector<ListSent> said;
    CHECK(eventually([&] {
      for (ListSent& one : tracker.take_sent()) said.push_back(one);
      return !said.empty();
    }));
    return said;
  }
};

constexpr std::string_view kSpyParts =
    R"({"data":{"Media":{"nextAiringEpisode":null,"relations":{"edges":[)"
    R"({"relationType":"ADAPTATION","node":{"id":108556,"type":"MANGA","format":"MANGA","episodes":null}},)"
    R"({"relationType":"PREQUEL","node":{"id":140960,"type":"ANIME","format":"TV","episodes":12}}]}}}})";
constexpr std::string_view kNoPart = R"({"data":{"Media":{"relations":{"edges":[]}}}})";

constexpr std::string_view kNoCandidate = R"({"data":{"Page":{"media":[]}}})";

}  // namespace

TEST_CASE("Lists: a refused key is said even when the other list moved", "[app][list_tracker]") {
  Controls controls;
  const std::vector<ListSent> news{{.service = ListService::AniList, .outcome = ListOutcome::SignedOut},
                                   {.service = ListService::MyAnimeList, .episode = 12}};
  constexpr std::int64_t kNow = 1'000'000;
  tell_lists(controls, news, kNow);
  bool refused = false;
  bool moved = false;
  for (std::int64_t t = kNow; t < kNow + 12'000'000; t += 100'000) {
    const std::string shown(controls.toast(t).value_or(""));
    refused = refused || shown.contains("AniList: the key was refused");
    moved = moved || shown.contains("MyAnimeList: episode 12");
  }
  CHECK(refused);
  CHECK(moved);
}

TEST_CASE("Lists: two lists that moved make one message", "[app][list_tracker]") {
  Controls controls;
  std::vector<ListSent> news{{.service = ListService::AniList, .episode = 12},
                             {.service = ListService::MyAnimeList, .episode = 12}};
  tell_lists(controls, news, 0);
  CHECK(controls.toast(500'000) == "AniList, MyAnimeList: episode 12 marked as watched");
  news[1].outcome = ListOutcome::Completed;
  tell_lists(controls, news, 0);
  const std::string both(controls.toast(500'000).value_or(""));
  CHECK(both.contains("AniList: episode 12 marked as watched"));
  CHECK(both.contains("MyAnimeList: series completed"));
}

TEST_CASE("Lists: a refused key stays told in the menu until the account changes", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 1, .mal_id = 2, .episodes = 24, .title = "Show", .name_title = "Show"});
  scene.services.answer("Media(id:1)", R"({"errors":[{"message":"Invalid token"}]})", 400);
  scene.services.answer("anime/2?", R"({"id":2,"my_list_status":{"num_episodes_watched":4}})");
  scene.services.answer("PATCH", "{}");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  const ListSent refused{.service = ListService::AniList, .outcome = ListOutcome::SignedOut};
  CHECK(std::ranges::contains(scene.watch(tracker, "Show - 05"), refused));
  CHECK(tracker.troubles() == std::vector<ListSent>{refused});
  tracker.follow(scene.at("Show - 06", 0.01));
  CHECK(tracker.troubles() == std::vector<ListSent>{refused});
  tracker.accounts_changed();
  CHECK(tracker.troubles().empty());
}

TEST_CASE("Lists: an episode refused is sent again once its cause is corrected", "[app][list_tracker]") {
  Scene scene;
  scene.services.answer("SaveMediaListEntry", "{}");
  scene.services.answer("relations", std::string(kNoPart));
  SECTION("the account is connected again") {
    scene.confirmed({.anilist_id = 1, .episodes = 24, .title = "Show", .name_title = "Show"});
    scene.services.answer("Media(id:1)", R"({"errors":[{"message":"Invalid token"}]})", 400);
    ListTracker tracker(scene.dir.path(), scene.services.queries());
    CHECK(scene.watch(tracker, "Show - 05").front().outcome == ListOutcome::SignedOut);
    scene.services.replace("Media(id:1)",
                           R"({"data":{"Media":{"episodes":24,"mediaListEntry":{"progress":4}}}})");
    tracker.accounts_changed();
    REQUIRE(eventually([&] { return tracker.folder_series().has_value(); }));
    // The player's rounds go on, the video is not opened again.
    CHECK(eventually([&] {
      tracker.follow(scene.at("Show - 05", 0.95));
      return scene.services.asked("progress:5,status:CURRENT") == 1;
    }));
  }
  SECTION("the series is changed") {
    scene.confirmed({.anilist_id = 7, .title = "Show", .name_title = "Show"});
    scene.services.answer("Media(id:7)", R"({"data":{"Media":{"episodes":4,"mediaListEntry":null}}})");
    scene.services.answer("Media(id:8)",
                          R"({"data":{"Media":{"episodes":12,"mediaListEntry":{"progress":4}}}})");
    scene.services.answer("Page", R"({"data":{"Page":{"media":[{"id":8,"idMal":9,"title":{"userPreferred":)"
                                  R"("Show Part 2"},"seasonYear":2024,"episodes":12}]}}})");
    ListTracker tracker(scene.dir.path(), scene.services.queries());
    CHECK(scene.watch(tracker, "Show - 05").front().outcome == ListOutcome::OutsideSeries);
    tracker.forget_folder();
    REQUIRE(eventually([&] { return tracker.question().has_value(); }));
    tracker.answer(scene.folder, tracker.question()->candidates.front());
    CHECK(eventually([&] {
      tracker.follow(scene.at("Show - 05", 0.95));
      return scene.services.asked("progress:5,status:CURRENT") == 1;
    }));
  }
}

TEST_CASE("Lists: the episode count announced later completes the series", "[app][list_tracker]") {
  Scene scene;
  // Confirmed at its first episode, when nobody knew how many there would be.
  scene.confirmed({.anilist_id = 182255, .mal_id = 59978, .title = "Show", .name_title = "Show"});
  scene.services.answer("SaveMediaListEntry", "{}");
  scene.services.answer("PATCH", "{}");
  scene.services.answer(
      "Media(id:182255)",
      R"({"data":{"Media":{"episodes":12,"mediaListEntry":{"progress":11,"status":"CURRENT","repeat":0}}}})");
  scene.services.answer("anime/59978?", R"({"id":59978,"num_episodes":12,"my_list_status":)"
                                        R"({"status":"watching","num_episodes_watched":11}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  scene.watch(tracker, "Show - 12");
  CHECK(scene.services.asked("progress:12,status:COMPLETED") == 1);
  CHECK(scene.services.asked("status=completed&num_watched_episodes=12") == 1);
}

TEST_CASE("Lists: a second cour numbered on starts at its first episode", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed(
      {.anilist_id = 142838, .episodes = 13, .title = "Spy x Family Part 2", .name_title = "Spy x Family"});
  scene.services.answer("SaveMediaListEntry", "{}");
  scene.services.answer("Media(id:142838){nextAiring", std::string(kSpyParts));
  scene.services.answer("Media(id:140960){nextAiring", std::string(kNoPart));
  scene.services.answer("Media(id:142838)", R"({"data":{"Media":{"episodes":13,"mediaListEntry":null}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  scene.watch(tracker, "[SubsPlease] Spy x Family - 13 (1080p)");
  CHECK(scene.services.asked("status:COMPLETED") == 0);
  CHECK(scene.services.asked("progress:1,status:CURRENT") == 1);
  CHECK(tracker.folder_series()->offset == 12);
  // Kept with the folder: the next file does not ask for the parts again, even two episodes further.
  const int asked = scene.services.asked("relations");
  scene.watch(tracker, "[SubsPlease] Spy x Family - 15 (1080p)");
  CHECK(scene.services.asked("progress:3,status:CURRENT") == 1);
  CHECK(scene.services.asked("relations") == asked);
}

TEST_CASE("Lists: the extras of a dated series are not its first episode", "[app][list_tracker]") {
  // The last two are not extras the player knows by their tag.
  for (const std::string extra :
       {"Spy x Family (2022) [NCOP][1080p]", "Spy x Family (2022) [Menu01]", "Spy x Family (2022) NCOP1a",
        "Spy x Family (2022) [OVA]", "Spy x Family (2022) [Interview]", "Spy x Family (2022) [Making of]"}) {
    INFO(extra);
    Scene scene;
    scene.confirmed(
        {.anilist_id = 142838, .episodes = 13, .title = "Spy x Family Part 2", .name_title = "Spy x Family"});
    scene.services.answer("SaveMediaListEntry", "{}");
    scene.services.answer("Media(id:142838){nextAiring", std::string(kSpyParts));
    scene.services.answer("Media(id:140960){nextAiring", std::string(kNoPart));
    scene.services.answer("Media(id:142838)", R"({"data":{"Media":{"episodes":13,"mediaListEntry":null}}})");
    const std::string episode = "Spy x Family (2022) - 13";
    for (const std::string& name : {episode, extra}) std::ofstream(scene.at(name, 0).file) << "x";
    ListTracker tracker(scene.dir.path(), scene.services.queries());
    // Its number does not count among those of the folder.
    scene.watch(tracker, episode);
    CHECK(scene.services.asked("progress:1,status:CURRENT") == 1);
    CHECK(scene.services.asked("SaveMediaListEntry") == 1);
    // Watched, it moves nothing.
    tracker.follow(scene.at(extra, 0.01));
    tracker.follow(scene.at(extra, 0.95));
    CHECK_FALSE(eventually([&] { return scene.services.asked("SaveMediaListEntry") > 1; }, 300));
    CHECK_FALSE(tracker.question());
  }
}

TEST_CASE("Lists: a film AniList cuts into its shorts goes to the list", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed(
      {.anilist_id = 1462, .episodes = 3, .title = "MEMORIES", .name_title = "Memories", .name_year = 1995});
  scene.services.answer("SaveMediaListEntry", "{}");
  scene.services.answer("Media(id:1462)", R"({"data":{"Media":{"episodes":3,"mediaListEntry":null}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  scene.watch(tracker, "Memories (1995) [1080p]");
  CHECK(scene.services.asked("mediaId:1462,progress:1") == 1);
}

TEST_CASE("Lists: two versions of one series in a folder each have their question", "[app][list_tracker]") {
  Scene scene;
  scene.services.answer(
      "Page",
      R"({"data":{"Page":{"media":[)"
      R"({"id":136,"idMal":136,"title":{"userPreferred":"HUNTER X HUNTER","romaji":"HUNTER X HUNTER"},)"
      R"("seasonYear":1999,"episodes":62},)"
      R"json({"id":11061,"idMal":11061,"title":{"userPreferred":"HUNTER X HUNTER (2011)",)json"
      R"json("romaji":"HUNTER X HUNTER (2011)"},)json"
      R"("seasonYear":2011,"episodes":148}]}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  const auto confirm = [&](const std::string& name) {
    tracker.follow(scene.at(name, 0.01));
    CHECK(eventually([&] { return tracker.question().has_value(); }));
    if (!tracker.question()) return 0;
    const SeriesQuestion question = *tracker.question();
    tracker.answer(question.folder, question.candidates.front());
    return question.candidates.front().id;
  };
  CHECK(confirm("Hunter x Hunter (1999) - 03") == 136);
  CHECK(confirm("Hunter x Hunter (2011) - 01") == 11061);
  // Each file finds its own again, without the card.
  tracker.follow(scene.at("Hunter x Hunter (1999) - 04", 0.01));
  REQUIRE(eventually([&] { return tracker.folder_series() || tracker.question(); }));
  CHECK(tracker.folder_series().value_or(FolderSeries{}).anilist_id == 136);
}

TEST_CASE("Lists: a jump to the last episode, its numbering unknown, leaves the series open",
          "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 7, .title = "Show", .name_title = "Show"});
  scene.services.answer("SaveMediaListEntry", "{}");
  // A part before it, whose length AniList does not know.
  scene.services.answer("relations",
                        R"({"data":{"Media":{"relations":{"edges":[{"relationType":"PREQUEL","node":)"
                        R"({"id":6,"type":"ANIME","format":"TV","episodes":null}}]}}}})");
  scene.services.answer("Media(id:7)", R"({"data":{"Media":{"episodes":13,"mediaListEntry":null}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  const std::vector<ListSent> open{
      {.service = ListService::AniList, .outcome = ListOutcome::LeftOpen, .episode = 13}};
  CHECK(scene.watch(tracker, "Show - 13") == open);
  CHECK(tracker.troubles() == open);
  CHECK(scene.services.asked("progress:13,status:CURRENT") == 1);
  CHECK_FALSE(tracker.folder_series()->offset);
}

TEST_CASE("Lists: a number outside the series is said, not written", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 7, .title = "Show", .name_title = "Show"});
  scene.services.answer("relations", std::string(kNoPart));
  scene.services.answer("Media(id:7)", R"({"data":{"Media":{"episodes":12,"mediaListEntry":null}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  CHECK(scene.watch(tracker, "Show - 25") ==
        std::vector<ListSent>{
            {.service = ListService::AniList, .outcome = ListOutcome::OutsideSeries, .episode = 25}});
  CHECK(scene.services.asked("SaveMediaListEntry") == 0);
}

TEST_CASE("Lists: a sequel AniList does not know by its season is asked by its title",
          "[app][list_tracker]") {
  Scene scene;
  scene.services.answer("Season 4", std::string(kNoCandidate));
  scene.services.answer("Demon Slayer",
                        R"({"data":{"Page":{"media":[{"id":166240,"idMal":55701,"title":{"userPreferred":)"
                        R"("Kimetsu no Yaiba: Hashira Geiko-hen"},"seasonYear":2024,"episodes":8}]}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  tracker.follow(scene.at("Demon.Slayer.Kimetsu.no.Yaiba.S04E01.1080p.WEB.H264-GRP", 0.01));
  REQUIRE(eventually([&] { return tracker.question().has_value(); }));
  CHECK(tracker.question()->candidates.front().title == "Kimetsu no Yaiba: Hashira Geiko-hen");
  CHECK(tracker.take_sent().empty());
}

TEST_CASE("Lists: a series AniList does not have is said", "[app][list_tracker]") {
  Scene scene;
  scene.services.answer("Page", std::string(kNoCandidate));
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  tracker.follow(scene.at("Home Videos S02E01", 0.01));
  const std::vector<ListSent> unknown{{.outcome = ListOutcome::UnknownSeries, .title = "Home Videos"}};
  REQUIRE(eventually([&] { return !tracker.troubles().empty(); }));
  CHECK(tracker.troubles() == unknown);
  CHECK(tracker.take_sent() == unknown);
  CHECK_FALSE(tracker.question());
  // Another title of the folder is its own question.
  tracker.follow(scene.at("Another Show S01E01", 0.01));
  const std::vector<ListSent> other{{.outcome = ListOutcome::UnknownSeries, .title = "Another Show"}};
  CHECK(eventually([&] { return tracker.troubles() == other; }));
}

TEST_CASE("Lists: a series AniList does not have is said once", "[app][list_tracker]") {
  Scene scene;
  scene.services.answer("Page", std::string(kNoCandidate));
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  std::vector<ListSent> said;
  const auto open = [&](const std::string& name) {
    tracker.follow(scene.at(name, 0.01));
    REQUIRE(eventually([&] { return !tracker.troubles().empty(); }));  // the menu says it each time
    for (ListSent& one : tracker.take_sent()) said.push_back(one);
    tracker.end_video();
  };
  open("Home Videos S01E01");
  open("Home Videos S01E02");
  open("home videos S01E03");
  CHECK(said.size() == 1);
  open("Other Videos S01E01");
  CHECK(said.size() == 2);
}

TEST_CASE("Lists: an episode the network held back goes during another series, named",
          "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 1, .mal_id = 2, .episodes = 24, .title = "Show", .name_title = "Show"});
  scene.services.answer("SaveMediaListEntry", "{}");
  scene.services.answer("PATCH", "{}");
  scene.services.answer("Media(id:1)",
                        R"({"data":{"Media":{"episodes":24,"mediaListEntry":{"progress":4}}}})");
  scene.services.answer("anime/2?", R"({"num_episodes":24,"my_list_status":{"num_episodes_watched":4}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  scene.watch_cut(tracker, "Show - 05");
  tracker.end_video();
  CHECK_FALSE(tracker.folder_series());
  scene.move_to("Other", {.anilist_id = 7, .title = "Other", .name_title = "Other"});
  scene.services.cut(false);
  tracker.follow(scene.at("Other - 01", 0.01));
  std::vector<ListSent> said;
  CHECK(eventually([&] {
    for (ListSent& one : tracker.take_sent()) said.push_back(one);
    return said.size() == 2;
  }));
  CHECK(scene.services.asked("progress:5,status:CURRENT") == 1);
  CHECK(said == std::vector<ListSent>{{.service = ListService::AniList, .episode = 5, .title = "Show"},
                                      {.service = ListService::MyAnimeList, .episode = 5, .title = "Show"}});
  Controls controls;
  tell_lists(controls, said, 0);
  CHECK(controls.toast(500'000) == "Show · AniList, MyAnimeList: episode 5 marked as watched");
}

TEST_CASE("Lists: a trouble of another series is not the current folder's", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 1, .title = "Show", .name_title = "Show"});
  scene.services.answer("relations", std::string(kNoPart));
  scene.services.answer("Media(id:1)", R"({"data":{"Media":{"episodes":12,"mediaListEntry":null}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  scene.services.cut(true);
  tracker.follow(scene.at("Show - 25", 0.01));
  REQUIRE(eventually([&] { return tracker.folder_series().has_value(); }));
  tracker.follow(scene.at("Show - 25", 0.9));
  REQUIRE(eventually([&] { return scene.services.asked("Media(id:1)") > 0; }));
  tracker.end_video();
  scene.move_to("Other", {.anilist_id = 7, .title = "Other", .name_title = "Other"});
  scene.services.cut(false);
  tracker.follow(scene.at("Other - 01", 0.01));
  std::vector<ListSent> said;
  CHECK(eventually([&] {
    for (ListSent& one : tracker.take_sent()) said.push_back(one);
    return !said.empty();
  }));
  CHECK(said ==
        std::vector<ListSent>{{.outcome = ListOutcome::OutsideSeries, .episode = 25, .title = "Show"}});
  CHECK(tracker.troubles().empty());
}

TEST_CASE("Lists: turned off between two videos, what waited is not sent", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 1, .mal_id = 2, .episodes = 24, .title = "Show", .name_title = "Show"});
  scene.services.answer("PATCH", "{}");
  scene.services.answer("anime/2?", R"({"num_episodes":24,"my_list_status":{"num_episodes_watched":4}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  scene.watch_cut(tracker, "Show - 05");
  tracker.end_video();
  const int asked = scene.services.asked("Media(id:1)");
  tracker.keep_to(false, true);  // AniList unticked on the home screen
  scene.services.cut(false);
  ListWatch next = scene.at("Show - 06", 0.01);
  next.anilist = false;
  tracker.follow(next);
  CHECK(eventually([&] { return scene.services.asked("num_watched_episodes=5") == 1; }));
  CHECK(scene.services.asked("Media(id:1)") == asked);
}

// Watched on a train, Kirari closed before the network is back.
TEST_CASE("Lists: an episode still waiting when the player closes goes at the next video",
          "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 1, .mal_id = 2, .episodes = 24, .title = "Show", .name_title = "Show"});
  scene.services.answer("SaveMediaListEntry", "{}");
  scene.services.answer("PATCH", "{}");
  scene.services.answer("Media(id:1)",
                        R"({"data":{"Media":{"episodes":24,"mediaListEntry":{"progress":4}}}})");
  scene.services.answer("anime/2?", R"({"num_episodes":24,"my_list_status":{"num_episodes_watched":4}})");
  const fs::path store = scene.dir / "lists-waiting.tsv";
  {
    ListTracker tracker(scene.dir.path(), scene.services.queries());
    scene.watch_cut(tracker, "Show - 05");
  }
  const std::vector<QueuedSend> waiting = read_waiting(store);
  REQUIRE(waiting.size() == 1);
  CHECK(waiting[0].watch.name == scene.at("Show - 05", 0.9).name);
  CHECK(waiting[0].series == *folder_series(scene.dir / "series.tsv", scene.folder, *waiting[0].watch.name));

  scene.services.cut(false);
  scene.move_to("Other", {.anilist_id = 7, .title = "Other", .name_title = "Other"});
  std::vector<ListSent> said;
  {
    ListTracker tracker(scene.dir.path(), scene.services.queries());
    tracker.follow(scene.at("Other - 01", 0.01));
    CHECK(eventually([&] {
      for (ListSent& one : tracker.take_sent()) said.push_back(one);
      return said.size() == 2;
    }));
    CHECK(eventually([&] { return !fs::exists(store); }));
  }
  CHECK(scene.services.asked("progress:5,status:CURRENT") == 1);
  CHECK(said == std::vector<ListSent>{{.service = ListService::AniList, .episode = 5, .title = "Show"},
                                      {.service = ListService::MyAnimeList, .episode = 5, .title = "Show"}});
}

// The twelve episodes of the part before could make 13 the first one: the folder says it is not.
TEST_CASE("Lists: an episode kept keeps its number when its disk is gone", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed(
      {.anilist_id = 142838, .episodes = 24, .title = "Spy x Family Part 2", .name_title = "Spy x Family"});
  scene.services.answer("SaveMediaListEntry", "{}");
  scene.services.answer("Media(id:142838){nextAiring", std::string(kSpyParts));
  scene.services.answer("Media(id:140960){nextAiring", std::string(kNoPart));
  scene.services.answer("Media(id:142838)", R"({"data":{"Media":{"episodes":24,"mediaListEntry":null}}})");
  for (int i = 1; i <= 24; ++i)
    std::ofstream(scene.at(std::format("Spy x Family - {:02}", i), 0).file) << "x";
  {
    ListTracker tracker(scene.dir.path(), scene.services.queries());
    scene.watch_cut(tracker, "Spy x Family - 13", 1);
  }
  fs::remove_all(scene.folder);
  scene.services.cut(false);
  scene.move_to("Other", {.anilist_id = 7, .title = "Other", .name_title = "Other"});
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  tracker.follow(scene.at("Other - 01", 0.01));
  CHECK(eventually([&] { return scene.services.asked("SaveMediaListEntry") == 1; }));
  CHECK(scene.services.asked("progress:13,status:CURRENT") == 1);
}

// Once the episode is written, its answer lost here, the list no longer says that it was the next one.
TEST_CASE("Lists: the numbering found during another series' video is kept", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 101, .episodes = 25, .title = "Show Part 2", .name_title = "Show"});
  scene.services.answer("SaveMediaListEntry", "", 503);
  scene.services.answer(
      "Media(id:101){nextAiring",
      R"({"data":{"Media":{"nextAiringEpisode":null,"relations":{"edges":[{"relationType":"PREQUEL",)"
      R"("node":{"id":100,"type":"ANIME","format":"TV","episodes":13}}]}}}})");
  scene.services.answer("Media(id:100){nextAiring", std::string(kNoPart));
  scene.services.answer("Media(id:101)",
                        R"({"data":{"Media":{"episodes":25,"mediaListEntry":{"progress":3}}}})");
  for (int i = 14; i <= 20; ++i) std::ofstream(scene.at(std::format("Show - {}", i), 0).file) << "x";
  {
    ListTracker tracker(scene.dir.path(), scene.services.queries());
    scene.watch_cut(tracker, "Show - 17", 1);
  }
  const ListWatch reopened = scene.at("Show - 17", 0.01);
  scene.services.cut(false);
  scene.move_to("Other", {.anilist_id = 7, .title = "Other", .name_title = "Other"});
  {
    ListTracker tracker(scene.dir.path(), scene.services.queries());
    tracker.follow(scene.at("Other - 01", 0.01));
    CHECK(eventually([&] { return scene.services.asked("progress:4,") == 1; }));
  }
  const auto kept =
      folder_series(scene.dir / "series.tsv", reopened.file.parent_path(), reopened.name.value());
  REQUIRE(kept);
  CHECK(kept->offset == 13);
  // AniList had taken the write: the episode sent again is already in the list.
  REQUIRE(fs::exists(scene.dir / "lists-waiting.tsv"));
  scene.services.replace("Media(id:101)",
                         R"({"data":{"Media":{"episodes":25,"mediaListEntry":{"progress":4}}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  tracker.follow(scene.at("Other - 02", 0.01));
  CHECK(eventually([&] { return !fs::exists(scene.dir / "lists-waiting.tsv"); }));
  CHECK(scene.services.asked("SaveMediaListEntry") == 1);
}

TEST_CASE("Lists: what waited goes during a video that is not an episode", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 1, .mal_id = 2, .episodes = 24, .title = "Show", .name_title = "Show"});
  {
    ListTracker tracker(scene.dir.path(), scene.services.queries());
    scene.watch_cut(tracker, "Show - 05");
  }
  const int asked = scene.services.asked("");
  scene.services.cut(false);
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  std::this_thread::sleep_for(std::chrono::milliseconds(50));  // its thread waits for the first round
  tracker.follow({.file = scene.dir / "clip.mkv", .anilist = true, .mal = true});
  CHECK(eventually([&] { return scene.services.asked("") > asked; }));
}

TEST_CASE("Lists: closing during a send keeps its episode, and the one watched meanwhile",
          "[app][list_tracker]") {
  for (const bool next_watched : {false, true}) {
    CAPTURE(next_watched);
    Scene scene;
    scene.confirmed({.anilist_id = 1, .mal_id = 2, .episodes = 24, .title = "Show", .name_title = "Show"});
    scene.services.hold();
    {
      ListTracker tracker(scene.dir.path(), scene.services.queries());
      tracker.follow(scene.at("Show - 05", 0.01));
      REQUIRE(eventually([&] { return tracker.folder_series().has_value(); }));
      tracker.follow(scene.at("Show - 05", 0.9));
      REQUIRE(eventually([&] { return scene.services.holding(); }));
      if (next_watched) tracker.follow(scene.at("Show - 06", 0.9));
    }
    const std::vector<QueuedSend> waiting = read_waiting(scene.dir / "lists-waiting.tsv");
    REQUIRE(waiting.size() == 1);
    CHECK(waiting[0].watch.name->episode == (next_watched ? 6 : 5));
  }
}

TEST_CASE("Lists: an episode kept for a list turned off since is not sent to it", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 1, .mal_id = 2, .episodes = 24, .title = "Show", .name_title = "Show"});
  scene.services.answer("PATCH", "{}");
  scene.services.answer("anime/2?", R"({"num_episodes":24,"my_list_status":{"num_episodes_watched":4}})");
  {
    ListTracker tracker(scene.dir.path(), scene.services.queries());
    scene.watch_cut(tracker, "Show - 05");
  }
  const int asked = scene.services.asked("Media(id:1)");
  scene.services.cut(false);
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  ListWatch next = scene.at("Show - 06", 0.01);
  next.anilist = false;
  tracker.follow(next);
  CHECK(eventually([&] { return scene.services.asked("num_watched_episodes=5") == 1; }));
  CHECK(scene.services.asked("Media(id:1)") == asked);
}

// The interface tells the tracker before the player's next round does.
TEST_CASE("Lists: a list turned on during the video follows it", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 1, .title = "Show", .name_title = "Show"});
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  ListWatch off = scene.at("Show - 05", 0.01);
  off.anilist = off.mal = false;
  tracker.follow(off);
  tracker.keep_to(true, true);
  tracker.follow(scene.at("Show - 05", 0.02));
  CHECK(eventually([&] { return tracker.folder_series().has_value(); }));
}

TEST_CASE("Lists: two series of one folder are each asked once", "[app][list_tracker]") {
  Scene scene;
  scene.services.answer("First Show",
                        R"({"data":{"Page":{"media":[{"id":5,"idMal":6,"title":{)"
                        R"("userPreferred":"First Show"},"seasonYear":2024,"episodes":12}]}}})");
  scene.services.answer("Second Show",
                        R"({"data":{"Page":{"media":[{"id":7,"idMal":8,"title":{)"
                        R"("userPreferred":"Second Show"},"seasonYear":2024,"episodes":12}]}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  const auto confirm = [&](const std::string& name) {
    tracker.follow(scene.at(name, 0.01));
    REQUIRE(eventually([&] { return tracker.question().has_value(); }));
    const SeriesQuestion question = *tracker.question();
    tracker.answer(question.folder, question.candidates.front());
  };
  confirm("First Show - 01");
  confirm("Second Show - 01");
  // The next episodes find their own series, without the card.
  for (const std::string name : {"First Show - 02", "Second Show - 02", "First Show - 03"}) {
    CAPTURE(name);
    tracker.follow(scene.at(name, 0.01));
    REQUIRE(eventually([&] { return tracker.folder_series() || tracker.question(); }));
    CHECK_FALSE(tracker.question());
    CHECK(tracker.folder_series().value_or(FolderSeries{}).name_title == name.substr(0, name.find(" -")));
  }
  // "Change" is about the current series: the other one stays.
  tracker.forget_folder();
  REQUIRE(eventually([&] { return tracker.question().has_value(); }));
  tracker.follow(scene.at("Second Show - 03", 0.01));
  REQUIRE(eventually([&] { return tracker.folder_series() || tracker.question(); }));
  CHECK_FALSE(tracker.question());
  // "Not this folder" is about all of them.
  tracker.forget_folder();
  REQUIRE(eventually([&] { return tracker.question().has_value(); }));
  tracker.answer(scene.folder, std::nullopt);
  tracker.follow(scene.at("First Show - 04", 0.01));
  REQUIRE(eventually([&] { return tracker.folder_series() || tracker.question(); }));
  CHECK(tracker.folder_series().value_or(FolderSeries{}).track == false);
}

TEST_CASE("Lists: a question left without an answer goes with its video", "[app][list_tracker]") {
  Scene scene;
  scene.services.answer("Page", R"({"data":{"Page":{"media":[{"id":5,"idMal":6,"title":{"userPreferred":)"
                                R"("Show"},"seasonYear":2024,"episodes":8}]}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  tracker.follow(scene.at("Show - 01", 0.01));
  REQUIRE(eventually([&] { return tracker.question().has_value(); }));
  tracker.end_video();
  CHECK_FALSE(tracker.question());
  // Tracking turned off meanwhile: nothing asks again.
  tracker.follow({.file = scene.folder / "Show - 02.mkv"});
  CHECK_FALSE(tracker.question());
}

TEST_CASE("Lists: a click near the end of an episode does not move the list", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 1, .title = "Show", .name_title = "Show"});
  scene.services.answer("SaveMediaListEntry", "{}");
  scene.services.answer("Media(id:1)",
                        R"({"data":{"Media":{"episodes":24,"mediaListEntry":{"progress":3}}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  tracker.follow(scene.at("Show - 12", 0.01));
  REQUIRE(eventually([&] { return tracker.folder_series().has_value(); }));
  ListWatch clicked = scene.at("Show - 12", 0.9);
  clicked.played_us = 20'000'000;
  tracker.follow(clicked);
  // The next episode is the first question asked: the twelfth was not queued before it.
  scene.watch(tracker, "Show - 04");
  CHECK(scene.services.asked("progress:4,status:CURRENT") == 1);
  CHECK(scene.services.asked("progress:12") == 0);
}

TEST_CASE("Lists: a video opened again counts again", "[app][list_tracker]") {
  Scene scene;
  scene.confirmed({.anilist_id = 1, .title = "Show", .name_title = "Show"});
  scene.services.answer("SaveMediaListEntry", "{}");
  scene.services.answer("Media(id:1)",
                        R"({"data":{"Media":{"episodes":24,"mediaListEntry":{"progress":4}}}})");
  ListTracker tracker(scene.dir.path(), scene.services.queries());
  scene.watch(tracker, "Show - 05");
  tracker.end_video();
  scene.watch(tracker, "Show - 05");
  CHECK(scene.services.asked("progress:5,status:CURRENT") == 2);
}
