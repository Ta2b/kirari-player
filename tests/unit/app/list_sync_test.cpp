// Le suivi des listes : règles (list_sync.h), séries des dossiers (series_folders.h), candidates d'AniList.
#include "app/play/session/list_sync.h"

#include <filesystem>
#include <format>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/session/anilist.h"
#include "app/play/session/series_folders.h"

using namespace kirari::app::play;

TEST_CASE("Suivi : un épisode vu à 85 %, une liste qui n'avance que vers l'avant", "[app][list_sync]") {
  CHECK_FALSE(episode_watched(84'000'000, 100'000'000));
  CHECK(episode_watched(85'000'000, 100'000'000));
  CHECK_FALSE(episode_watched(85'000'000, 0));
  CHECK(list_update(5, 4, 12) == ListUpdate{.progress = 5, .completed = false});
  CHECK(list_update(12, 11, 12) == ListUpdate{.progress = 12, .completed = true});
  CHECK(list_update(7, 0, 0) == ListUpdate{.progress = 7, .completed = false});
  CHECK_FALSE(list_update(3, 5, 12));  // revu : la liste reste à 5
  CHECK_FALSE(list_update(5, 5, 12));
  CHECK_FALSE(list_update(15, 4, 12));  // numérotation continue d'une autre saison : rien
}

TEST_CASE("Suivi : les messages d'AniList et de MyAnimeList", "[app][list_sync]") {
  CHECK(anilist_save_request(154587, {.progress = 5})
            .find("SaveMediaListEntry(mediaId:154587,progress:5,status:CURRENT)") != std::string::npos);
  CHECK(anilist_save_request(1, {.progress = 12, .completed = true}).find("status:COMPLETED") !=
        std::string::npos);
  CHECK(anilist_progress(R"({"data":{"Media":{"mediaListEntry":{"progress":4}}}})") == 4);
  CHECK(anilist_progress(R"({"data":{"Media":{"mediaListEntry":null}}})") == 0);
  CHECK(mal_status_body({.progress = 5}) == "status=watching&num_watched_episodes=5");
  CHECK(mal_progress(R"({"id":52991,"my_list_status":{"status":"watching","num_episodes_watched":3}})") == 3);
  CHECK(mal_progress(R"({"id":52991})") == 0);
}

TEST_CASE("Suivi : les séries candidates d'une recherche AniList", "[app][list_sync]") {
  constexpr std::string_view kAnswer =
      R"({"data":{"Page":{"media":[{"id":154587,"idMal":52991,"title":{"userPreferred":"Sousou no Frieren"},)"
      R"("seasonYear":2023,"episodes":28},{"id":182255,"idMal":59978,"title":{"userPreferred":"Sousou no )"
      R"(Frieren 2nd Season"},"seasonYear":2026,"episodes":null}]}}})";
  const auto found = anilist_candidates(kAnswer);
  REQUIRE(found.size() == 2);
  CHECK(found[0] ==
        AniListSeries{
            .title = "Sousou no Frieren", .mal_id = 52991, .id = 154587, .year = 2023, .episodes = 28});
  CHECK(found[1].title == "Sousou no Frieren 2nd Season");
  CHECK(found[1].episodes == 0);
  CHECK(anilist_candidates_request("Frieren").find("Page(perPage:6)") != std::string::npos);
}

TEST_CASE("Suivi : la série d'un dossier retenue, « pas ce dossier » aussi", "[app][list_sync]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-series-folders";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "Frieren");
  std::filesystem::create_directories(dir / "Autre");
  const std::filesystem::path store = dir / "series.tsv";
  CHECK_FALSE(folder_series(store, dir / "Frieren"));
  const FolderSeries frieren{
      .anilist_id = 154587, .mal_id = 52991, .episodes = 28, .title = "Sousou\tno Frieren"};
  REQUIRE(remember_folder_series(store, dir / "Frieren", frieren));
  REQUIRE(remember_folder_series(store, dir / "Autre", FolderSeries{.track = false}));
  auto read = folder_series(store, dir / "Frieren");
  REQUIRE(read);
  CHECK(read->anilist_id == 154587);
  CHECK(read->mal_id == 52991);
  CHECK(read->title == "Sousou no Frieren");  // la tabulation ne casse pas la ligne
  CHECK(folder_series(store, dir / "Autre") == FolderSeries{.track = false});
  std::filesystem::remove_all(dir);
}

// Les séries confirmées par l'utilisateur ne se reconstruisent pas : un fichier présent mais illisible n'est
// pas réécrit d'une seule ligne. Ici, un dossier à la place du fichier.
TEST_CASE("Suivi : un fichier des séries illisible n'est pas réécrit", "[app][list_sync]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-series-unreadable";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "Frieren");
  const std::filesystem::path store = dir / "series.tsv";
  std::filesystem::create_directories(store);
  const auto refused = remember_folder_series(store, dir / "Frieren", FolderSeries{.anilist_id = 154587});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::FileUnreadable);
  CHECK_FALSE(folder_series(store, dir / "Frieren"));
  std::filesystem::remove_all(dir);
}
