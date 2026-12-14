// La mémoire des génériques trouvés (theme_cache.h) : relue telle qu'écrite, une recherche vaine gardée, une
// vidéo remplacée cherchée de nouveau.
#include "app/play/session/theme_cache.h"

#include <filesystem>
#include <fstream>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

using namespace kirari::app::play;

TEST_CASE("Les génériques trouvés se gardent par vidéo", "[app][themes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-theme-cache-test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path store = dir / "themes.tsv";
  const std::filesystem::path video = dir / "Épisode 01.mkv";
  std::ofstream(video) << "vidéo";

  CHECK_FALSE(cached_themes(store, video));
  const EpisodeThemes found{.opening = ThemeRange{.start_us = 1'000'000, .end_us = 91'000'000}};
  REQUIRE(remember_themes(store, video, found));
  CHECK(cached_themes(store, video) == found);

  REQUIRE(remember_themes(store, video, EpisodeThemes{}));  // une recherche vaine est gardée aussi
  const auto none = cached_themes(store, video);
  REQUIRE(none);
  CHECK_FALSE(none->opening);

  std::ofstream(video) << "une autre vidéo, plus longue";  // remplacée : autre taille
  CHECK_FALSE(cached_themes(store, video));
  std::filesystem::remove_all(dir);
}

TEST_CASE("Une comparaison vaine ne se garde pas pour l'épisode voisin", "[app][themes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-theme-neighbour-test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path store = dir / "themes.tsv";
  const std::filesystem::path episode2 = dir / "Épisode 02.mkv";
  std::ofstream(episode2) << "vidéo";

  // L'épisode 1, sans opening, ne trouve rien en commun avec l'épisode 2 : l'épisode 2 reste à chercher.
  REQUIRE(remember_neighbour_themes(store, episode2, EpisodeThemes{}));
  CHECK_FALSE(cached_themes(store, episode2));
  const EpisodeThemes partial{.opening = ThemeRange{.start_us = 0, .end_us = 90'000'000}};
  REQUIRE(remember_neighbour_themes(store, episode2, partial));
  CHECK_FALSE(cached_themes(store, episode2));

  const EpisodeThemes both{.opening = ThemeRange{.start_us = 0, .end_us = 90'000'000},
                           .ending = ThemeRange{.start_us = 1'300'000'000, .end_us = 1'390'000'000}};
  REQUIRE(remember_neighbour_themes(store, episode2, both));
  CHECK(cached_themes(store, episode2) == both);
  std::filesystem::remove_all(dir);
}

TEST_CASE("Une recherche interrompue garde ce qu'elle a trouvé, et ses manques restent à chercher",
          "[app][themes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-theme-pending-test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path store = dir / "themes.tsv";
  const std::filesystem::path video = dir / "Épisode 01.mkv";
  std::ofstream(video) << "vidéo";

  // L'opening trouvé, la vidéo fermée avant les fins : rouverte, l'opening est dit, l'ending encore cherché.
  const EpisodeThemes opening{.opening = ThemeRange{.start_us = 1'047'000'000, .end_us = 1'124'000'000}};
  REQUIRE(remember_themes(store, video, opening, false));
  const auto pending = cached_search(store, video);
  REQUIRE(pending);
  CHECK(pending->themes == opening);
  CHECK_FALSE(pending->finished);

  // Finie sans ending : plus rien à chercher.
  REQUIRE(remember_themes(store, video, opening));
  const auto done = cached_search(store, video);
  REQUIRE(done);
  CHECK(done->finished);
  CHECK(cached_themes(store, video) == opening);
  std::filesystem::remove_all(dir);
}

// Une mémoire présente mais illisible (tenue par un autre programme sous Windows) n'est pas lue comme vide :
// la réécriture perdrait toutes les autres vidéos. Ici, un dossier à la place du fichier.
TEST_CASE("Une mémoire des génériques illisible n'est pas réécrite", "[app][themes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-theme-unreadable-test";
  std::filesystem::remove_all(dir);
  const std::filesystem::path store = dir / "themes.tsv";
  std::filesystem::create_directories(store);
  const std::filesystem::path video = dir / "Épisode 01.mkv";
  std::ofstream(video) << "vidéo";
  const auto refused = remember_themes(
      store, video, EpisodeThemes{.opening = ThemeRange{.start_us = 0, .end_us = 90'000'000}});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::FileUnreadable);  // à la relecture, avant toute écriture
  CHECK_FALSE(cached_themes(store, video));
  std::filesystem::remove_all(dir);
}
