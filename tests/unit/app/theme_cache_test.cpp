// La mémoire des génériques trouvés (theme_cache.h) : relue telle qu'écrite, une recherche vaine gardée, une
// vidéo remplacée cherchée de nouveau.
#include "app/play/session/theme_cache.h"

#include <filesystem>
#include <fstream>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::app::play;

TEST_CASE("Lot 3 : les génériques trouvés se gardent par vidéo", "[app][themes]") {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / "kirari-theme-cache-test";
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
