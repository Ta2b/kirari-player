// The memory of found openings and endings (theme_cache.h): read back as written, a fruitless search kept, a
// replaced video searched again.
#include "app/play/session/theme_cache.h"

#include <filesystem>
#include <fstream>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"

using namespace kirari::app::play;

TEST_CASE("Found credits are kept per video", "[app][themes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-theme-cache-test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path store = dir / "themes.tsv";
  const std::filesystem::path video = dir / "Épisode 01.mkv";
  std::ofstream(video) << "video";

  CHECK_FALSE(cached_themes(store, video));
  const EpisodeThemes found{.opening = ThemeRange{.start_us = 1'000'000, .end_us = 91'000'000}};
  REQUIRE(remember_themes(store, video, found));
  CHECK(cached_themes(store, video) == found);

  REQUIRE(remember_themes(store, video, EpisodeThemes{}));  // a fruitless search is kept too
  const auto none = cached_themes(store, video);
  REQUIRE(none);
  CHECK_FALSE(none->opening);

  std::ofstream(video) << "another video, longer";  // replaced: another size
  CHECK_FALSE(cached_themes(store, video));
  std::filesystem::remove_all(dir);
}

TEST_CASE("A fruitless comparison is not kept for the neighbouring episode", "[app][themes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-theme-neighbour-test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path store = dir / "themes.tsv";
  const std::filesystem::path episode2 = dir / "Épisode 02.mkv";
  std::ofstream(episode2) << "video";

  // Episode 1, without an opening, finds nothing in common with episode 2: episode 2 is still to be searched.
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

// An earlier version kept an opening that started up to a second before the video, and never searched again.
TEST_CASE("A kept opening that starts before the video starts with it", "[app][themes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-theme-early-test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path store = dir / "themes.tsv";
  const std::filesystem::path video = dir / "Épisode 02.mkv";
  std::ofstream(video) << "video";
  const EpisodeThemes early{.opening = ThemeRange{.start_us = -800'000, .end_us = 89'000'000},
                            .ending = ThemeRange{.start_us = 1'300'000'000, .end_us = 1'390'000'000}};
  REQUIRE(remember_themes(store, video, early));
  const auto kept = cached_search(store, video);
  REQUIRE(kept);
  CHECK(kept->finished);
  CHECK(kept->themes.opening == ThemeRange{.start_us = 0, .end_us = 89'000'000});
  CHECK(kept->themes.ending == early.ending);
  std::filesystem::remove_all(dir);
}

TEST_CASE("An interrupted search keeps what it found, and its gaps remain to be searched", "[app][themes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-theme-pending-test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path store = dir / "themes.tsv";
  const std::filesystem::path video = dir / "Épisode 01.mkv";
  std::ofstream(video) << "video";

  // The opening found, the video closed before the ends: reopened, the opening is given, the ending still
  // searched.
  const EpisodeThemes opening{.opening = ThemeRange{.start_us = 1'047'000'000, .end_us = 1'124'000'000}};
  REQUIRE(remember_themes(store, video, opening, false));
  const auto pending = cached_search(store, video);
  REQUIRE(pending);
  CHECK(pending->themes == opening);
  CHECK_FALSE(pending->finished);

  // Finished without an ending: nothing more to search.
  REQUIRE(remember_themes(store, video, opening));
  const auto done = cached_search(store, video);
  REQUIRE(done);
  CHECK(done->finished);
  CHECK(cached_themes(store, video) == opening);
  std::filesystem::remove_all(dir);
}

// A memory present but unreadable (held by another program on Windows) is not read as empty: the rewrite
// would lose all the other videos. Here, a folder in place of the file.
TEST_CASE("An unreadable credits memory is not rewritten", "[app][themes]") {
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-theme-unreadable-test";
  std::filesystem::remove_all(dir);
  const std::filesystem::path store = dir / "themes.tsv";
  std::filesystem::create_directories(store);
  const std::filesystem::path video = dir / "Épisode 01.mkv";
  std::ofstream(video) << "video";
  const auto refused = remember_themes(
      store, video, EpisodeThemes{.opening = ThemeRange{.start_us = 0, .end_us = 90'000'000}});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == kirari::RefusalCode::FileUnreadable);  // on reading back, before any write
  CHECK_FALSE(cached_themes(store, video));
  std::filesystem::remove_all(dir);
}
