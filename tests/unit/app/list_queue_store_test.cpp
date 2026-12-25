// The episodes waiting for the lists, kept on disk (list_queue_store.h).
#include "app/play/session/list_queue_store.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/session/tsv_store.h"
#include "core/text_file.h"

using namespace kirari::app::play;
namespace fs = std::filesystem;

namespace {

QueuedSend waiting(const fs::path& folder, int anilist_id, int episode) {
  return {.watch = {.file = folder / "Show - 05.mkv",
                    .name = EpisodeName{.title = "Show", .season = 2, .episode = episode, .year = 2019},
                    .anilist = true},
          .series = {.anilist_id = anilist_id,
                     .mal_id = 9,
                     .episodes = 24,
                     .title = "Show, the Second",
                     .name_title = "Show",
                     .name_season = 2,
                     .name_year = 2019,
                     .offset = 12},
          .numbers = {.lowest = 13, .highest = 24}};
}

}  // namespace

TEST_CASE("Waiting episodes: read back as they were, the file gone with the last", "[app][list_queue]") {
  const kirari::test::ScratchDir dir("list-queue");
  const fs::path store = dir / "lists-waiting.tsv";
  CHECK(read_waiting(store).empty());
  QueuedSend film = waiting(dir / "Films", 3, 1);
  film.watch.name = EpisodeName{.title = "The Movie", .episode = 1, .film = true};
  film.watch.anilist = false;
  film.watch.mal = true;
  film.series.offset.reset();
  const std::vector<QueuedSend> both{waiting(dir.path(), 1, 5), film};
  REQUIRE(keep_waiting(store, {}, both));
  CHECK(read_waiting(store) == both);
  REQUIRE(keep_waiting(store, both, {}));
  CHECK_FALSE(fs::exists(store));
  REQUIRE(keep_waiting(store, both, {}));  // nothing to remove
}

TEST_CASE("Waiting episodes: another open player's stay, the highest of a series wins", "[app][list_queue]") {
  const kirari::test::ScratchDir dir("list-queue");
  const fs::path store = dir / "lists-waiting.tsv";
  const QueuedSend ours = waiting(dir.path(), 1, 5);
  const QueuedSend other = waiting(dir.path(), 2, 3);
  const QueuedSend later = waiting(dir.path(), 1, 6);
  REQUIRE(keep_waiting(store, {}, {ours}));
  REQUIRE(keep_waiting(store, {}, {other, later}));  // the other player
  REQUIRE(keep_waiting(store, {ours}, {}));          // ours is sent
  const std::vector<QueuedSend> left = read_waiting(store);
  REQUIRE(left.size() == 2);
  CHECK(left[0] == later);
  CHECK(left[1] == other);
}

// A share gone since, a file that is a link: the path cannot be resolved, or leads to another folder.
TEST_CASE("Waiting episodes: the path stays as it was watched", "[app][list_queue]") {
  const kirari::test::ScratchDir dir("list-queue");
  std::error_code error;
  fs::create_directory_symlink(dir / "loop", dir / "loop", error);
  if (error) SKIP("no symbolic link here: " << error.message());
  REQUIRE_FALSE(tsv::path_field(dir / "loop" / "Show - 05.mkv"));
  const fs::path store = dir / "lists-waiting.tsv";
  const std::vector<QueuedSend> lost{waiting(dir / "loop", 1, 5)};
  REQUIRE(keep_waiting(store, {}, lost));
  CHECK(read_waiting(store) == lost);
}

TEST_CASE("Waiting episodes: a damaged line is ignored, a later version's fields stay", "[app][list_queue]") {
  const kirari::test::ScratchDir dir("list-queue");
  const fs::path store = dir / "lists-waiting.tsv";
  REQUIRE(keep_waiting(store, {}, {waiting(dir.path(), 1, 5)}));
  std::string text = *kirari::core::read_text_file(store);
  text.insert(text.size() - 1, "\tlater");
  std::ofstream(store, std::ios::binary) << "1\t0\tfive\n" << text;
  REQUIRE(keep_waiting(store, {}, {waiting(dir.path(), 2, 1)}));
  CHECK(read_waiting(store).size() == 2);
  CHECK(kirari::core::read_text_file(store)->contains("\tlater\n"));
}
