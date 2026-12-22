// The theme search on two real files, up to the end of the comparison with the neighbour (theme_finder.h). On
// Windows, it checks the thread the neighbour is read on: a pool thread that returns in background mode stops
// the process (STATUS_CALLBACK_RETURNED_PRI_BACK), and this test with it.
#include "app/play/session/theme_finder.h"

#include <chrono>
#include <filesystem>
#include <optional>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "../../support/eventually.h"
#include "../../support/scratch_dir.h"
#include "app/play/session/theme_cache.h"
#include "clip_writer.h"

namespace kirari::app::play {
namespace {

std::filesystem::path episode(const std::string& name) {
  const auto clip = media::test::write_clip(media::test::ClipSpec{
      .name = name, .frames = 50, .audio = {{.language = "jpn", .title = "", .is_default = true}}});
  REQUIRE(clip.has_value());
  return *clip;
}

}  // namespace

TEST_CASE("Themes: the comparison with the neighbouring episode goes to its end", "[app][credits]") {
  const test::ScratchDir dir("themes");
  const std::filesystem::path store = dir / "themes.tsv";
  const std::filesystem::path file = episode("theme-finder-01.mkv");
  ThemeFinder finder(file, episode("theme-finder-02.mkv"), store, ThemeSources{}, 2'000'000, nullptr);
  // Two seconds hold no opening: the only result is the empty one of a finished search, said once the starts
  // then the ends of both episodes are read, so after both reads of the neighbour.
  REQUIRE(test::eventually([&] { return finder.result().has_value(); }, std::chrono::seconds(30)));
  const std::optional<CachedThemes> kept = cached_search(store, file);
  REQUIRE(kept);
  CHECK(kept->finished);
  CHECK_FALSE(kept->themes.opening);
  CHECK_FALSE(kept->themes.ending);
}

}  // namespace kirari::app::play
