// The theme search on two real files, up to the end of the comparison with the neighbour (theme_finder.h). On
// Windows, it also checks the threads the episodes are read on: the system's pool stops the process when a
// thread comes back to it in background mode (STATUS_CALLBACK_RETURNED_PRI_BACK).
#include "app/play/session/theme_finder.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <optional>
#include <string>

#ifdef _WIN32
#include <windows.h>
#endif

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

#ifdef _WIN32
// The pool's refusal, seen when it is raised: the process only stops once Windows's error reporting has
// started, and the search and this test may be over before that.
std::atomic<bool> g_pool_refusal{false};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

LONG CALLBACK note_pool_refusal(EXCEPTION_POINTERS* info) {
  constexpr DWORD kReturnedInBackground = 0xC0000720;  // STATUS_CALLBACK_RETURNED_PRI_BACK
  if (info->ExceptionRecord->ExceptionCode == kReturnedInBackground) g_pool_refusal = true;
  return EXCEPTION_CONTINUE_SEARCH;
}
#endif

}  // namespace

TEST_CASE("Themes: the comparison with the neighbouring episode goes to its end", "[app][credits]") {
#ifdef _WIN32
  REQUIRE(AddVectoredExceptionHandler(1, note_pool_refusal) != nullptr);
#endif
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
#ifdef _WIN32
  // A reading thread gives its result just before it goes back to the pool: the time for it to get there.
  CHECK_FALSE(test::eventually([] { return g_pool_refusal.load(); }, std::chrono::seconds(1)));
#endif
}

// Half of an online answer, for the first episode of a folder: its ending waits for the second one.
TEST_CASE("Themes: a search without its comparison is not finished", "[app][credits]") {
  const test::ScratchDir dir("themes-alone");
  const std::filesystem::path store = dir / "themes.tsv";
  const std::filesystem::path file = episode("theme-finder-03.mkv");
  const EpisodeThemes half{.opening = ThemeRange{.start_us = 0, .end_us = 1'000'000}};
  REQUIRE(remember_themes(store, file, half, false));
  const auto finished = [&] {
    const std::optional<CachedThemes> kept = cached_search(store, file);
    return kept && kept->finished;
  };
  {
    ThemeFinder alone(file, std::nullopt, store, ThemeSources{}, 2'000'000, nullptr);
    REQUIRE(test::eventually([&] { return alone.result().has_value(); }, std::chrono::seconds(30)));
    CHECK_FALSE(test::eventually(finished, std::chrono::seconds(1)));
  }
  // The second episode arrives: compared, the search is over.
  ThemeFinder beside(file, episode("theme-finder-04.mkv"), store, ThemeSources{}, 2'000'000, nullptr);
  CHECK(test::eventually(finished, std::chrono::seconds(30)));
}

}  // namespace kirari::app::play
