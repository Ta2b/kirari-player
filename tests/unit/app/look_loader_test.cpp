// LookLoader's lifetime. Its thread is joined on destruction, never detached: a detached thread logged after
// close_log and called SDL after SDL_Quit. Under TSan ("Cœur (tsan)" job), a race between the thread and
// destruction shows here.
#include <chrono>
#include <filesystem>
#include <optional>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/live/chain.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

TEST_CASE("LookLoader détruit juste après une demande, puis pendant une rafale (A30-07)", "[app][looks]") {
  const std::filesystem::path luts = kirari::test::scratch_root() / "kirari-look-loader-vide";
  for (int round = 0; round < 20; ++round) {
    LookLoader loader;
    loader.request(PlaySettings{}, luts);
  }
  LookLoader loader;
  for (int i = 0; i < 50; ++i) loader.request(PlaySettings{}, luts);
  // Only the last request returns a result, once.
  std::optional<LoadedLooks> looks;
  for (int i = 0; i < 400 && !looks; ++i) {
    looks = loader.take();
    if (!looks) std::this_thread::sleep_for(5ms);
  }
  CHECK(looks.has_value());
  CHECK_FALSE(loader.take().has_value());
}

}  // namespace
}  // namespace kirari::app::play
