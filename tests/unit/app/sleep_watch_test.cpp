// Sleep and freezes as seen from the loop, and the screen saver.
#include "app/play/player/sleep_watch.h"

#include <filesystem>
#include <system_error>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/player/player_machine.h"
#include "app/play/player/relaunch_target.h"
#include "core/wall_clock.h"

namespace kirari::app::play {
namespace {

TEST_CASE("Veille : un trou sur l'une des deux horloges est vu, un tour ordinaire non", "[app][sleep]") {
  SleepWatch watch;
  CHECK_FALSE(watch.turn(1'000'000, 50'000'000));  // first round
  CHECK_FALSE(watch.turn(1'016'000, 50'016'000));  // one frame
  CHECK_FALSE(watch.turn(3'000'000, 52'000'000));  // a window moved, 2 s
  // Linux: steady_clock stopped during sleep, CLOCK_BOOTTIME counted 20 minutes.
  const auto linux_sleep = watch.turn(3'020'000, 1'252'020'000);
  REQUIRE(linux_sleep);
  CHECK(*linux_sleep >= 1'199'000'000);
  // Windows: QPC goes on, both clocks jump.
  const auto windows_sleep = watch.turn(1'203'020'000, 2'452'020'000);
  REQUIRE(windows_sleep);
  CHECK(*windows_sleep == 1'200'000'000);
  CHECK_FALSE(watch.turn(1'203'036'000, 2'452'036'000));
}

TEST_CASE("Veille ou gel : la barre de titre tenue sous Windows n'est pas une veille (B31-13)",
          "[app][sleep]") {
  // Windows: both clocks count the sleep; only the held window (modal loop) tells the freeze.
  CHECK(gap_kind(6'000'000, 6'000'000, false, false) == GapKind::Sleep);
  CHECK(gap_kind(6'000'000, 6'000'000, true, false) == GapKind::Freeze);
  // Linux: steady stops during sleep. Both clocks agreeing: a freeze (SIGSTOP, debugger).
  CHECK(gap_kind(3'000, 1'200'000'000, false, true) == GapKind::Sleep);
  CHECK(gap_kind(6'000'000, 6'000'000, false, true) == GapKind::Freeze);

  SleepWatch watch;
  CHECK_FALSE(watch.turn(1'000'000, 50'000'000));
  const auto held = watch.turn(7'500'000, 56'500'000);  // 6.5 s without a loop round
  REQUIRE(held);
  // A window move seen 2 s after the start of the gap: Windows' modal loop.
  CHECK(watch.last_kind(52'000'000) == GapKind::Freeze);
  // Nothing during the gap, or just at the previous round (an ordinary loop event): no held window.
  CHECK(watch.last_kind(0) == watch.last_kind(50'010'000));
}

TEST_CASE("Veille ou gel : un gel de 8 s sans événement de fenêtre n'est pas une veille (C11-11)",
          "[app][sleep]") {
  // Title bar held still, or driver blocked: no window event. Both clocks (including
  // QueryUnbiasedInterruptTime on Windows, which stops during sleep) move together: a freeze.
  SleepWatch watch;
  CHECK_FALSE(watch.turn(1'000'000, 50'000'000));
  REQUIRE(watch.turn(9'000'000, 58'000'000));
  CHECK(watch.last_kind(0) == GapKind::Freeze);
  // A real sleep: the clock that stops has barely moved.
  REQUIRE(watch.turn(9'100'000, 1'258'000'000));
  CHECK(watch.last_kind(0) == GapKind::Sleep);
  // The clock that stops during sleep moves forward.
  const std::int64_t before = sleep_unaware_now_us();
  CHECK(sleep_unaware_now_us() >= before);
}

TEST_CASE("Économiseur : coupé seulement quand une vidéo avance", "[app][sleep]") {
  CHECK(must_stay_awake(true, false, false));
  CHECK_FALSE(must_stay_awake(true, true, false));    // paused
  CHECK_FALSE(must_stay_awake(true, false, true));    // end of the video
  CHECK_FALSE(must_stay_awake(false, false, false));  // accueil, assistant
}

TEST_CASE("Relance : la vidéo et l'instant relus une fois, pas un fichier d'une autre séance",
          "[app][relaunch]") {
  std::error_code error;
  const std::filesystem::path dir = kirari::test::scratch_root() / "kirari-relaunch-test";
  std::filesystem::remove_all(dir, error);
  std::filesystem::create_directories(dir, error);
  const std::filesystem::path store = relaunch_target_file(dir);
  const RelaunchTarget target{.file = dir / "épisode 01.mkv",
                              .start_us = 754'000'000,
                              .paused = false,
                              .reason = RelaunchReason::GpuLost,
                              .written_s = 1'000};
  REQUIRE(write_relaunch_target(store, target));
  const auto read = take_relaunch_target(store, 1'010);
  REQUIRE(read);
  CHECK(read->file == target.file);
  CHECK(read->start_us == 754'000'000);
  CHECK(read->reason == RelaunchReason::GpuLost);
  CHECK_FALSE(take_relaunch_target(store, 1'011));  // erased after reading
  REQUIRE(write_relaunch_target(store, target));
  CHECK_FALSE(take_relaunch_target(store, 1'000 + kRelaunchFreshS + 1));  // too old: ignored
  CHECK_FALSE(std::filesystem::exists(store, error));
  std::filesystem::remove_all(dir, error);
}

// GPU loss, one restart, without looping within the minute.
TEST_CASE("Relance : une perte du GPU juste après une relance ne boucle pas", "[app][relaunch]") {
  const std::int64_t now = core::unix_now_s();
  CHECK(relaunch_allowed(false, now));                             // the session's first loss
  CHECK_FALSE(relaunch_allowed(true, now));                        // launched just now by a loss: stop
  CHECK_FALSE(relaunch_allowed(true, now - kRelaunchAgainS + 5));  // still within the minute
  CHECK(relaunch_allowed(true, now - kRelaunchAgainS - 1));        // late enough: allowed
}

}  // namespace
}  // namespace kirari::app::play
