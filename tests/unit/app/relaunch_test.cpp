// The player's restart: relaunch.txt written then read back, its expiry, the restarted process that takes it,
// and the arguments replayed with their quoting for _spawnv.
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <spdlog/sinks/basic_file_sink.h>

#include "../../support/scratch_dir.h"
#include "app/play/player/options.h"
#include "app/play/player/player.h"
#include "app/play/player/player_notices.h"
#include "app/play/player/relaunch_args.h"
#include "app/play/player/relaunch_target.h"
#include "core/log.h"
#include "core/wall_clock.h"

#ifndef _WIN32
#include <iterator>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace kirari::app::play {
namespace {

std::filesystem::path fresh_dir(std::string_view name) {
  const std::filesystem::path dir = kirari::test::scratch_root() / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

// A stuck closing the user did not ask for no longer exits without a word (E52-04); a relaunch asked for
// still wins over the box.
TEST_CASE("Stuck closing: a box unless a relaunch is asked, nothing for the user's own quit (E52-04)",
          "[app][relaunch]") {
  CHECK(stuck_exit(false, true, true) == StuckExit::Tell);
  CHECK(stuck_exit(false, true, false) == StuckExit::Silent);
  CHECK(stuck_exit(true, true, true) == StuckExit::Relaunch);
  CHECK(stuck_exit(true, false, true) == StuckExit::Tell);  // nothing set to relaunch with
  CHECK(stuck_exit(true, false, false) == StuckExit::Silent);
}

#ifndef _WIN32
// exit_stuck ends with std::_Exit, which skips close_log: the line that explains the exit must already be in
// the file of the asynchronous log (E60-01).
TEST_CASE("Stuck closing: the cause is in the log file before the exit (E60-01)", "[app][relaunch]") {
  const std::filesystem::path file = fresh_dir("kirari-stuck-exit") / "kirari.log";
  const pid_t child = fork();
  REQUIRE(child >= 0);
  if (child == 0) {
    install_log_sinks({std::make_shared<spdlog::sinks::basic_file_sink_mt>(file.string(), true)},
                      spdlog::level::info, /*asynchronous=*/true);
    for (int i = 0; i < 2000; ++i) log_channel("app")->info("playing, frame {}", i);
    exit_chain_stuck(/*tell=*/false);
  }
  int status = 0;
  REQUIRE(waitpid(child, &status, 0) == child);
  REQUIRE(WIFEXITED(status));
  CHECK(WEXITSTATUS(status) == kStuckExitCode);
  std::ifstream in(file);
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  CHECK(text.contains("closing the chain blocked for 60 s"));
}
#endif

TEST_CASE("relaunch.txt: round trip, instant and pause kept, read once", "[app][relaunch]") {
  const std::filesystem::path store = fresh_dir("kirari-relaunch-round") / "relaunch.txt";
  const RelaunchTarget written{.file = "/vidéos/Épisode 01.mkv",
                               .start_us = 754'000'000,
                               .paused = true,
                               .reason = RelaunchReason::GpuLost,
                               .written_s = 1000};
  REQUIRE(write_relaunch_target(store, written));
  const auto read = take_relaunch_target(store, 1010);
  REQUIRE(read);
  CHECK(read->file == written.file);
  CHECK(read->start_us == 754'000'000);
  CHECK(read->paused);
  CHECK(read->reason == RelaunchReason::GpuLost);
  CHECK_FALSE(std::filesystem::exists(store));
  CHECK_FALSE(take_relaunch_target(store, 1010));
}

// D52-01: our CUDA kernels crashing on a healthy screen is not a lost card; the relaunch keeps its reason and
// says the truth.
TEST_CASE("Relaunch: a CUDA crash keeps its reason and is not said as a lost card", "[app][relaunch]") {
  const std::filesystem::path store = fresh_dir("kirari-relaunch-crash") / "relaunch.txt";
  REQUIRE(write_relaunch_target(
      store, RelaunchTarget{.file = "/v/a.mkv", .reason = RelaunchReason::CudaCrash, .written_s = 100}));
  const auto read = take_relaunch_target(store, 110);
  REQUIRE(read);
  CHECK(read->reason == RelaunchReason::CudaCrash);
  PlayOptions crashed;
  crashed.relaunched = RelaunchedFor::CudaCrash;
  CHECK(relaunched_name(RelaunchedFor::CudaCrash) == "cuda-crash");
  std::string problem;
  const i18n::Translated said = relaunch_notice(crashed, std::nullopt, true, problem);
  CHECK(said.str().find("CUDA") != std::string::npos);
  CHECK(said.str().find("stopped responding") == std::string::npos);
  PlayOptions lost;
  lost.relaunched = RelaunchedFor::GpuLost;
  CHECK(relaunch_notice(lost, std::nullopt, true, problem).str().find("stopped responding") !=
        std::string::npos);
}

TEST_CASE("Relaunch: a lost window surface is said as the display, not the card (E52-07)",
          "[app][relaunch]") {
  CHECK(loss_reason(Refusal{.code = RefusalCode::DeviceLost, .detail = "x", .key = "surface-lost"}) ==
        RelaunchReason::SurfaceLost);
  CHECK(loss_reason(Refusal{.code = RefusalCode::DeviceLost, .detail = "x", .key = "cuda-crash"}) ==
        RelaunchReason::CudaCrash);
  CHECK(loss_reason(Refusal{RefusalCode::DeviceLost, "vkQueueSubmit"}) == RelaunchReason::GpuLost);
  const std::filesystem::path store = fresh_dir("kirari-relaunch-surface") / "relaunch.txt";
  REQUIRE(write_relaunch_target(
      store, RelaunchTarget{.file = "/v/a.mkv", .reason = RelaunchReason::SurfaceLost, .written_s = 100}));
  const auto read = take_relaunch_target(store, 110);
  REQUIRE(read);
  CHECK(read->reason == RelaunchReason::SurfaceLost);
  CHECK(relaunched_name(RelaunchedFor::SurfaceLost) == "surface-lost");
  PlayOptions unplugged;
  unplugged.relaunched = RelaunchedFor::SurfaceLost;
  std::string problem;
  const std::string said = relaunch_notice(unplugged, std::nullopt, true, problem).str();
  CHECK(said.find("display") != std::string::npos);
  CHECK(said.find("graphics card") == std::string::npos);
}

TEST_CASE("C18-02: a relaunch at open does not impose 0:00, resume applies", "[app][relaunch]") {
  const std::filesystem::path store = fresh_dir("kirari-relaunch-nostart") / "relaunch.txt";
  REQUIRE(write_relaunch_target(store, RelaunchTarget{.file = "/v/a.mkv", .written_s = 50}));
  const auto read = take_relaunch_target(store, 60);
  REQUIRE(read);
  CHECK_FALSE(read->start_us.has_value());
  CHECK_FALSE(read->paused);
}

TEST_CASE("relaunch.txt: expired, dated in the future, incomplete or with an unknown key",
          "[app][relaunch]") {
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-stale");
  const std::filesystem::path store = dir / "relaunch.txt";
  REQUIRE(write_relaunch_target(store, RelaunchTarget{.file = "/v/a.mkv", .start_us = 1, .written_s = 100}));
  CHECK_FALSE(take_relaunch_target(store, 100 + kRelaunchFreshS + 1));  // from another session
  CHECK_FALSE(std::filesystem::exists(store));                          // and removed anyway
  REQUIRE(write_relaunch_target(store, RelaunchTarget{.file = "/v/a.mkv", .start_us = 1, .written_s = 500}));
  CHECK_FALSE(take_relaunch_target(store, 100));  // a clock going backwards does not make it valid
  std::ofstream(store) << "file=/v/a.mkv\nstart_us=12\n";
  CHECK_FALSE(take_relaunch_target(store, 100));  // without a date
  std::ofstream(store) << "file=/v/a.mkv\nstart_us=12\nfuture=yes\nwritten_s=99\n";
  const auto read = take_relaunch_target(store, 100);  // a key from a later version is ignored
  REQUIRE(read);
  CHECK(read->start_us == 12);
  CHECK_FALSE(write_relaunch_target(store, RelaunchTarget{.file = "/v/a\nb.mkv", .written_s = 1}));
}

TEST_CASE("relaunch.txt with Windows line endings (\\r\\n): read like the other", "[app][relaunch]") {
  const std::filesystem::path store = fresh_dir("kirari-relaunch-crlf") / "relaunch.txt";
  std::ofstream(store, std::ios::binary) << "file=/v/a.mkv\r\nstart_us=12\r\npaused=1\r\nreason=gpu-lost\r\n"
                                            "written_s=99\r\n";
  const auto read = take_relaunch_target(store, 100);
  REQUIRE(read);
  CHECK(read->file == std::filesystem::path("/v/a.mkv"));
  CHECK(read->start_us == 12);
  CHECK(read->paused);
  CHECK(read->reason == RelaunchReason::GpuLost);
}

TEST_CASE("take_relaunch: only the relaunched process takes the video, an ordinary launch removes the file",
          "[app][relaunch]") {
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-take");
  const PlayerPaths paths{.data = dir};
  REQUIRE(write_relaunch_target(
      relaunch_target_file(dir),
      RelaunchTarget{.file = "/v/b.mkv", .start_us = 5, .written_s = core::unix_now_s()}));
  PlayOptions plain;
  plain.file = "/v/mine.mkv";
  CHECK_FALSE(take_relaunch(plain, paths, core::unix_now_s()));
  CHECK(plain.file == "/v/mine.mkv");
  CHECK_FALSE(std::filesystem::exists(relaunch_target_file(dir)));
  REQUIRE(write_relaunch_target(
      relaunch_target_file(dir),
      RelaunchTarget{.file = "/v/b.mkv", .start_us = 5, .written_s = core::unix_now_s()}));
  PlayOptions relaunched;
  relaunched.relaunched = RelaunchedFor::GpuLost;
  const auto taken = take_relaunch(relaunched, paths, core::unix_now_s());
  REQUIRE(taken);
  CHECK(relaunched.file == "/v/b.mkv");
}

TEST_CASE("Relaunch: the full screen is kept across the relaunch (E50-02)", "[app][relaunch]") {
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-fullscreen");
  const PlayerPaths paths{.data = dir};
  REQUIRE(write_relaunch_target(relaunch_target_file(dir), RelaunchTarget{.file = "/v/b.mkv",
                                                                          .start_us = 5'000'000,
                                                                          .paused = true,
                                                                          .written_s = core::unix_now_s(),
                                                                          .fullscreen = true}));
  PlayOptions relaunched;
  relaunched.relaunched = RelaunchedFor::Settings;
  const auto taken = take_relaunch(relaunched, paths, core::unix_now_s());
  REQUIRE(taken);
  CHECK(taken->fullscreen);
  CHECK(relaunched.fullscreen);
  // A windowed player relaunches windowed; a relaunch.txt of an older player (no key) as well.
  REQUIRE(write_relaunch_target(relaunch_target_file(dir),
                                RelaunchTarget{.file = "/v/b.mkv", .written_s = core::unix_now_s()}));
  PlayOptions windowed;
  windowed.relaunched = RelaunchedFor::Settings;
  REQUIRE(take_relaunch(windowed, paths, core::unix_now_s()));
  CHECK_FALSE(windowed.fullscreen);
}

// In an AppImage, the executable is under a temporary mount that close_on_exec_all makes disappear: the
// restart starts from the .AppImage file, and the player no longer closes without reopening.
TEST_CASE("Relaunch: the .AppImage file inside an AppImage, the executable elsewhere", "[app][relaunch]") {
  const std::filesystem::path mounted = "/tmp/.mount_kirariXy12/usr/lib/kirari/kirari";
  CHECK(relaunch_program(mounted, "/home/t/Applications/kirari-linux-x86_64.AppImage") ==
        std::filesystem::path("/home/t/Applications/kirari-linux-x86_64.AppImage"));
  CHECK(relaunch_program("/opt/kirari/kirari", "") == std::filesystem::path("/opt/kirari/kirari"));
  // APPIMAGE inherited from another AppImage (Obsidian's xdg-open): not this player's file.
  CHECK(appimage_of("/home/t/Apps/Obsidian.AppImage", "/opt/kirari/kirari").empty());
  CHECK(appimage_of("/home/t/Apps/kirari.AppImage", "/tmp/.mount_kirariAbC/usr/bin/kirari") ==
        "/home/t/Apps/kirari.AppImage");
  CHECK(appimage_of("/home/t/Apps/kirari.AppImage", "/tmp/appimage_extracted_12ab/kirari") ==
        "/home/t/Apps/kirari.AppImage");
  CHECK(appimage_of("", "/tmp/.mount_kirariAbC/kirari").empty());
}

TEST_CASE("Relaunch: the arguments replayed, without the previous --relaunched=", "[app][relaunch]") {
  const std::array<std::string_view, 3> launched{"C:\\Mes vidéos\\a.mkv", "--relaunched=engine-updated",
                                                 "--fullscreen"};
  const std::vector<std::string> kept = relaunch_arguments(launched, RelaunchedFor::GpuLost);
  REQUIRE(kept.size() == 3);
  CHECK(kept[0] == "C:\\Mes vidéos\\a.mkv");
  CHECK(kept[1] == "--fullscreen");
  CHECK(kept[2] == "--relaunched=gpu-lost");
}

TEST_CASE("Relaunch: _spawnv quoting follows CommandLineToArgvW", "[app][relaunch]") {
  CHECK(windows_quoted("simple") == "simple");
  CHECK(windows_quoted("") == "\"\"");
  CHECK(windows_quoted("C:\\Mes vidéos\\a.mkv") == "\"C:\\Mes vidéos\\a.mkv\"");
  // Backslashes doubled before the closing quote, not elsewhere.
  CHECK(windows_quoted("C:\\My folders\\") == "\"C:\\My folders\\\\\"");
  // A quote in the argument: preceded by its doubled backslashes and a backslash.
  CHECK(windows_quoted("a\\\"b c") == "\"a\\\\\\\"b c\"");
  CHECK(windows_quoted("tab\there") == "\"tab\there\"");
}

TEST_CASE("Relaunch: --first-run is not replayed (D19-03)", "[app][relaunch]") {
  const std::array<std::string_view, 2> launched{"--first-run", "a.mkv"};
  const std::vector<std::string> kept = relaunch_arguments(launched, RelaunchedFor::EngineUpdated);
  CHECK(kept == std::vector<std::string>{"a.mkv", "--relaunched=engine-updated"});
}

}  // namespace
}  // namespace kirari::app::play
