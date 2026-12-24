// The player's restart: relaunch.txt written then read back, its expiry, the restarted process that takes it,
// and the arguments replayed with their quoting for _spawnv.
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_timer.h>
#include <catch2/catch_test_macros.hpp>
#include <spdlog/sinks/basic_file_sink.h>

#include "../../support/scratch_dir.h"
#include "app/play/i18n/system_language.h"
#include "app/play/player/options.h"
#include "app/play/player/player.h"
#include "app/play/player/player_notices.h"
#include "app/play/player/player_probe.h"
#include "app/play/player/pumped_task.h"
#include "app/play/player/relaunch_args.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/player/single_instance.h"
#include "app/play/session/external_subtitles.h"
#include "app/play/session/tracks.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/home_screen.h"
#include "app/play/ui/visible_error.h"
#include "clip_writer.h"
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
  // The subtitles' thread is waited for too: a script it takes minutes to draw is not a silent card.
  CHECK(text.contains("subtitles"));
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

TEST_CASE("F50-02: a relaunch keeps the audio track, the subtitle track and the dropped subtitles",
          "[app][relaunch]") {
  const std::filesystem::path store = fresh_dir("kirari-relaunch-tracks") / "relaunch.txt";
  const RelaunchTarget written{
      .file = "/v/e01.mkv",
      .start_us = 5'000'000,
      .reason = RelaunchReason::GpuLost,
      .written_s = 1000,
      .tracks = {.audio = 2, .subtitle = 4, .dropped_subtitles = {"/v/e01.fr.ass", "/v/sous-titres é.srt"}}};
  REQUIRE(write_relaunch_target(store, written));
  const auto read = take_relaunch_target(store, 1001);
  REQUIRE(read);
  CHECK(read->tracks.audio == 2);
  REQUIRE(read->tracks.subtitle);
  CHECK(*read->tracks.subtitle == 4);
  CHECK(read->tracks.dropped_subtitles == written.tracks.dropped_subtitles);
  // Subtitles turned off stay off; nothing written keeps the choice by language.
  const RelaunchTarget off{
      .file = "/v/e01.mkv", .written_s = 1000, .tracks = {.subtitle = std::optional<int>()}};
  REQUIRE(write_relaunch_target(store, off));
  const auto read_off = take_relaunch_target(store, 1001);
  REQUIRE(read_off);
  CHECK_FALSE(read_off->tracks.audio);
  REQUIRE(read_off->tracks.subtitle);
  CHECK_FALSE(*read_off->tracks.subtitle);
  REQUIRE(write_relaunch_target(store, RelaunchTarget{.file = "/v/e01.mkv", .written_s = 1000}));
  const auto read_plain = take_relaunch_target(store, 1001);
  REQUIRE(read_plain);
  CHECK_FALSE(read_plain->tracks.subtitle);
  CHECK(read_plain->tracks.dropped_subtitles.empty());
}

TEST_CASE("A relaunch keeps the subtitle delay and the tracks chosen by hand for the session",
          "[app][relaunch]") {
  const std::filesystem::path store = fresh_dir("kirari-relaunch-session") / "relaunch.txt";
  RelaunchTarget written{.file = "/v/e01.mkv", .written_s = 1000};
  written.tracks.subtitle_delay_ms = -1500;
  written.tracks.manual.audio = TrackLike{.language = "jpn", .title = "Stereo\tremaster"};
  written.tracks.manual.subtitles =
      TrackLike{.language = "fre", .title = "VOSTFR é", .forced = true, .index = 3};
  REQUIRE(write_relaunch_target(store, written));
  auto read = take_relaunch_target(store, 1001);
  REQUIRE(read);
  CHECK(read->tracks.subtitle_delay_ms == -1500);
  REQUIRE(read->tracks.manual.audio);
  CHECK(read->tracks.manual.audio->language == "jpn");
  CHECK(read->tracks.manual.audio->title == "Stereo remaster");
  REQUIRE(read->tracks.manual.subtitles);
  REQUIRE(*read->tracks.manual.subtitles);
  CHECK((*read->tracks.manual.subtitles)->title == "VOSTFR é");
  CHECK((*read->tracks.manual.subtitles)->forced);
  CHECK((*read->tracks.manual.subtitles)->index == 3);
  // Subtitles turned off by hand stay off for the next episodes; from the home screen too, without a video.
  RelaunchTarget home{.written_s = 1000};
  home.tracks.manual.subtitles = std::optional<TrackLike>();
  REQUIRE(write_relaunch_target(store, home));
  read = take_relaunch_target(store, 1001);
  REQUIRE(read);
  CHECK(read->file.empty());
  CHECK_FALSE(read->tracks.manual.audio);
  REQUIRE(read->tracks.manual.subtitles);
  CHECK_FALSE(*read->tracks.manual.subtitles);
  // A delay the player would refuse as a setting is brought back into its range.
  std::ofstream(store) << "home=1\nsubtitle_delay_ms=99999999\nwritten_s=1000\n";
  read = take_relaunch_target(store, 1001);
  REQUIRE(read);
  CHECK(read->tracks.subtitle_delay_ms == limits::kSubtitleDelayMs.hi);
}

TEST_CASE("A relaunch keeps the sound muted, from a video or from the home screen", "[app][relaunch]") {
  const std::filesystem::path store = fresh_dir("kirari-relaunch-muted") / "relaunch.txt";
  for (const std::filesystem::path& file : {std::filesystem::path("/v/e01.mkv"), std::filesystem::path()}) {
    REQUIRE(write_relaunch_target(
        store, RelaunchTarget{.file = file, .written_s = 1000, .tracks = {.muted = true}}));
    const auto read = take_relaunch_target(store, 1001);
    REQUIRE(read);
    CHECK(read->tracks.muted);
  }
  REQUIRE(write_relaunch_target(store, RelaunchTarget{.file = "/v/e01.mkv", .written_s = 1000}));
  const auto audible = take_relaunch_target(store, 1001);
  REQUIRE(audible);
  CHECK_FALSE(audible->tracks.muted);
}

TEST_CASE("The assistant rerun during playback keeps the dropped subtitles, not the tracks",
          "[app][relaunch]") {
  RelaunchTracks playing{.audio = 2,
                         .subtitle = kExternalSubtitleBase + 1,
                         .dropped_subtitles = {"/v/e01.fr.ass"},
                         .subtitle_delay_ms = 300};
  RelaunchTracks kept = tracks_after_wizard(playing);
  CHECK_FALSE(kept.audio);  // the languages the assistant wrote choose it again
  REQUIRE(kept.subtitle);
  CHECK(*kept.subtitle == kExternalSubtitleBase + 1);
  CHECK(kept.dropped_subtitles == playing.dropped_subtitles);
  // A track of the file, or none: chosen again too, the dropped subtitles only stay in the menu.
  playing.subtitle = 3;
  CHECK_FALSE(tracks_after_wizard(playing).subtitle);
  playing.subtitle = std::optional<int>();
  kept = tracks_after_wizard(playing);
  CHECK_FALSE(kept.subtitle);
  CHECK(kept.dropped_subtitles.size() == 1);
}

TEST_CASE("Languages changed in the menu: the reopened video chooses its tracks again", "[app][relaunch]") {
  PlaySettings running;
  running.own_language = "fre";
  running.language_version = LanguageVersion::Original;
  running.language_presets = language_presets_for("fre", LanguageVersion::Original);
  PlaySettings dubbed = running;
  dubbed.language_version = LanguageVersion::Dubbed;
  dubbed.language_presets = language_presets_for("fre", LanguageVersion::Dubbed);
  RelaunchTracks playing{.audio = 1, .subtitle = 3, .subtitle_delay_ms = 300};
  playing.manual.audio = TrackLike{.language = "jpn"};
  playing.manual.subtitles = std::optional<TrackLike>();  // turned off by hand

  RelaunchTracks kept = tracks_for_settings(playing, running, dubbed);
  CHECK_FALSE(kept.audio);
  CHECK_FALSE(kept.subtitle);
  CHECK_FALSE(kept.manual.audio);  // chosen before the menu's languages: they would hide them
  CHECK_FALSE(kept.manual.subtitles);
  CHECK(kept.subtitle_delay_ms == 300);

  // Subtitles dropped on the window were asked for this very video: they stay on screen.
  playing.subtitle = kExternalSubtitleBase + 1;
  playing.dropped_subtitles = {"/v/e01.fr.ass"};
  kept = tracks_for_settings(playing, running, dubbed);
  CHECK_FALSE(kept.audio);
  REQUIRE(kept.subtitle);
  CHECK(*kept.subtitle == kExternalSubtitleBase + 1);
  CHECK(kept.dropped_subtitles == playing.dropped_subtitles);

  // Another setting that reloads the video leaves the tracks as they are, none included.
  PlaySettings night = running;
  night.audio_night = !night.audio_night;
  playing.subtitle = std::optional<int>();
  kept = tracks_for_settings(playing, running, night);
  CHECK(kept.audio == 1);
  REQUIRE(kept.subtitle);
  CHECK_FALSE(*kept.subtitle);
  CHECK(kept.manual.audio);
  CHECK(kept.manual.subtitles);
  // Applied together, the changed languages decide.
  night.language_presets = dubbed.language_presets;
  CHECK_FALSE(tracks_for_settings(playing, running, night).audio);
}

TEST_CASE("F20-01: every relaunch after a loss waits for the card, a TDR classed as a CUDA crash too",
          "[app][relaunch]") {
  PlayOptions options;
  CHECK_FALSE(relaunched_after_loss(options, std::nullopt));
  for (const RelaunchedFor reason :
       {RelaunchedFor::GpuLost, RelaunchedFor::CudaCrash, RelaunchedFor::SurfaceLost}) {
    options.relaunched = reason;
    CHECK(relaunched_after_loss(options, std::nullopt));
  }
  for (const RelaunchedFor reason : {RelaunchedFor::Settings, RelaunchedFor::EngineUpdated}) {
    options.relaunched = reason;
    CHECK_FALSE(relaunched_after_loss(options, std::nullopt));
  }
  options.relaunched = RelaunchedFor::Settings;
  CHECK(relaunched_after_loss(options, RelaunchTarget{.reason = RelaunchReason::CudaCrash}));
}

TEST_CASE("F19-03: a relaunch asked on the home screen comes back to it, not to the launch's file",
          "[app][relaunch]") {
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-home");
  bool relaunch = false;
  const PlayerPaths paths{.data = dir, .relaunch = &relaunch};
  REQUIRE(ask_relaunch(paths, {}, std::nullopt, false, RelaunchReason::Settings));
  PlayOptions options;
  options.file = "/v/ep1.mkv";  // the launch's argument, replayed
  options.relaunched = RelaunchedFor::Settings;
  const auto taken = take_relaunch(options, paths, core::unix_now_s());
  REQUIRE(taken);
  CHECK(taken->file.empty());
  CHECK(options.file.empty());
}

TEST_CASE("F24-01: a presentation frozen by a TDR relaunches on the video playing", "[app][relaunch]") {
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-stall");
  bool relaunch = false;
  RelaunchedFor reason = RelaunchedFor::None;
  const PlayerPaths paths{.data = dir, .relaunch = &relaunch, .relaunch_reason = &reason};
  // Nothing armed (home screen, scripted run, second loss within the minute): the guard exits as before.
  clear_stall_relaunch();
  CHECK_FALSE(ask_stall_relaunch());
  CHECK_FALSE(relaunch);
  set_stall_relaunch(paths, dir / "e01.mkv", RelaunchTracks{.audio = 1}, false);
  CHECK(ask_stall_relaunch());
  CHECK(relaunch);
  CHECK(reason == RelaunchedFor::GpuLost);
  const auto target = take_relaunch_target(relaunch_target_file(dir), core::unix_now_s());
  REQUIRE(target);
  CHECK(target->file == dir / "e01.mkv");
  CHECK(target->reason == RelaunchReason::GpuLost);
  CHECK_FALSE(target->start_us);  // no frame shown yet: the remembered resume point applies
  CHECK(target->tracks.audio == 1);
  CHECK_FALSE(target->paused);
  // Another audio track, subtitles dropped and shifted, a pause since the opening: the relaunch gives those
  // back.
  update_stall_relaunch(
      RelaunchTracks{.audio = 2, .dropped_subtitles = {dir / "e01.ass"}, .subtitle_delay_ms = -250}, true);
  // The last instant shown: near the end, nothing is remembered to resume at.
  follow_stall_position(1'350'000'000);
  follow_stall_position(std::numeric_limits<std::int64_t>::min());  // a chain that reopens, no frame yet
  CHECK(ask_stall_relaunch());
  const auto changed = take_relaunch_target(relaunch_target_file(dir), core::unix_now_s());
  REQUIRE(changed);
  CHECK(changed->file == dir / "e01.mkv");
  CHECK(changed->tracks.audio == 2);
  CHECK(changed->tracks.dropped_subtitles == std::vector<std::filesystem::path>{dir / "e01.ass"});
  CHECK(changed->tracks.subtitle_delay_ms == -250);
  CHECK(changed->paused);
  CHECK(changed->start_us == 1'350'000'000);
  // Another video starts without the instant of the previous one.
  set_stall_relaunch(paths, dir / "e02.mkv", RelaunchTracks{}, false);
  CHECK(ask_stall_relaunch());
  const auto next = take_relaunch_target(relaunch_target_file(dir), core::unix_now_s());
  REQUIRE(next);
  CHECK_FALSE(next->start_us);
  // Within the minute of a first loss, the guard exits; the same video relaunches once the minute is over.
  relaunch = false;
  set_stall_relaunch(paths, dir / "e02.mkv", RelaunchTracks{}, false, core::unix_now_s() + 60);
  CHECK_FALSE(ask_stall_relaunch());
  CHECK_FALSE(relaunch);
  set_stall_relaunch(paths, dir / "e02.mkv", RelaunchTracks{}, false, core::unix_now_s());
  CHECK(ask_stall_relaunch());
  CHECK(relaunch);
  std::ignore = take_relaunch_target(relaunch_target_file(dir), core::unix_now_s());
  clear_stall_relaunch();
  relaunch = false;
  CHECK_FALSE(ask_stall_relaunch());
  // Nothing armed stays unarmed.
  update_stall_relaunch(RelaunchTracks{.audio = 2}, true);
  CHECK_FALSE(ask_stall_relaunch());
  CHECK_FALSE(relaunch);
}

TEST_CASE("Frozen presentation: the state to give back is copied when it changes, subtitles off too",
          "[app][relaunch]") {
  std::optional<PlayingMarks> kept;
  PlayingMarks now{.audio = 1};  // no subtitle shown
  CHECK(take_marks(kept, now));
  CHECK_FALSE(take_marks(kept, now));
  now.subtitle = 3;
  CHECK(take_marks(kept, now));
  now.subtitle.reset();
  CHECK(take_marks(kept, now));
  CHECK_FALSE(take_marks(kept, now));
  now.paused = true;
  CHECK(take_marks(kept, now));
  now.muted = true;
  CHECK(take_marks(kept, now));
  now.dropped_subtitles = 1;
  CHECK(take_marks(kept, now));
  now.subtitle_delay_ms = -250;
  CHECK(take_marks(kept, now));
  CHECK_FALSE(take_marks(kept, now));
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

TEST_CASE("relaunch.txt dated again after a long installation still names the video", "[app][relaunch]") {
  const std::filesystem::path store = fresh_dir("kirari-relaunch-redated") / "relaunch.txt";
  constexpr std::int64_t kInstalled = 100 + (3 * kRelaunchFreshS);
  REQUIRE(write_relaunch_target(store, RelaunchTarget{.file = "/v/Épisode 03.mkv",
                                                      .start_us = 754'000'000,
                                                      .paused = true,
                                                      .reason = RelaunchReason::Settings,
                                                      .written_s = 100,
                                                      .fullscreen = true,
                                                      .tracks = {.audio = 2, .muted = true}}));
  redate_relaunch_target(store, kInstalled);
  const auto read = take_relaunch_target(store, kInstalled + 5);
  REQUIRE(read);
  CHECK(read->file == "/v/Épisode 03.mkv");
  CHECK(read->start_us == 754'000'000);
  CHECK(read->paused);
  CHECK(read->reason == RelaunchReason::Settings);
  CHECK(read->written_s == kInstalled);
  CHECK(read->fullscreen);
  CHECK(read->tracks.audio == 2);
  CHECK(read->tracks.muted);
  // Without a target (full disk when it was asked for), none appears.
  redate_relaunch_target(store, kInstalled);
  CHECK_FALSE(std::filesystem::exists(store));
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
  relaunched.start_us = 600'000'000;  // --start, replayed with the launch's arguments
  const auto taken = take_relaunch(relaunched, paths, core::unix_now_s());
  REQUIRE(taken);
  CHECK(relaunched.file == "/v/b.mkv");
  CHECK(relaunched.start_us == 0);  // it placed the launch's video, which is no longer the one that opens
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
  CHECK(taken->fullscreen == true);
  CHECK(relaunched.fullscreen);
  // A windowed player relaunches windowed; a relaunch.txt of an older player (no key) as well.
  REQUIRE(write_relaunch_target(relaunch_target_file(dir),
                                RelaunchTarget{.file = "/v/b.mkv", .written_s = core::unix_now_s()}));
  PlayOptions windowed;
  windowed.relaunched = RelaunchedFor::Settings;
  REQUIRE(take_relaunch(windowed, paths, core::unix_now_s()));
  CHECK_FALSE(windowed.fullscreen);
  // Launched with --fullscreen, which the relaunch replays, then put back in a window: the window wins.
  REQUIRE(write_relaunch_target(
      relaunch_target_file(dir),
      RelaunchTarget{.file = "/v/b.mkv", .written_s = core::unix_now_s(), .fullscreen = false}));
  PlayOptions shortcut;
  shortcut.relaunched = RelaunchedFor::Settings;
  shortcut.fullscreen = true;
  REQUIRE(take_relaunch(shortcut, paths, core::unix_now_s()));
  CHECK_FALSE(shortcut.fullscreen);
  // An older player's file does not say which: the argument stays.
  std::ofstream(relaunch_target_file(dir))
      << "file=/v/b.mkv\npaused=0\nreason=settings\nwritten_s=" << core::unix_now_s() << "\n";
  shortcut.fullscreen = true;
  REQUIRE(take_relaunch(shortcut, paths, core::unix_now_s()));
  CHECK(shortcut.fullscreen);
}

TEST_CASE("Relaunch: an option whose setting was changed in the player is not replayed", "[app][relaunch]") {
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-left");
  const PlayerPaths paths{.data = dir};
  const std::array<std::string_view, 4> launched{"--mute", "--rife=2", "--no-upscale", "/v/a.mkv"};
  PlayOptions options = parse_play_options(launched).value();
  options.relaunched = RelaunchedFor::Settings;
  REQUIRE(write_relaunch_target(
      relaunch_target_file(dir),
      RelaunchTarget{.file = "/v/b.mkv", .written_s = core::unix_now_s(), .left = {"--mute", "--rife"}}));
  REQUIRE(take_relaunch(options, paths, core::unix_now_s()));
  CHECK_FALSE(options.mute);
  CHECK_FALSE(options.was_given("--rife"));
  CHECK(options.was_given("--no-upscale"));  // unchanged: it still holds
  // Relaunched again before anything was written: they stay left.
  CHECK(options_left_so_far() == std::vector<std::string>{"--mute", "--rife"});
  bool relaunch = false;
  PlayerPaths asking = paths;
  asking.relaunch = &relaunch;
  REQUIRE(ask_relaunch(asking, "/v/b.mkv", std::nullopt, false, RelaunchReason::Settings));
  const auto again = take_relaunch_target(relaunch_target_file(dir), core::unix_now_s());
  REQUIRE(again);
  CHECK(again->left == std::vector<std::string>{"--mute", "--rife"});
}

TEST_CASE("Relaunch: after a loss, the card that was playing is the one waited for", "[app][relaunch]") {
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-card");
  bool relaunch = false;
  const PlayerPaths paths{.data = dir, .relaunch = &relaunch};
  set_relaunch_card("NVIDIA GeForce RTX 4070 Laptop GPU");
  REQUIRE(ask_relaunch(paths, dir / "e01.mkv", 0, false, RelaunchReason::GpuLost));
  set_relaunch_card({});
  const auto read = take_relaunch_target(relaunch_target_file(dir), core::unix_now_s());
  REQUIRE(read);
  CHECK(read->gpu == "NVIDIA GeForce RTX 4070 Laptop GPU");
  // Nothing chosen in the settings: the integrated card alone does not end the wait, the lost one does.
  CHECK_FALSE(card_back({}, read->gpu, "Intel(R) Iris(R) Xe Graphics"));
  CHECK(card_back({}, read->gpu, read->gpu));
  // The card chosen in the settings decides; without any name, the first that answers does.
  CHECK(card_back("Intel(R) Iris(R) Xe Graphics", read->gpu, "Intel(R) Iris(R) Xe Graphics"));
  CHECK_FALSE(card_back("Intel(R) Iris(R) Xe Graphics", {}, read->gpu));
  CHECK(card_back({}, {}, "Intel(R) Iris(R) Xe Graphics"));
}

TEST_CASE("Relaunch: a player with its own settings folder reopens its video from there", "[app][relaunch]") {
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-data-dir");
  std::filesystem::create_directories(dir / "own");
  std::filesystem::create_directories(dir / "user");
  bool relaunch = false;
  const PlayerPaths paths{.data = dir / "user", .settings = dir / "own", .relaunch = &relaunch};
  REQUIRE(ask_relaunch(paths, dir / "e02.mkv", 5'000'000, true, RelaunchReason::Settings));
  // The user's own player would find it there.
  CHECK_FALSE(std::filesystem::exists(relaunch_target_file(dir / "user")));
  PlayOptions options;
  options.data_dir = dir / "own";
  options.relaunched = RelaunchedFor::Settings;
  const auto taken = take_relaunch(options, paths, core::unix_now_s());
  REQUIRE(taken);
  CHECK(options.file == dir / "e02.mkv");
  CHECK(taken->start_us == 5'000'000);
  CHECK(taken->paused);
  // A benchmark plays its own video whatever the file says.
  REQUIRE(ask_relaunch(paths, dir / "e02.mkv", 5'000'000, true, RelaunchReason::Settings));
  options.bench_out = dir / "measures.toml";
  CHECK_FALSE(take_relaunch(options, paths, core::unix_now_s()));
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

TEST_CASE("Relaunch: a launch that waited for an installation keeps its own video", "[app][relaunch]") {
  // The player that installed restarts on its video (relaunch.txt); the launch that waited starts over beside
  // it, as the user's: said to be a restart, it took that video in place of its own.
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-waited");
  const PlayerPaths paths{.data = dir};
  const auto options_of = [](std::span<const std::string_view> launched) {
    const std::vector<std::string> kept =
        relaunch_arguments(launched, parse_play_options(launched).value().relaunched);
    const std::vector<std::string_view> replayed(kept.begin(), kept.end());
    return parse_play_options(replayed).value();
  };
  const auto store = relaunch_target_file(dir);
  REQUIRE(write_relaunch_target(store, {.file = "/v/a.mkv", .written_s = core::unix_now_s()}));
  PlayOptions waited = options_of(std::array<std::string_view, 1>{"/v/b.mkv"});
  CHECK(waited.relaunched == RelaunchedFor::None);
  CHECK_FALSE(take_relaunch(waited, paths, core::unix_now_s()));
  CHECK(waited.file == "/v/b.mkv");
  // A restart that starts over (a version undone at launch) still reopens its video.
  REQUIRE(write_relaunch_target(store, {.file = "/v/a.mkv", .written_s = core::unix_now_s()}));
  PlayOptions restarted = options_of(std::array<std::string_view, 2>{"/v/x.mkv", "--relaunched=gpu-lost"});
  CHECK(restarted.relaunched == RelaunchedFor::GpuLost);
  CHECK(take_relaunch(restarted, paths, core::unix_now_s()));
  CHECK(restarted.file == "/v/a.mkv");
}

TEST_CASE("Relaunch: the video opened while the player leaves is the one that comes back",
          "[app][relaunch]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-left");
  bool relaunch = false;
  const PlayerPaths paths{.data = dir, .relaunch = &relaunch};
  const auto store = relaunch_target_file(dir);
  const RelaunchTracks tracks{.audio = 2, .subtitle_delay_ms = 250, .muted = true};
  REQUIRE(ask_relaunch(paths, "/v/a.mkv", 5'000'000, true, RelaunchReason::Settings, tracks));
  {
    // Dropped on the update screen, which opens nothing: given back to the queue when it ends.
    DeferredDrops drops;
    SDL_Event event{};
    REQUIRE(push_forwarded_files({"/v/b.mkv", "/v/notes.txt"}));
    while (SDL_PollEvent(&event)) CHECK(drops.keep(event) == (event.type == SDL_EVENT_DROP_FILE));
  }
  reopen_left_video(store, take_left_files(), core::unix_now_s());
  PlayOptions options;
  options.relaunched = RelaunchedFor::Settings;
  const auto taken = take_relaunch(options, paths, core::unix_now_s());
  REQUIRE(taken);
  CHECK(options.file == "/v/b.mkv");
  // At its own resume point, playing, with what holds for the session.
  CHECK_FALSE(taken->start_us);
  CHECK_FALSE(taken->paused);
  CHECK_FALSE(taken->tracks.audio);
  CHECK(taken->tracks.subtitle_delay_ms == 250);
  CHECK(taken->tracks.muted);
  CHECK(taken->reason == RelaunchReason::Settings);
  // Nothing received, or not a video: the target stays.
  REQUIRE(ask_relaunch(paths, "/v/a.mkv", 5'000'000, true, RelaunchReason::Settings, tracks));
  reopen_left_video(store, take_left_files(), core::unix_now_s());
  reopen_left_video(store, std::array<std::string, 1>{"/v/a.ass"}, core::unix_now_s());
  const auto kept = take_relaunch_target(store, core::unix_now_s());
  REQUIRE(kept);
  CHECK(kept->file == std::filesystem::absolute("/v/a.mkv"));
  CHECK(kept->start_us == 5'000'000);
  SDL_Quit();
}

// "Loading" stays: the same video reopens and its share no longer answers. Another launch hands a video over,
// answered "ok", and nothing reads the queue any more.
TEST_CASE("Relaunch: a closing that never ends opens the video received meanwhile", "[app][relaunch]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-stuck");
  bool relaunch = false;
  RelaunchedFor reason = RelaunchedFor::EngineUpdated;
  const PlayerPaths paths{.data = dir, .relaunch = &relaunch, .relaunch_reason = &reason};
  const auto store = relaunch_target_file(dir);
  const RelaunchTracks session{.subtitle_delay_ms = 250, .muted = true};
  withdraw_relaunch(paths);  // another test's
  // Nothing received, or not a video: the player says that it closes.
  CHECK_FALSE(ask_stuck_relaunch(paths, std::nullopt, session));
  REQUIRE(push_forwarded_files({"/home/notes.txt"}));
  CHECK_FALSE(ask_stuck_relaunch(paths, std::nullopt, session));
  CHECK_FALSE(relaunch);
  CHECK_FALSE(std::filesystem::exists(store));
  REQUIRE(push_forwarded_files({"/home/b.mkv"}));
  CHECK(ask_stuck_relaunch(paths, std::nullopt, session));
  CHECK(relaunch);
  CHECK(reason == RelaunchedFor::Settings);
  // One more, before the process goes: the relaunch itself takes it (main.cpp).
  REQUIRE(push_forwarded_files({"/films/c.mkv"}));
  CHECK(ask_stuck_relaunch(paths, std::nullopt, session));
  auto taken = take_relaunch_target(store, core::unix_now_s());
  REQUIRE(taken);
  CHECK(taken->file == std::filesystem::absolute("/home/b.mkv"));
  CHECK_FALSE(taken->start_us);
  CHECK_FALSE(taken->paused);
  CHECK(taken->tracks.subtitle_delay_ms == 250);
  CHECK(taken->tracks.muted);
  CHECK(take_left_files() == std::vector<std::string>{"/films/c.mkv"});
  withdraw_relaunch(paths);
  // The video asked for in place of the one that closes comes first; the relaunch takes the other.
  REQUIRE(push_forwarded_files({"/home/b.mkv"}));
  CHECK(ask_stuck_relaunch(paths, RelaunchTarget{.file = "/home/next.mkv", .start_us = 5}, session));
  taken = take_relaunch_target(store, core::unix_now_s());
  REQUIRE(taken);
  CHECK(taken->file == std::filesystem::absolute("/home/next.mkv"));
  CHECK(taken->start_us == 5);
  CHECK(take_left_files() == std::vector<std::string>{"/home/b.mkv"});
  withdraw_relaunch(paths);
  SDL_Quit();
}

TEST_CASE("Relaunch: a video acknowledged once the loop has ended starts the player again",
          "[app][relaunch][instance]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  const std::filesystem::path dir = fresh_dir("kirari-relaunch-acknowledged");
  const PlayerPaths paths{.data = dir};
  const auto store = relaunch_target_file(dir);
  // The video has ended, its folder is still searched for a next one: the channel answers "ok", and nobody
  // reads the queue any more.
  auto leaving = claim_instance(dir, instance_key(dir), {});
  REQUIRE(leaving.listener != nullptr);
  REQUIRE(claim_instance(dir, instance_key(dir), {"/v/b.mkv"}).forwarded);
  leaving.listener.reset();
  CHECK(start_again_on_left_video(store, core::unix_now_s()));
  PlayOptions options;
  options.relaunched = RelaunchedFor::Settings;
  options.file = "/v/a.mkv";
  const auto taken = take_relaunch(options, paths, core::unix_now_s());
  REQUIRE(taken);
  CHECK(options.file == "/v/b.mkv");
  CHECK_FALSE(taken->start_us);
  CHECK_FALSE(taken->paused);
  // Nothing left, or not a video: the player closes.
  CHECK_FALSE(start_again_on_left_video(store, core::unix_now_s()));
  REQUIRE(push_forwarded_files({"/v/notes.txt"}));
  CHECK_FALSE(start_again_on_left_video(store, core::unix_now_s()));
  // Neither a drop on the window nor a video that waited behind the wizard reopens the player the user
  // closes.
  SDL_Event drop{};
  drop.type = SDL_EVENT_DROP_FILE;
  drop.drop.data = "/v/c.mkv";
  REQUIRE(SDL_PushEvent(&drop));
  CHECK_FALSE(start_again_on_left_video(store, core::unix_now_s()));
  {
    DeferredDrops drops;
    SDL_Event event{};
    REQUIRE(push_forwarded_files({"/v/d.mkv"}));
    while (SDL_PollEvent(&event)) drops.keep(event);
  }
  CHECK_FALSE(start_again_on_left_video(store, core::unix_now_s()));
  CHECK_FALSE(std::filesystem::exists(store));
  SDL_Quit();
}

// "Loading" lasts: a video opened from another launch waits in SDL's queue, and so does the closing of the
// window, which the wait only looks at (pumped_task.h).
TEST_CASE("Relaunch: a video received before the window is closed does not bring the player back",
          "[app][relaunch]") {
  REQUIRE(SDL_Init(SDL_INIT_EVENTS));
  SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
  const auto store = relaunch_target_file(fresh_dir("kirari-relaunch-closed-loading"));
  const auto later = [] { SDL_Delay(2); };  // the clock of the events has moved on
  const auto close = [&](SDL_EventType type) {
    later();
    SDL_Event event{};
    event.type = type;
    REQUIRE(SDL_PushEvent(&event));
    later();
  };
  for (const SDL_EventType type : {SDL_EVENT_WINDOW_CLOSE_REQUESTED, SDL_EVENT_QUIT}) {
    CAPTURE(type);
    SDL_FlushEvents(SDL_EVENT_FIRST, SDL_EVENT_LAST);
    // The video that loads, opened again, then another one: the user has seen that nothing came, and closes.
    REQUIRE(push_forwarded_files({"/loading/a.mkv"}));
    REQUIRE(push_forwarded_files({"/before/b.mkv"}));
    close(type);
    CHECK_FALSE(start_again_on_left_video(store, core::unix_now_s()));
    CHECK_FALSE(std::filesystem::exists(store));
    // Opened after the closing, the player still tearing down: it opens, even after an older one.
    REQUIRE(push_forwarded_files({"/before/c.mkv"}));
    SDL_FlushEvent(type);
    close(type);
    REQUIRE(push_forwarded_files({"/loading/a.mkv"}));
    CHECK(start_again_on_left_video(store, core::unix_now_s()));
    const auto taken = take_relaunch_target(store, core::unix_now_s());
    REQUIRE(taken);
    CHECK(taken->file == "/loading/a.mkv");
  }
  SDL_Quit();
}

TEST_CASE("F19-04: --relaunched= goes before \"--\", where it is still read as an option",
          "[app][relaunch]") {
  const std::array<std::string_view, 3> launched{"--fullscreen", "--", "-episode.mkv"};
  const std::vector<std::string> kept = relaunch_arguments(launched, RelaunchedFor::GpuLost);
  REQUIRE(kept.size() == 4);
  CHECK(kept[0] == "--fullscreen");
  CHECK(kept[1] == "--relaunched=gpu-lost");
  CHECK(kept[2] == "--");
  CHECK(kept[3] == "-episode.mkv");
  // The replayed line reads back: one file, the reason.
  std::vector<std::string_view> replayed(kept.begin(), kept.end());
  const auto options = parse_play_options(replayed);
  REQUIRE(options);
  CHECK(options->file == "-episode.mkv");
  CHECK(options->relaunched == RelaunchedFor::GpuLost);
  // A file named like an option after "--" is a file, not a previous reason.
  const std::array<std::string_view, 2> odd{"--", "--relaunched=x.mkv"};
  const std::vector<std::string> odd_kept = relaunch_arguments(odd, RelaunchedFor::Settings);
  REQUIRE(odd_kept.size() == 3);
  CHECK(odd_kept[2] == "--relaunched=x.mkv");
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

// A wake-up can lose the GPU and leave the share away for some seconds more: the relaunched player waits for
// the file it was playing. A file opened by hand is refused at once.
TEST_CASE("Relaunch: a file still away is waited for", "[app][relaunch]") {
  using namespace std::chrono_literals;
  const test::ScratchDir dir("relaunch-away");
  const auto made = media::test::write_clip({.name = "app-relaunch-away.mkv", .frames = 10});
  REQUIRE(made);
  const std::filesystem::path away = dir / "episode.mkv";

  auto by_hand = start_given_probe(away, RelaunchedFor::None);
  REQUIRE(by_hand);
  const auto refused = by_hand->task.wait(20s, false, false);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().key == kFileMissingKey);

  auto relaunched = start_given_probe(away, RelaunchedFor::GpuLost);
  REQUIRE(relaunched);
  std::this_thread::sleep_for(600ms);
  std::filesystem::copy_file(*made, dir / "episode.part");
  std::filesystem::rename(dir / "episode.part", away);
  const auto found = relaunched->task.wait(20s, false, false);
  REQUIRE(found);
  CHECK(found->width > 0);

  // The window closed during the wait: the probe's thread does not hold the exit.
  std::filesystem::remove(away);
  auto closed = start_given_probe(away, RelaunchedFor::GpuLost);
  REQUIRE(closed);
  std::this_thread::sleep_for(50ms);
  closed.reset();
  CHECK(settle_abandoned_threads(5s));
}

TEST_CASE("Relaunch: --first-run is not replayed (D19-03)", "[app][relaunch]") {
  const std::array<std::string_view, 2> launched{"--first-run", "a.mkv"};
  const std::vector<std::string> kept = relaunch_arguments(launched, RelaunchedFor::EngineUpdated);
  CHECK(kept == std::vector<std::string>{"a.mkv", "--relaunched=engine-updated"});
}

}  // namespace
}  // namespace kirari::app::play
