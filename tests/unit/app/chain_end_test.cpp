// The end of an opening of the chain and the change of engine, decided apart from the window (chain_end.h).
#include "app/play/player/chain_end.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "app/play/session/session.h"
#include "doubles.h"

using namespace kirari;
using namespace kirari::app::play;

TEST_CASE("The end of a video brings back to the home screen, but for a driven launch", "[app][chain_end]") {
  CHECK(ends_at_home(false, false));  // opened by a double-click
  CHECK(ends_at_home(true, false));
  CHECK(ends_at_home(true, true));  // chosen on the home screen of a separate settings folder
  CHECK_FALSE(ends_at_home(false, true));
}

TEST_CASE("The end of a driven launch closes the player like a quit", "[app][chain_end]") {
  // The window hides and other launches wait: a file handed over during the teardown would be lost.
  CHECK(after_chain(false, false, false, false) == AfterChain::Leaves);
  CHECK(after_chain(false, true, false, false) == AfterChain::Leaves);
  // Otherwise the end goes back to the home screen; only the user closes.
  CHECK(after_chain(false, false, false, true) == AfterChain::Home);
  CHECK(after_chain(false, true, false, true) == AfterChain::Leaves);
}

TEST_CASE("A reopening and a failure are not a departure", "[app][chain_end]") {
  CHECK(after_chain(true, false, false, false) == AfterChain::Reopens);
  CHECK(after_chain(true, true, false, true) == AfterChain::Reopens);
  // play() brings back to the home screen with the reason, whichever way the video was opened.
  CHECK(after_chain(false, false, true, false) == AfterChain::Fails);
  CHECK(after_chain(false, false, true, true) == AfterChain::Fails);
  CHECK(after_chain(false, true, true, true) == AfterChain::Leaves);
}

// The next episode is ready in the round where q is pressed.
TEST_CASE("A quit wins over the reopening asked in the same round", "[app][chain_end]") {
  CHECK(chain_reopens(true, false));
  CHECK_FALSE(chain_reopens(true, true));
  CHECK_FALSE(chain_reopens(false, false));
}

// Decoded again from a keyframe, a telecined source comes back a few milliseconds later or earlier: its
// former start belongs to the source before it one time in six, its middle almost never.
TEST_CASE("A chain that reopens aims inside the source on screen", "[app][chain_end]") {
  constexpr std::int64_t kStart = 1'042'000;
  constexpr std::int64_t kEnd = 1'083'708;
  test::FakeStages stages;
  test::FakeScreen screen;
  test::FakeClock clock;
  Session session(SessionConfig{}, stages, screen, clock);
  session.handle(test::ring_frame(0, kStart));
  REQUIRE(session.tick(screen.now_us));
  REQUIRE(session.view().position_us == kStart);
  CHECK(reopen_start_us(session, std::nullopt) > kStart + 10'000);
  CHECK(reopen_start_us(session, std::nullopt) < kEnd - 10'000);
  // A change of size says where.
  CHECK(reopen_start_us(session, 0) == 0);
  CHECK(reopen_start_us(session, 5'000'000) == 5'000'000);
}

TEST_CASE("A relaunched player aims inside the source that was on screen", "[app][chain_end]") {
  constexpr std::int64_t kStart = 1'042'000;
  test::FakeStages stages;
  test::FakeScreen screen;
  test::FakeClock clock;
  Session session(SessionConfig{}, stages, screen, clock);
  CHECK(session.kept_target_us() == kNoPts);  // nothing shown yet: the position known before stays
  session.handle(test::ring_frame(0, kStart));
  REQUIRE(session.tick(screen.now_us));
  CHECK(session.kept_target_us() == reopen_start_us(session, std::nullopt));
  CHECK(session.kept_target_us() > kStart + 10'000);
}

// A share that goes silent during an export: what holds its end for a minute ends the process.
TEST_CASE("An export whose end never comes relaunches on the video that waited for it", "[app][chain_end]") {
  const std::filesystem::path held = "e2.mkv";
  const auto relaunched = [](const ExportClosing& closing) {
    const auto target = relaunch_from_stuck(closing.reopen, RelaunchTracks{});
    return target ? std::optional(target->file) : std::nullopt;
  };
  SECTION("cancelled") {
    CHECK(export_closing(false, &held).after == AfterChain::Reopens);
    CHECK(relaunched(export_closing(false, &held)) == held);
    CHECK_FALSE(relaunched(export_closing(false, nullptr)));  // what holds the end may be this very video
  }
  SECTION("the window closed: the player leaves, whatever waited") {
    CHECK(export_closing(true, &held).after == AfterChain::Leaves);
    CHECK_FALSE(relaunched(export_closing(true, &held)));
    CHECK_FALSE(relaunched(export_closing(true, nullptr)));
  }
}

TEST_CASE("A cut file is said on what follows it", "[app][chain_end]") {
  std::filesystem::path file = "e1.mkv";
  std::string problem;
  i18n::Translated notice;
  const i18n::Translated cut = i18n::Translated::data("e1.mkv stops at 10:00");
  SECTION("On the next episode") {
    CHECK(follow_video({.cut_short = cut, .next = "e2.mkv"}, file, problem, notice));
    CHECK(file == "e2.mkv");
    CHECK(problem.empty());
    CHECK(notice.str() == cut.str());
  }
  SECTION("On the home screen") {
    CHECK(follow_video({.cut_short = cut, .back_home = true}, file, problem, notice));
    CHECK(file.empty());
    CHECK(problem == cut.str());
    CHECK(notice.empty());
  }
}

TEST_CASE("What follows a video that is over", "[app][chain_end]") {
  std::filesystem::path file = "e1.mkv";
  std::string problem;
  i18n::Translated notice;
  // A failure goes back home with its reason, even opened on a file, and starts no other video.
  CHECK(follow_video({.failed = "lost", .next = "e2.mkv"}, file, problem, notice));
  CHECK(file.empty());
  CHECK(problem == "lost");
  problem.clear();
  // The end goes back to the home screen unless quit; a driven launch closes.
  file = "e1.mkv";
  CHECK_FALSE(follow_video({}, file, problem, notice));
  CHECK_FALSE(follow_video({.back_home = true, .quit = true}, file, problem, notice));
  CHECK(follow_video({.back_home = true}, file, problem, notice));
  CHECK(file.empty());
  file = "e1.mkv";
  CHECK(follow_video({.next = std::filesystem::path()}, file, problem, notice));  // asked for the home screen
  CHECK(file.empty());
  CHECK(problem.empty());
  CHECK(notice.empty());
}

TEST_CASE("Launch: --start places the first video only", "[app][chain_end]") {
  std::int64_t start_us = 600'000'000;
  CHECK(take_launch_start(start_us, "e1.mkv", "e1.mkv") == 600'000'000);
  // The next episode, or a dropped video: its resume point decides, not the launch.
  CHECK(take_launch_start(start_us, "e1.mkv", "e2.mkv") == 0);
  CHECK(take_launch_start(start_us, "e1.mkv", "e1.mkv") == 0);
  // The named file did not open: the video chosen on the home screen instead is not the one to place.
  start_us = 600'000'000;
  CHECK(take_launch_start(start_us, "damaged.mkv", "e2.mkv") == 0);
  // Launched without a file: the first video opened.
  start_us = 600'000'000;
  CHECK(take_launch_start(start_us, {}, "e2.mkv") == 600'000'000);
  CHECK(take_launch_start(start_us, {}, "e3.mkv") == 0);
}

TEST_CASE("Another engine rebuilds the preset's chain, the same one keeps it", "[app][chain_end]") {
  constexpr std::optional kCuda = core::EngineId::Cuda;
  constexpr std::optional kVulkan = core::EngineId::Vulkan;
  CHECK(rebuilds_preset(UseEngine{.id = core::EngineId::Vulkan}, kCuda, kVulkan));
  CHECK(rebuilds_preset(UseEngine{.id = core::EngineId::Cuda}, kVulkan, kCuda));  // "Retry" too
  // The chosen engine refused by the card: the one that played still plays.
  CHECK_FALSE(rebuilds_preset(UseEngine{.id = core::EngineId::Cuda}, kVulkan, kVulkan));
  CHECK_FALSE(rebuilds_preset(OpenWizard{}, kCuda, kVulkan));
}

// Another video opened while the network share of the one playing no longer answers: its reading holds the
// teardown, and the process ends without it.
TEST_CASE("A teardown that never ends relaunches on the video asked for", "[app][chain_end]") {
  const RelaunchTracks tracks{.audio = 2,
                              .subtitle = std::optional<int>(4),
                              .dropped_subtitles = {"/share/ep01.ass"},
                              .subtitle_delay_ms = 250,
                              .muted = true};
  Reopen next{.position_us = 90'000'000, .paused = true};
  next.next_file = "/home/ep02.mkv";
  const auto wanted = relaunch_from_stuck(next, tracks);
  REQUIRE(wanted);
  CHECK(wanted->file == "/home/ep02.mkv");
  CHECK_FALSE(wanted->start_us);  // its own resume point, not the instant of the video left
  CHECK_FALSE(wanted->paused);
  CHECK(wanted->reason == RelaunchReason::Settings);
  // The tracks and the subtitles of the video left stay with it; the rest holds for the session.
  CHECK_FALSE(wanted->tracks.audio);
  CHECK_FALSE(wanted->tracks.subtitle);
  CHECK(wanted->tracks.dropped_subtitles.empty());
  CHECK(wanted->tracks.subtitle_delay_ms == 250);
  CHECK(wanted->tracks.muted);
  next.next_start_us = 5'000'000;
  next.next_paused = true;
  CHECK(relaunch_from_stuck(next, tracks)->start_us == 5'000'000);
  CHECK(relaunch_from_stuck(next, tracks)->paused);
  next.next_file = std::filesystem::path();  // back to the home screen
  REQUIRE(relaunch_from_stuck(next, tracks));
  CHECK(relaunch_from_stuck(next, tracks)->file.empty());
  // The same video reopened would come back to the reading that does not answer; an end asks for nothing.
  next.next_file.reset();
  CHECK_FALSE(relaunch_from_stuck(next, tracks));
  CHECK_FALSE(relaunch_from_stuck(std::nullopt, tracks));
}
