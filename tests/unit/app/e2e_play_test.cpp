// End to end: the real player plays a 2 s clip under software Vulkan, its window captured and its
// presentations recorded. Hidden ([.e2e]): run by the ctest "e2e:" test of the lavapipe job, under Xvfb.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stop_token>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "clip_writer.h"
#include "core/process.h"
#include "core/utf8_path.h"
#include "e2e_util.h"

namespace {

using namespace kirari::e2e;  // NOLINT(google-build-using-namespace)

// The real player on a file, under software Vulkan, settings in dir/settings.
Run play(const fs::path& file, const fs::path& dir, std::vector<std::string> extra) {
  std::vector<std::string> args = {"play",
                                   kirari::core::to_utf8(file),
                                   "--software-gpu",
                                   "--mute",
                                   "--no-upscale",
                                   "--rife=0",
                                   "--no-resume",
                                   "--window=320x180",
                                   "--data-dir=" + kirari::core::to_utf8(dir / "settings")};
  args.insert(args.end(), extra.begin(), extra.end());
  return run_player(std::move(args));
}

}  // namespace

// Acceptance scenario: a file cut at half length plays as far as it goes, then the player stops cleanly; an
// unreadable file does not close the window silently, the home screen says why.
TEST_CASE("End to end: truncated file played to its end, unreadable file refused with a message",
          "[.e2e][app]") {
  const auto clip =
      kirari::media::test::write_clip(kirari::media::test::ClipSpec{.name = "e2e-tronque-source.mkv",
                                                                    .width = 320,
                                                                    .height = 180,
                                                                    .frames = 50,
                                                                    .shot_frames = 50,
                                                                    .shot_lumas = {200}});
  REQUIRE(clip);
  const fs::path dir = fresh_dir("kirari-e2e-recipe");
  const fs::path truncated = dir / "tronque.mkv";
  {
    std::ifstream in(*clip, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::ofstream(truncated, std::ios::binary)
        .write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2));
  }
  const fs::path stats = dir / "stats.tsv";
  const Run cut = play(truncated, dir, {"--seconds=3", "--stats=" + kirari::core::to_utf8(stats)});
  INFO(cut.output);
  CHECK(cut.code == 0);
  CHECK(read_stats(stats).fresh >= 5);

  const fs::path garbage = dir / "damaged.mkv";
  std::ofstream(garbage, std::ios::binary) << std::string(4096, 'x');
  // The home screen waits: q closes it after 1.5 s.
  const Run bad = play(garbage, dir, {"--keys=1.5:q"});
  INFO(bad.output);
  CHECK(bad.code >= 0);  // exited on its own, neither crashed nor stuck
  CHECK(bad.output.find("unrecognized format") != std::string::npos);
}

// Acceptance scenario: a source of odd size (853×480, common anamorphic SD) plays.
TEST_CASE("End to end: an 853×480 source plays", "[.e2e][app]") {
  const auto clip = kirari::media::test::write_clip(kirari::media::test::ClipSpec{.name = "e2e-853x480.mkv",
                                                                                  .width = 853,
                                                                                  .height = 480,
                                                                                  .frames = 25,
                                                                                  .shot_frames = 25,
                                                                                  .shot_lumas = {200}});
  REQUIRE(clip);
  const fs::path dir = fresh_dir("kirari-e2e-853");
  const fs::path stats = dir / "stats.tsv";
  const Run run = play(alone(*clip, dir), dir, {"--seconds=1", "--stats=" + kirari::core::to_utf8(stats)});
  INFO(run.output);
  CHECK(run.code == 0);
  CHECK(read_stats(stats).fresh >= 3);
  // --seconds quits: the other clips in the folder do not follow on (they rewrote stats.tsv).
  CHECK(run.output.find("next episode") == std::string::npos);
}

// One key, one action (in 0.10.0 the action queue was no longer emptied, and every loop round replayed the
// pause).
TEST_CASE("End to end: a pause requested once applies once", "[.e2e][app]") {
  const auto clip = kirari::media::test::write_clip(kirari::media::test::ClipSpec{.name = "e2e-pause.mkv",
                                                                                  .width = 320,
                                                                                  .height = 180,
                                                                                  .frames = 50,
                                                                                  .shot_frames = 50,
                                                                                  .shot_lumas = {200}});
  REQUIRE(clip);
  const fs::path dir = fresh_dir("kirari-e2e-pause");
  const Run run = play(alone(*clip, dir), dir, {"--keys=0.5:Space,1.5:q"});
  INFO(run.output);
  CHECK(run.code >= 0);
  std::size_t pauses = 0;
  for (std::size_t at = run.output.find("action: pause"); at != std::string::npos;
       at = run.output.find("action: pause", at + 1)) {
    ++pauses;
  }
  CHECK(pauses == 1);
}

TEST_CASE("End to end: the player plays a 2 s clip, correct frame, skipped frames counted", "[.e2e][app]") {
  const fs::path player(KIRARI_PLAYER_EXE);
  REQUIRE(fs::is_regular_file(player));
  // A single bright shot (luma 200 out of 255, limited range), 2 s at 25 frames per second.
  const auto clip = kirari::media::test::write_clip(kirari::media::test::ClipSpec{.name = "e2e-2s.mkv",
                                                                                  .width = 320,
                                                                                  .height = 180,
                                                                                  .frames = 50,
                                                                                  .shot_frames = 50,
                                                                                  .shot_lumas = {200}});
  REQUIRE(clip);
  const fs::path dir = kirari::test::scratch_root() / "kirari-e2e";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path snapshot = dir / "capture.ppm";
  const fs::path stats = dir / "stats.tsv";
  std::string output;
  const auto exit = kirari::core::run_process(
      {.program = player,
       .args = {"play", kirari::core::to_utf8(alone(*clip, dir)), "--software-gpu", "--mute", "--no-upscale",
                "--rife=0", "--no-resume", "--window=640x360", "--seconds=2",
                "--data-dir=" + kirari::core::to_utf8(dir / "settings"),
                "--stats=" + kirari::core::to_utf8(stats), "--snapshot=" + kirari::core::to_utf8(snapshot),
                "--snapshot-at=1.5"},
       .timeout = std::chrono::seconds(120)},
      [&output](std::string_view line) {
        output += line;
        output += '\n';
      },
      std::stop_token{});
  INFO(output);
  REQUIRE(exit);
  REQUIRE(exit->kind == kirari::core::ExitKind::Exited);
  REQUIRE(exit->code == 0);
  const Picture picture = read_ppm(snapshot);
  REQUIRE(picture.width > 0);
  // The clip: luma 200 in limited range with its ±12 gradient, plane 0's chroma (a pale green), i.e. RGB 155,
  // 238, 151 in BT.709 in the middle of the gradient (luma 214 out of 255, ±14). SDR output renders it as is,
  // grade included (a bright, uniform SDR image has nothing to lift): judged against the source, outside the
  // playback bar.
  const double luma = clear_band_luma(picture);
  CHECK(luma > 200.0);
  CHECK(luma < 228.0);
  const std::size_t probe =
      (static_cast<std::size_t>(picture.height * 3 / 8) * static_cast<std::size_t>(picture.width) +
       static_cast<std::size_t>(picture.width / 2)) *
      3;
  CHECK(std::abs(picture.rgb[probe] - 155) <= 16);
  CHECK(std::abs(picture.rgb[probe + 1] - 238) <= 16);
  CHECK(std::abs(picture.rgb[probe + 2] - 151) <= 16);
  CHECK(output.find("next episode") == std::string::npos);  // --seconds quits, without following on
  const Presented presented = read_stats(stats);
  // 50 frames in 2 s. On the CI runner, lavapipe takes about 40 ms per frame and skips some of them (25 new,
  // 11 skipped in one run): the frame rate is not judged here, only that playback moves on and that each
  // missing frame is counted.
  CHECK(presented.fresh >= 15);
  CHECK(presented.fresh + presented.dropped >= 30);
}

namespace {

// The settings folder of a first trial launch: "Open with" already noted, so that the assistant does not
// register the trial player on the machine running the tests.
fs::path first_launch_dir(const std::string& name) {
  const fs::path dir = fresh_dir(name);
  fs::create_directories(dir / "settings");
  std::ofstream(dir / "settings" / "settings.toml") << "version = 1\nopen_with_registered = true\n";
  return dir;
}

std::string slurp(const fs::path& path) {
  std::ifstream in(path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::optional<fs::path> wizard_clip(const std::string& name) {
  auto clip = kirari::media::test::write_clip(kirari::media::test::ClipSpec{
      .name = name, .width = 320, .height = 180, .frames = 50, .shot_frames = 50, .shot_lumas = {200}});
  if (!clip) return std::nullopt;
  return *clip;
}

}  // namespace

// run_engine_screen end to end, keyboard only. "q" no longer closes the player there, Enter means "Next", Tab
// leads to "Apply and start"; the choices are written and playback follows.
TEST_CASE("End to end: the wizard is walked through with the keyboard, \"q\" does not close it",
          "[.e2e][app]") {
  const auto clip = wizard_clip("e2e-assistant.mkv");
  REQUIRE(clip);
  const fs::path dir = first_launch_dir("kirari-e2e-assistant");
  // Welcome: Tab goes through the bottom buttons, the language, "Customize" then "Keep the recommended
  // settings", which Enter picks: the tastes are skipped. "Settings for this PC" puts the focus on "Calibrate
  // this PC"; Tab leads to "Use the estimated settings", which Enter picks: the assistant does not calibrate.
  // The result gives focus back to "Apply and start", which Enter picks. The last "q" falls during playback.
  const Run run =
      play(alone(*clip, dir), dir,
           {"--first-run",
            "--keys=0.5:q,1:Tab,1.3:Tab,1.6:Tab,1.9:Tab,2.2:Return,2.7:Tab,3.1:Return,3.8:Return,7.3:q"});
  INFO(run.output);
  CHECK(run.code == 0);
  CHECK(run.output.find("wizard: ") != std::string::npos);
  CHECK(run.output.find("engines chosen: Vulkan") != std::string::npos);
  CHECK(run.output.find("machine calibration") == std::string::npos);
  CHECK(slurp(dir / "settings" / "settings.toml").find("first_run_done = true") != std::string::npos);
  CHECK(slurp(dir / "settings" / "play.toml").find("preset = 'auto'") != std::string::npos);
}
