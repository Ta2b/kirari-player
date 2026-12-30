// End to end: the real player plays a 2 s clip under software Vulkan, its window captured and its
// presentations recorded. Hidden ([.e2e]): run by the ctest "e2e:" test of the lavapipe job, under Xvfb.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../../support/scratch_dir.h"
#include "app/play/session/resume.h"
#include "app/play/session/series_folders.h"
#include "app/play/settings/settings.h"
#include "app/play/system/discord_ipc.h"
#include "clip_writer.h"
#include "core/process.h"
#include "core/utf8_path.h"
#include "e2e_util.h"

#ifndef _WIN32
#include <poll.h>
#include <sys/socket.h>

#include "app/play/system/unix_socket.h"
#endif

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

int count_of(const std::string& text, std::string_view what) {
  int count = 0;
  for (std::size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) ++count;
  return count;
}

// The pts of the first picture presented by the last opening of the chain; -1 if none was. The presentations
// before it (the interface alone) carry no pts.
std::int64_t first_pts_us(const fs::path& stats) {
  std::ifstream in(stats);
  std::string line;
  std::getline(in, line);  // the header
  while (std::getline(in, line)) {
    std::istringstream row(line);
    std::string cell;
    for (int column = 0; column < 3; ++column) std::getline(row, cell, '\t');
    if (const std::int64_t pts = cell.empty() ? -1 : std::stoll(cell); pts >= 0) return pts;
  }
  return -1;
}

// The pts of the last picture presented by the last opening of the chain (--stats starts over at each one).
std::int64_t last_pts_us(const fs::path& stats) {
  std::ifstream in(stats);
  std::string line;
  std::string last;
  std::getline(in, line);  // the header: seq, host_us, pts_us…
  while (std::getline(in, line)) last = line;
  std::istringstream row(last);
  std::string cell;
  for (int column = 0; column < 3; ++column) std::getline(row, cell, '\t');
  return cell.empty() ? -1 : std::stoll(cell);
}

// An MPEG-TS that changes size after 2 s: 320x180 (dark), then 4 s of 640x360 (bright). starts_over: each
// part on its own timestamps, as two files put end to end.
fs::path resized_clip(const fs::path& dir, bool starts_over = false) {
  const auto part = [&](std::string name, int width, int height, int frames, int luma) {
    return kirari::media::test::ClipSpec{.name = std::move(name),
                                         .container = "mpegts",
                                         .codec = kirari::media::test::VideoCodec::Mpeg4,
                                         .width = width,
                                         .height = height,
                                         .frames = frames,
                                         .shot_frames = frames,
                                         .shot_lumas = {luma}};
  };
  kirari::media::test::ClipSpec second =
      part(starts_over ? "e2e-part-360-zero.ts" : "e2e-part-360.ts", 640, 360, 100, 180);
  second.video_delay = starts_over ? 0 : 50;
  const auto joined = kirari::media::test::join_clips(starts_over ? "e2e-starts-over.ts" : "e2e-resized.ts",
                                                      part("e2e-part-180.ts", 320, 180, 50, 60), second);
  REQUIRE(joined);
  return alone(*joined, dir);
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
  CHECK_FALSE(run.output.contains("the source changed size"));  // the crop is not a change of size
  // --seconds quits: the other clips in the folder do not follow on (they rewrote stats.tsv).
  CHECK(run.output.find("next episode") == std::string::npos);
}

// --start belongs to the video of the launch: the next episode starts at its own place.
TEST_CASE("End to end: --start places the first video only", "[.e2e][app]") {
  const auto clip = kirari::media::test::write_clip(kirari::media::test::ClipSpec{.name = "e2e-start.mkv",
                                                                                  .width = 320,
                                                                                  .height = 180,
                                                                                  .frames = 100,
                                                                                  .shot_frames = 100,
                                                                                  .shot_lumas = {200}});
  REQUIRE(clip);
  const fs::path dir = fresh_dir("kirari-e2e-start");
  const fs::path first = dir / "Show - 01.mkv";
  fs::copy_file(*clip, first);
  fs::copy_file(*clip, dir / "Show - 02.mkv");
  const fs::path stats = dir / "stats.tsv";  // of the last opening
  const Run run = play(first, dir, {"--start=2", "--stats=" + kirari::core::to_utf8(stats)});
  INFO(run.output);
  CHECK(run.code == 0);
  CHECK(run.output.contains("next episode: Show - 02.mkv"));
  CHECK(first_pts_us(stats) >= 0);
  CHECK(first_pts_us(stats) < 1'000'000);
}

// The next file of the folder is of another series: the end of the video leaves it there, the key N opens it.
TEST_CASE("End to end: continuous playback stops at the end of a series", "[.e2e][app]") {
  const auto clip = kirari::media::test::write_clip(kirari::media::test::ClipSpec{.name = "e2e-series.mkv",
                                                                                  .width = 320,
                                                                                  .height = 180,
                                                                                  .frames = 72,
                                                                                  .shot_frames = 72,
                                                                                  .shot_lumas = {200}});
  REQUIRE(clip);
  const fs::path dir = fresh_dir("kirari-e2e-series");
  for (const char* name : {"Akira Quest - 11.mkv", "Akira Quest - 12.mkv", "Banana Fish - 01.mkv"})
    fs::copy_file(*clip, dir / name);
  const Run whole = play(dir / "Akira Quest - 11.mkv", dir, {});
  INFO(whole.output);
  CHECK(whole.code == 0);
  CHECK(whole.output.contains("next episode: Akira Quest - 12.mkv"));
  CHECK_FALSE(whole.output.contains("Banana Fish"));
  const Run stepped = play(dir / "Akira Quest - 12.mkv", dir, {"--keys=1:n"});
  INFO(stepped.output);
  CHECK(stepped.code == 0);
  CHECK(stepped.output.contains("next episode: Banana Fish - 01.mkv"));
}

#ifndef _WIN32
// A Discord that answers every command, one connection after the other, and keeps the activities received:
// the line of the episode, or "none" for a cleared one.
class FakeDiscord {
 public:
  explicit FakeDiscord(const fs::path& path) : server_(kirari::app::play::local_socket::unix_socket()) {
    const auto address = kirari::app::play::local_socket::socket_address(path);
    REQUIRE(address);
    REQUIRE(::bind(server_.get(), kirari::app::play::local_socket::as_sockaddr(*address),
                   sizeof(sockaddr_un)) == 0);
    REQUIRE(::listen(server_.get(), 4) == 0);
    thread_ = std::jthread([this](const std::stop_token& stop) { serve(stop); });
  }
  std::vector<std::string> finish() {
    thread_.request_stop();
    thread_.join();
    return std::move(seen_);
  }

 private:
  static bool ready(int fd) {
    pollfd waited{.fd = fd, .events = POLLIN, .revents = 0};
    return ::poll(&waited, 1, 100) > 0;
  }
  static std::string read_frame(int fd) {
    using namespace std::chrono_literals;
    std::string head(8, '\0');
    if (!kirari::app::play::local_socket::read_exact(fd, head, 2000ms)) return {};
    std::string body(kirari::app::play::discord_header(head).length, '\0');
    if (!kirari::app::play::local_socket::read_exact(fd, body, 2000ms)) return {};
    return body;
  }
  void serve(const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      if (!ready(server_.get())) continue;
      const kirari::app::play::local_socket::Fd client(::accept(server_.get(), nullptr, nullptr));
      while (!stop.stop_requested()) {
        if (!ready(client.get())) continue;
        const std::string body = read_frame(client.get());
        if (body.empty()) break;
        if (body.contains(R"("activity":null)"))
          seen_.emplace_back("none");
        else if (const std::size_t at = body.find("Episode "); at != std::string::npos)
          seen_.push_back(body.substr(at, 9));
        kirari::app::play::local_socket::write_all(
            client.get(), kirari::app::play::discord_frame(kirari::app::play::DiscordOp::Frame,
                                                           R"({"cmd":"DISPATCH","evt":"READY"})"));
      }
    }
  }

  kirari::app::play::local_socket::Fd server_;
  std::vector<std::string> seen_;  // read after the join
  std::jthread thread_;
};

// The activity goes from one episode to the next: cleared while the next one opens, it left the profile for
// seconds, then came back.
TEST_CASE("End to end: the Discord activity holds between two episodes", "[.e2e][app]") {
  const auto clip = kirari::media::test::write_clip(kirari::media::test::ClipSpec{.name = "e2e-discord.mkv",
                                                                                  .width = 320,
                                                                                  .height = 180,
                                                                                  .frames = 50,
                                                                                  .shot_frames = 50,
                                                                                  .shot_lumas = {200}});
  REQUIRE(clip);
  const fs::path dir = fresh_dir("kirari-e2e-discord");
  fs::copy_file(*clip, dir / "Show - 01.mkv");
  fs::copy_file(*clip, dir / "Show - 02.mkv");
  fs::create_directories(dir / "settings");
  std::ofstream(dir / "settings" / "play.toml") << "version = 2\n[general]\ndiscord_activity = true\n";
  // The series is known for the folder: nothing is asked to AniList.
  REQUIRE(kirari::app::play::remember_folder_series(
      dir / "settings" / "series.tsv", dir,
      {.anilist_id = 1, .episodes = 2, .title = "Show", .name_title = "Show"}));
  const char* const runtime = std::getenv("XDG_RUNTIME_DIR");
  const std::optional<std::string> before = runtime ? std::optional<std::string>(runtime) : std::nullopt;
  FakeDiscord discord(dir / "discord-ipc-0");
  ::setenv("XDG_RUNTIME_DIR", dir.c_str(), 1);
  const Run run = play(dir / "Show - 01.mkv", dir, {});
  if (before)
    ::setenv("XDG_RUNTIME_DIR", before->c_str(), 1);
  else
    ::unsetenv("XDG_RUNTIME_DIR");
  const std::vector<std::string> seen = discord.finish();
  INFO(run.output);
  CHECK(run.code == 0);
  const auto second = std::ranges::find(seen, "Episode 2");
  CHECK(std::ranges::contains(seen, "Episode 1"));
  REQUIRE(second != seen.end());
  CHECK(std::find(seen.begin(), second, "none") == second);
  CHECK(seen.back() == "none");
}
#endif

// --mute gives the launch its volume: once raised in the player, the next episode does not start muted again.
TEST_CASE("End to end: the volume raised after --mute holds for the next episode", "[.e2e][app]") {
  const auto clip_of = [](const char* name, int frames) {
    return kirari::media::test::write_clip(kirari::media::test::ClipSpec{.name = name,
                                                                         .width = 320,
                                                                         .height = 180,
                                                                         .frames = frames,
                                                                         .shot_frames = frames,
                                                                         .shot_lumas = {120}});
  };
  const auto first = clip_of("e2e-muted-1.mkv", 50);
  const auto second = clip_of("e2e-muted-2.mkv", 125);
  REQUIRE(first);
  REQUIRE(second);
  const fs::path dir = fresh_dir("kirari-e2e-muted");
  fs::copy_file(*first, dir / "Show - 01.mkv");
  fs::copy_file(*second, dir / "Show - 02.mkv");
  // The keys' clock starts again with each video: the second one is pressed in the second episode.
  const Run run = play(dir / "Show - 01.mkv", dir, {"--keys=0.3:Up,3:Up"});
  INFO(run.output);
  CHECK(run.code == 0);
  const auto settings = kirari::app::play::load_settings(dir / "settings" / "play.toml");
  REQUIRE(settings);
  CHECK(settings->volume == Catch::Approx(0.1F));  // two steps up from 0
}

TEST_CASE("End to end: a grade turned off by Ctrl+G stays off for the next episode, not in play.toml",
          "[.e2e][app]") {
  const auto clip = kirari::media::test::write_clip(kirari::media::test::ClipSpec{.name = "e2e-shortcut.mkv",
                                                                                  .width = 320,
                                                                                  .height = 180,
                                                                                  .frames = 75,
                                                                                  .shot_frames = 75,
                                                                                  .shot_lumas = {120}});
  REQUIRE(clip);
  const fs::path dir = fresh_dir("kirari-e2e-shortcut");
  fs::copy_file(*clip, dir / "Show - 01.mkv");
  fs::copy_file(*clip, dir / "Show - 02.mkv");
  const Run run = play(dir / "Show - 01.mkv", dir, {"--keys=1:ctrl+g"});
  INFO(run.output);
  CHECK(run.code == 0);
  // One line per opening.
  const std::size_t next = run.output.find("next episode: Show - 02.mkv");
  REQUIRE(next != std::string::npos);
  CHECK(run.output.substr(0, next).contains("graded SDR picture"));
  CHECK(run.output.substr(next).contains("no anime grade"));
  const auto settings = kirari::app::play::load_settings(dir / "settings" / "play.toml");
  REQUIRE(settings);
  CHECK(settings->grade);
}

// Turned off then on again on a video that cannot interpolate: refused there, not for the next episode.
TEST_CASE("End to end: Ctrl+I pressed twice on a 60 fps video leaves the next episode interpolated",
          "[.e2e][app]") {
  const auto clip_of = [](const char* name, int fps, int frames) {
    return kirari::media::test::write_clip(kirari::media::test::ClipSpec{.name = name,
                                                                         .width = 320,
                                                                         .height = 180,
                                                                         .frames = frames,
                                                                         .frame_rate = {fps, 1},
                                                                         .shot_frames = frames,
                                                                         .shot_lumas = {120}});
  };
  const auto fast = clip_of("e2e-twice-60.mkv", 60, 180);
  const auto episode = clip_of("e2e-twice-24.mkv", 24, 24);
  REQUIRE(fast);
  REQUIRE(episode);
  const fs::path dir = fresh_dir("kirari-e2e-twice");
  fs::copy_file(*fast, dir / "Show - 01.mkv");
  fs::copy_file(*episode, dir / "Show - 02.mkv");
  const Run run = play(dir / "Show - 01.mkv", dir, {"--rife=2", "--keys=0.7:ctrl+i,1.4:ctrl+i"});
  INFO(run.output);
  CHECK(run.code == 0);
  const std::size_t next = run.output.find("next episode: Show - 02.mkv");
  REQUIRE(next != std::string::npos);
  CHECK(run.output.substr(0, next).contains("live interpolation: ×0"));
  // The interpolation is asked for again: it plays, or its model is missing on this machine.
  const std::string second = run.output.substr(next);
  CHECK((second.contains("Show - 02.mkv: RIFE") || second.contains("RIFE model not found")));
}

// The grade before the warp follows what the screen last published: an episode opened after another one must
// not take the previous one's. The screen grades the first sources itself, as in the first video of a
// session.
TEST_CASE("End to end: an HDR file opened after a graded SDR one is never graded", "[.e2e][app]") {
  kirari::media::test::ClipSpec sdr{.name = "e2e-grade-sdr.mkv",
                                    .width = 320,
                                    .height = 180,
                                    .frames = 96,
                                    .frame_rate = {24, 1},
                                    .color = {.primaries = AVCOL_PRI_BT709,
                                              .transfer = AVCOL_TRC_BT709,
                                              .matrix = AVCOL_SPC_BT709,
                                              .range = AVCOL_RANGE_MPEG},
                                    .shot_frames = 96,
                                    .shot_lumas = {120}};
  kirari::media::test::ClipSpec hdr = sdr;
  hdr.name = "e2e-grade-hdr.mkv";
  hdr.pixel_format = AV_PIX_FMT_YUV420P10LE;
  hdr.color = {.primaries = AVCOL_PRI_BT2020,
               .transfer = AVCOL_TRC_SMPTE2084,
               .matrix = AVCOL_SPC_BT2020_NCL,
               .range = AVCOL_RANGE_MPEG,
               .siting = AVCHROMA_LOC_TOPLEFT,
               .hdr10 = true};
  hdr.shot_frames = 0;
  hdr.shot_lumas.clear();
  const auto first = kirari::media::test::write_clip(sdr);
  const auto second = kirari::media::test::write_clip(hdr);
  REQUIRE(first);
  REQUIRE(second);
  const fs::path dir = fresh_dir("kirari-e2e-grade");
  fs::copy_file(*first, dir / "Show - 01.mkv");
  fs::copy_file(*second, dir / "Show - 02.mkv");
  const Run run = play(dir / "Show - 01.mkv", dir, {"--rife=2", "--keys=1.5:n"});
  INFO(run.output);
  CHECK(run.code == 0);
  REQUIRE(run.output.contains("next episode: Show - 02.mkv"));
  // One line per chain, when it closes; none without a model of interpolation on this machine.
  constexpr std::string_view kLine = "grade before the warp: ";
  const std::size_t sdr_chain = run.output.find(kLine);
  if (sdr_chain == std::string::npos) SKIP("no interpolation model on this machine");
  CHECK_FALSE(run.output.substr(sdr_chain).starts_with("grade before the warp: 0 source"));
  const std::size_t hdr_chain = run.output.find(kLine, sdr_chain + 1);
  REQUIRE(hdr_chain != std::string::npos);
  CHECK(run.output.substr(hdr_chain).starts_with("grade before the warp: 0 source"));
}

// A capture whose size changes on the way: the chain reopens once, at the new size, and nothing of the second
// part is lost.
TEST_CASE("End to end: a source that changes size plays to its end", "[.e2e][app]") {
  const fs::path dir = fresh_dir("kirari-e2e-resized");
  const fs::path stats = dir / "stats.tsv";
  const Run run = play(resized_clip(dir), dir, {"--stats=" + kirari::core::to_utf8(stats)});
  INFO(run.output);
  CHECK(run.code == 0);
  CHECK(count_of(run.output, "the source changed size") == 1);
  CHECK(run.output.contains("Resolution: 640x360"));
  CHECK(last_pts_us(stats) >= 5'900'000);
}

// Playback resumed past the change opens at the container's size, that of the start; going back before it
// reopens at the first size. Each crossing costs one reopening, and the user's seeks are not held against the
// source.
TEST_CASE("End to end: seeks across a size change", "[.e2e][app]") {
  const fs::path dir = fresh_dir("kirari-e2e-resized-seek");
  const fs::path clip = resized_clip(dir);
  const fs::path stats = dir / "stats.tsv";
  const Run late = play(clip, dir, {"--start=3", "--stats=" + kirari::core::to_utf8(stats)});
  INFO(late.output);
  CHECK(late.code == 0);
  CHECK(count_of(late.output, "the source changed size") == 1);
  CHECK(last_pts_us(stats) >= 5'900'000);

  // Back to the start from the second part, which then plays again up to the end.
  const Run back =
      play(clip, dir, {"--start=3", "--keys=1.5:Left", "--stats=" + kirari::core::to_utf8(stats)});
  INFO(back.output);
  CHECK(back.code == 0);
  CHECK(count_of(back.output, "the source changed size") == 3);
  CHECK(last_pts_us(stats) >= 5'900'000);
}

// Two files put end to end, each on its own timestamps: the second part plays from its start, where an
// instant would lead back to the first.
TEST_CASE("End to end: a size change where the timestamps start over", "[.e2e][app]") {
  const fs::path dir = fresh_dir("kirari-e2e-starts-over");
  const fs::path stats = dir / "stats.tsv";
  const Run run = play(resized_clip(dir, true), dir, {"--stats=" + kirari::core::to_utf8(stats)});
  INFO(run.output);
  CHECK(run.code == 0);
  CHECK(count_of(run.output, "the source changed size") == 1);
  CHECK(run.output.contains("Resolution: 640x360"));
  CHECK(last_pts_us(stats) >= 3'900'000);
}

// An exported file keeps one size: the export stops at the change and leaves nothing behind it.
TEST_CASE("End to end: the export stops at a size change, without a partial file", "[.e2e][app]") {
  const fs::path dir = fresh_dir("kirari-e2e-resized-export");
  const fs::path out = dir / "out";
  fs::create_directories(out);
  const Run run = play(resized_clip(dir), dir,
                       {"--keys=0.3:export-lossless=" + kirari::core::to_utf8(out / "export.mkv") + ",20:q"});
  INFO(run.output);
  CHECK(run.output.contains("export: SourceResized 640x360"));
  CHECK_FALSE(run.output.contains("export done"));
  CHECK(fs::is_empty(out));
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
  // 11 skipped in one run, fewer than 15 new on a loaded machine): the frame rate is not judged here, only
  // that playback moves on and that each missing frame is counted.
  CHECK(presented.fresh >= 2);
  CHECK(std::ranges::is_sorted(presented.pts_us, std::ranges::less_equal{}));
  CHECK(presented.fresh + presented.dropped >= 30);
}

#if defined(__linux__)
namespace {

// The instant of the picture that --snapshot took, as the log gives it ("(frame source at 0:01,520)"); -1
// before the first one.
int captured_ms(const std::string& log) {
  constexpr std::string_view kBefore = "(frame source at ";
  const std::size_t at = log.find(kBefore);
  if (at == std::string::npos) return -1;
  std::istringstream text(log.substr(at + kBefore.size()));
  int minutes = 0;
  int seconds = 0;
  int ms = 0;
  char separator = 0;
  text >> minutes >> separator >> seconds >> separator >> ms;
  return text ? (minutes * 60 + seconds) * 1000 + ms : -1;
}

std::int64_t median(std::vector<std::int64_t> values) {
  std::ranges::sort(values);
  return values[values.size() / 2];
}

}  // namespace

// Sound, subtitles and picture in the same playback: the sound leads the clock, the picture follows it, and
// the subtitle is composed on the frame of its instant. SDL's dummy driver consumes the sound at its rate.
TEST_CASE("End to end: a clip with sound and subtitles plays in step", "[.e2e][app]") {
  // A green shot, and a red ASS drawing in the middle of the picture (a script of 64 x 48) from 0.5 to 3 s.
  const auto clip = kirari::media::test::write_clip(kirari::media::test::ClipSpec{
      .name = "e2e-sound.mkv",
      .width = 320,
      .height = 180,
      .frames = 150,
      .audio = {{.is_default = true, .encoder = "aac"}},
      .subtitles =
          {{.language = "fre",
            .is_default = true,
            .events = {{.start_ms = 500,
                        .duration_ms = 2500,
                        .text = R"({\an5\pos(32,16)\bord0\shad0\c&H0000FF&\p1}m 0 0 l 16 0 16 8 0 8)"}}}},
      .interleave_subtitles = true,
      .shot_frames = 150,
      .shot_lumas = {120}});
  REQUIRE(clip);
  const fs::path dir = fresh_dir("kirari-e2e-sound");
  const fs::path file = alone(*clip, dir);
  const fs::path stats = dir / "stats.tsv";
  const fs::path snapshot = dir / "capture.ppm";
  // Playback pauses on its first picture at from_ms or after, and the capture shows that one. The time it
  // takes to get there is the machine's (seconds, with the shaders to compile): a capture taken before is
  // taken again later, and so is one of a picture that skipped the whole interval.
  const auto subtitled = [&](int from_ms, int to_ms) {
    Run run;
    int shown_ms = -1;
    for (const int wait_s : {6, 18, 54}) {
      run = run_player(
          {"play", kirari::core::to_utf8(file), "--software-gpu", "--no-upscale", "--rife=0", "--no-resume",
           "--window=640x360", "--debug", std::format("--pause-at={}", from_ms / 1000.0),
           std::format("--snapshot-at={}", wait_s), std::format("--seconds={}", wait_s + 1),
           "--data-dir=" + kirari::core::to_utf8(dir / "settings"), "--stats=" + kirari::core::to_utf8(stats),
           "--snapshot=" + kirari::core::to_utf8(snapshot)});
      shown_ms = captured_ms(run.output);
      if (shown_ms >= from_ms && shown_ms < to_ms) break;
    }
    INFO(run.output);
    CHECK(run.code == 0);
    CHECK(run.output.contains("Audio: aac"));
    CHECK_FALSE(run.output.contains("playing without sound"));
    // The sound's clock ran: the picture followed it there.
    REQUIRE(shown_ms >= from_ms);
    REQUIRE(shown_ms < to_ms);
    const Presented presented = read_stats(stats);
    REQUIRE(presented.fresh >= 2);
    CHECK(std::ranges::is_sorted(presented.pts_us, std::ranges::less_equal{}));
    // A loaded machine shows a picture late by a few of its own presentations: not a picture left behind.
    CHECK(median(presented.lag_us) < 500'000 + 3 * median(presented.gap_us));
    const Picture picture = read_ppm(snapshot);
    REQUIRE(picture.width > 0);
    const std::size_t probe =
        (static_cast<std::size_t>(picture.height / 3) * static_cast<std::size_t>(picture.width) +
         static_cast<std::size_t>(picture.width / 2)) *
        3;
    return picture.rgb[probe] > 150 && picture.rgb[probe + 1] < 60;
  };
  ::setenv("SDL_AUDIO_DRIVER", "dummy", 1);
  CHECK(subtitled(1500, 3000));
  CHECK_FALSE(subtitled(4000, 6000));  // the subtitle left with its instant
}
#endif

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

TEST_CASE("End to end: a video of the home screen is resumed with the arrows and Enter", "[.e2e][app]") {
  const auto clip = kirari::media::test::write_clip(kirari::media::test::ClipSpec{.name = "e2e-resumed.mkv",
                                                                                  .width = 320,
                                                                                  .height = 180,
                                                                                  .frames = 72,
                                                                                  .shot_frames = 72,
                                                                                  .shot_lumas = {200}});
  REQUIRE(clip);
  const fs::path dir = fresh_dir("kirari-e2e-resumed");
  fs::create_directories(dir / "settings");
  for (const char* name : {"Show - 01.mkv", "Show - 02.mkv", "Show - 03.mkv"}) {
    fs::copy_file(*clip, dir / name);
    const auto video = kirari::app::play::video_identity(dir / name);
    REQUIRE(video);
    REQUIRE(kirari::app::play::remember_position(dir / "settings" / "resume.tsv", *video, 60'000'000,
                                                 1'440'000'000));
  }
  // The latest first: 03, 02, 01. The last "q" falls during the playback or after it, on the home screen.
  const Run run = run_player({"play", "--software-gpu", "--mute", "--no-upscale", "--rife=0",
                              "--window=640x360", "--data-dir=" + kirari::core::to_utf8(dir / "settings"),
                              "--keys=0.5:down,0.7:down,0.9:Return,1.5:q"});
  INFO(run.output);
  CHECK(run.code == 0);
  CHECK(run.output.contains("home: Show - 02.mkv"));
}

// run_engine_screen end to end, keyboard only. "q" no longer closes the player there, Enter means "Next", Tab
// leads to "Apply and start"; the choices are written and playback follows.
TEST_CASE("End to end: the wizard is walked through with the keyboard, \"q\" does not close it",
          "[.e2e][app]") {
  const auto clip = wizard_clip("e2e-assistant.mkv");
  REQUIRE(clip);
  const fs::path dir = first_launch_dir("kirari-e2e-assistant");
  // Welcome: Tab goes through "Customize", the language, then "Keep the recommended settings", which Enter
  // picks: the tastes are skipped. "Settings for this PC" puts the focus on "Calibrate
  // this PC"; Tab leads to "Use the estimated settings", which Enter picks: the assistant does not calibrate.
  // The result gives focus back to "Apply and start", which Enter picks. The last "q" falls during playback.
  const Run run = play(alone(*clip, dir), dir,
                       {"--first-run", "--window=960x600",
                        "--keys=0.5:q,1:Tab,1.3:Tab,1.6:Tab,2.2:Return,2.7:Tab,3.1:Return,3.8:Return,7.3:q"});
  INFO(run.output);
  CHECK(run.code == 0);
  CHECK(run.output.find("wizard: ") != std::string::npos);
  CHECK(run.output.find("engines chosen: Vulkan") != std::string::npos);
  CHECK(run.output.find("machine calibration") == std::string::npos);
  CHECK(slurp(dir / "settings" / "settings.toml").find("first_run_done = true") != std::string::npos);
  CHECK(slurp(dir / "settings" / "play.toml").find("preset = 'auto'") != std::string::npos);
}
