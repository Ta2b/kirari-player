// The subtitle track read ahead by a second demuxer. The clip is written by the test (MPEG-4, a keyframe
// every 4 s, ASS): no binary in the repository.
#include "app/play/session/subtitle_lead.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <thread>
#include <variant>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "clip_writer.h"
#include "media/demuxer.h"

namespace kirari::app::play {
namespace {

using namespace std::chrono_literals;

constexpr int kVideo = 0;
constexpr int kSubtitles = 1;

// 12 s at 25 fps, keyframes at 0, 4 and 8 s. The line "Long" starts at 1 s and lasts until 7 s: a seek to 6
// s starts again from the 4 s keyframe, after its start.
std::filesystem::path clip() {
  static const auto path = media::test::write_clip(media::test::ClipSpec{
      .name = "app-subtitle-lead.mkv",
      .codec = media::test::VideoCodec::Mpeg4,
      .frames = 300,
      .gop = 100,
      .subtitles = {{.language = "fre",
                     .is_default = true,
                     .events = {{.start_ms = 1000, .duration_ms = 6000, .text = "Long"},
                                {.start_ms = 6500, .duration_ms = 500, .text = "Six"},
                                {.start_ms = 9000, .duration_ms = 500, .text = "Nine"},
                                {.start_ms = 11000, .duration_ms = 500, .text = "Eleven"}}}},
  });
  REQUIRE(path);
  return *path;
}

// 100 s at 25 fps, a keyframe every 4 s. Credits scroll from 5 s to 95 s; a short line comes at 20 s and 80
// s, and nothing between 25 s and 75 s.
std::filesystem::path long_clip() {
  static const auto path = media::test::write_clip(media::test::ClipSpec{
      .name = "app-subtitle-lead-long.mkv",
      .codec = media::test::VideoCodec::Mpeg4,
      .frames = 2500,
      .gop = 100,
      .subtitles = {{.language = "fre",
                     .is_default = true,
                     .events = {{.start_ms = 5000, .duration_ms = 90000, .text = "Credits"},
                                {.start_ms = 20000, .duration_ms = 1000, .text = "Twenty"},
                                {.start_ms = 80000, .duration_ms = 1000, .text = "Eighty"}}}},
      .interleave_subtitles = true,
  });
  REQUIRE(path);
  return *path;
}

struct Rig {
  explicit Rig(std::filesystem::path file = clip())
      : lead(SubtitleLeadConfig{.file = std::move(file), .reference = kVideo, .inbox = inbox}) {}
  std::shared_ptr<subs::SubsInbox> inbox = std::make_shared<subs::SubsInbox>(subs::kSubsInboxBounds);
  SubtitleLead lead;

  // The thread has read everything: the starts of the packets subs received, in order.
  std::vector<std::int64_t> starts() {
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!lead.idle() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
    REQUIRE(lead.idle());
    std::vector<std::int64_t> out;
    while (auto message = inbox->try_pop()) {
      if (const auto* packet = std::get_if<subs::TrackPacket>(&*message)) {
        CHECK(packet->track == static_cast<std::uint32_t>(kSubtitles) + 1U);
        out.push_back(packet->packet.start_us);
      }
    }
    return out;
  }
};

bool has(const std::vector<std::int64_t>& starts, std::int64_t start_us) {
  return std::ranges::contains(starts, start_us);
}

}  // namespace

// Before: the source started again from the 4 s keyframe; the line started at 1 s never arrived.
TEST_CASE("Subtitles ahead: the source alone loses the line started before the keyframe", "[app][subs]") {
  auto demuxer = media::Demuxer::open(clip());
  REQUIRE(demuxer);
  REQUIRE(demuxer->seek(6'000'000, kVideo, media::SeekTarget::PreviousKeyframe));
  std::vector<std::int64_t> starts;
  while (auto packet = demuxer->read()) {
    if (!*packet || (*packet)->pts_us > 7'000'000) break;
    if ((*packet)->track == kSubtitles) starts.push_back((*packet)->pts_us);
  }
  CHECK(has(starts, 6'500'000));
  CHECK_FALSE(has(starts, 1'000'000));
}

TEST_CASE("Subtitles ahead: a seek re-reads the line started before the keyframe", "[app][subs]") {
  Rig rig;
  rig.lead.select(kSubtitles);
  rig.lead.seek(6'000'000);
  const std::vector<std::int64_t> starts = rig.starts();
  CHECK(has(starts, 1'000'000));  // started 5 s before the target, it lasts until 7 s
  CHECK(has(starts, 6'500'000));
  CHECK_FALSE(has(starts, 11'000'000));  // beyond the target + 1 s, the source delivers on time
  CHECK(rig.lead.sent() == starts.size());
}

TEST_CASE("Subtitles ahead: a negative delay reads the track that much ahead", "[app][subs]") {
  Rig rig;
  rig.lead.select(kSubtitles);
  // At 2 s with −8 s, libass reads instant 10 s: the track is read up to 11 s.
  rig.lead.follow(2'000'000, -8'000'000);
  const std::vector<std::int64_t> starts = rig.starts();
  CHECK(has(starts, 9'000'000));
  CHECK(has(starts, 11'000'000));
}

TEST_CASE("Subtitles ahead: nothing without a negative delay, without seek or without track", "[app][subs]") {
  Rig rig;
  rig.lead.select(kSubtitles);
  rig.lead.follow(2'000'000, 500'000);  // a positive delay: the source delivers on time
  CHECK(rig.starts().empty());
  rig.lead.select(std::nullopt);  // an external file, read whole
  rig.lead.seek(6'000'000);
  rig.lead.follow(2'000'000, -8'000'000);
  CHECK(rig.starts().empty());
  CHECK(rig.lead.sent() == 0);
}

// The requests that follow a seek at once, with a negative delay, do not move the placement of its preroll
// forward to the keyframe of the frame requested: the line started before the keyframe still arrives.
TEST_CASE("Subtitles ahead: a negative delay does not cancel the seek's preroll", "[app][subs]") {
  Rig rig;
  rig.lead.select(kSubtitles);
  rig.lead.follow(0, -2'000'000);  // the delay known before the seek
  rig.lead.seek(6'000'000);
  for (std::int64_t pts = 6'040'000; pts <= 7'200'000; pts += 40'000) {
    rig.lead.follow(pts, -2'000'000);
    std::this_thread::sleep_for(1ms);
  }
  const std::vector<std::int64_t> starts = rig.starts();
  CHECK(has(starts, 1'000'000));  // before the 4 s keyframe, still on screen at 6 s
  CHECK(has(starts, 9'000'000));  // read ahead for the delay
}

// A track change waits for the seek that follows it (Pipeline::select_subtitles), then reads the new one
// again.
TEST_CASE("Subtitles ahead: the track chosen after a seek is re-read at the next seek", "[app][subs]") {
  Rig rig;
  rig.lead.seek(6'000'000);
  CHECK(rig.starts().empty());
  rig.lead.select(kSubtitles);
  rig.lead.seek(6'000'000);
  CHECK(has(rig.starts(), 1'000'000));
}

// Credits started 55 s before the target, beyond the 10 s preroll, are read again second.
TEST_CASE("Subtitles ahead: a seek also re-reads the line started well before the preroll", "[app][subs]") {
  Rig rig(long_clip());
  rig.lead.select(kSubtitles);
  rig.lead.seek(60'000'000);
  const std::vector<std::int64_t> starts = rig.starts();
  CHECK(has(starts, 5'000'000));  // 55 s before the target, still on screen
  CHECK(has(starts, 20'000'000));
}

// A range already read is not read again: a second seek very close sends nothing more.
TEST_CASE("Subtitles ahead: a range already re-read is not re-read at the neighbouring seek", "[app][subs]") {
  Rig rig(long_clip());
  rig.lead.select(kSubtitles);
  rig.lead.seek(60'000'000);
  REQUIRE_FALSE(rig.starts().empty());
  const std::uint64_t first = rig.lead.sent();
  rig.lead.seek(62'000'000);
  const std::vector<std::int64_t> again = rig.starts();
  CHECK(rig.lead.sent() - first == again.size());
  CHECK_FALSE(has(again, 5'000'000));  // already sent
}

// Without a line before the target, reading stops in the video beyond what is wanted: the demuxer no longer
// walks the whole file up to the next subtitle packet.
TEST_CASE("Subtitles ahead: playback does not wait for the next subtitle packet", "[app][subs]") {
  Rig rig(long_clip());
  rig.lead.select(kSubtitles);
  rig.lead.seek(40'000'000);  // the next line is at 80 s
  const auto deadline = std::chrono::steady_clock::now() + 10s;
  while (!rig.lead.idle() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
  REQUIRE(rig.lead.idle());
  std::vector<std::int64_t> starts;
  while (auto message = rig.inbox->try_pop()) {
    if (const auto* packet = std::get_if<subs::TrackPacket>(&*message))
      starts.push_back(packet->packet.start_us);
  }
  CHECK(has(starts, 5'000'000));
  CHECK(has(starts, 20'000'000));
  CHECK_FALSE(has(starts, 80'000'000));  // read before: the file interleaves the tracks by timestamp
}

TEST_CASE("Subtitles ahead: the next line is looked for in the file, and nothing after it", "[app][subs]") {
  SECTION("nothing read yet") {
    Rig rig;
    rig.lead.select(kSubtitles);
    rig.lead.find_next_line(2'000'000, 0);
    const std::vector<std::int64_t> starts = rig.starts();
    CHECK(has(starts, 6'500'000));
    CHECK_FALSE(has(starts, 9'000'000));
  }
  SECTION("a delay shows the lines of another instant") {
    Rig rig;
    rig.lead.select(kSubtitles);
    rig.lead.find_next_line(8'000'000, 2'000'000);  // the track's 6 s
    const std::vector<std::int64_t> starts = rig.starts();
    CHECK(has(starts, 6'500'000));
    CHECK_FALSE(has(starts, 9'000'000));
  }
  SECTION("after a jump, across a long silence") {
    Rig rig(long_clip());
    rig.lead.select(kSubtitles);
    rig.lead.seek(40'000'000);
    REQUIRE_FALSE(has(rig.starts(), 80'000'000));
    rig.lead.find_next_line(41'000'000, 0);
    CHECK(has(rig.starts(), 80'000'000));
  }
  SECTION("during the reading of the older range, which resumes afterwards") {
    Rig rig(long_clip());
    rig.lead.select(kSubtitles);
    rig.lead.seek(40'000'000);
    rig.lead.find_next_line(41'000'000, 0);
    const std::vector<std::int64_t> starts = rig.starts();
    CHECK(has(starts, 5'000'000));
    CHECK(has(starts, 80'000'000));
  }
  SECTION("an external file holds all its lines") {
    Rig rig;
    rig.lead.select(std::nullopt);
    rig.lead.find_next_line(2'000'000, 0);
    CHECK(rig.starts().empty());
  }
}

}  // namespace kirari::app::play
