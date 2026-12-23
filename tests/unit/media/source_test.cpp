#include "media/source.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavcodec/packet.h>
#include <libavutil/error.h>
}

#include "../../support/eventually.h"
#include "clips.h"
#include "packet_queue.h"
#include "source_harness.h"

using namespace kirari::media;
using namespace kirari::media::test;
using kirari::Command;
using kirari::Credit;
using kirari::DecodedFrame;
using kirari::Flush;
using kirari::kNoPts;
using kirari::RefusalCode;
using kirari::test::eventually;
namespace cmd = kirari::cmd;

namespace {

// threads 0: automatic, up to kAutoDecoderThreads depending on the machine.
SourceMedia open_media(const std::filesystem::path& path, int threads = 0) {
  auto demuxer = Demuxer::open(path);
  REQUIRE(demuxer.has_value());
  auto media =
      open_source(std::move(*demuxer), 0, DecoderOptions{.attempts = {HwApi::Software}, .threads = threads});
  REQUIRE(media.has_value());
  return std::move(*media);
}

// A running source with its test consumers.
struct Running {
  SourceInbox inbox{kSourceInboxBounds};
  TestSink sink;
  TestListener listener;
  std::unique_ptr<SourceThread> thread;

  Running(const ClipSpec& spec, std::size_t capacity, int refuse_first = 0,
          std::vector<PacketRoute> routes = {}, int threads = 0,
          std::size_t reserve_bytes = kDefaultReserveBytes)
      : Running(require_clip(spec), capacity, refuse_first, std::move(routes), threads, reserve_bytes) {}

  Running(const std::filesystem::path& path, std::size_t capacity, int refuse_first = 0,
          std::vector<PacketRoute> routes = {}, int threads = 0,
          std::size_t reserve_bytes = kDefaultReserveBytes, ReadFault fault = {},
          const std::function<void(SourceInbox&)>& before = {})
      : sink(capacity, refuse_first) {
    // Messages already in the mailbox when the thread starts: processed before the first held image.
    if (before) before(inbox);
    SourceMedia media = open_media(path, threads);
    media.demuxer.fail_reads(fault);
    auto started = SourceThread::start(std::move(media),
                                       {.frames = &sink,
                                        .listener = &listener,
                                        .packets = std::move(routes),
                                        .reserve_bytes = reserve_bytes},
                                       inbox);
    REQUIRE(started.has_value());
    thread = std::move(*started);
  }

  DecodedFrame pop() {
    auto frame = sink.pop(inbox);
    REQUIRE(frame.has_value());
    return std::move(*frame);
  }

  // First image of the wanted epoch; images from a past epoch are dropped as gpu would.
  DecodedFrame pop_epoch(std::uint32_t epoch) {
    while (true) {
      DecodedFrame frame = pop();
      if (frame.epoch == epoch) return frame;
      REQUIRE(frame.epoch < epoch);
    }
  }
};

// Clip of 100 images (4 s), one keyframe every 10, long enough for damage in the middle to leave readable
// images on both sides.
ClipSpec long_clip() {
  ClipSpec spec = seek_clip();
  spec.name = "long.mkv";
  spec.frames = 100;
  spec.subtitles.clear();
  return spec;
}

// Copy of the clip, truncated to `keep` of its size, or damaged by 0xA5 bytes between `from` and `to`.
std::filesystem::path damaged_copy(const std::string& name, double keep, double from = 0.0, double to = 0.0) {
  const std::filesystem::path clean = require_clip(long_clip());
  const std::filesystem::path damaged = clean.parent_path() / name;
  std::filesystem::copy_file(clean, damaged, std::filesystem::copy_options::overwrite_existing);
  const auto size = std::filesystem::file_size(damaged);
  if (to > from) {
    std::fstream file(damaged, std::ios::in | std::ios::out | std::ios::binary);
    const auto begin = static_cast<std::streamoff>(static_cast<double>(size) * from);
    const auto end = static_cast<std::streamoff>(static_cast<double>(size) * to);
    file.seekp(begin);
    const std::string garbage(static_cast<std::size_t>(end - begin), '\xA5');
    file.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
  }
  std::filesystem::resize_file(damaged, static_cast<std::uintmax_t>(static_cast<double>(size) * keep));
  return damaged;
}

// All images delivered until the end of stream.
std::vector<std::int64_t> play_to_end(Running& source) {
  std::vector<std::int64_t> pts;
  while (auto frame = source.sink.pop(source.inbox, 2s)) pts.push_back(frame->pts_us);
  return pts;
}

// The first `count` images, each waited for up to kTimeout: a pause of the source (a retry after an error) on
// a loaded machine does not cut reading like play_to_end's short delay.
std::vector<std::int64_t> play_count(Running& source, std::size_t count) {
  std::vector<std::int64_t> pts;
  while (pts.size() < count) {
    auto frame = source.sink.pop(source.inbox);
    if (!frame) break;
    pts.push_back(frame->pts_us);
  }
  return pts;
}

int luma_frame(const DecodedFrame& frame) {
  const auto plane = frame.data->host_plane(0);
  return frame_of_flat_luma(static_cast<int>(plane[20 * frame.data->host_stride(0) + 30]));
}

}  // namespace

TEST_CASE("SourceThread: all frames, in order, increasing identities", "[media][source]") {
  Running source(full_clip(), 2);
  std::uint32_t previous_id = 0;
  for (int n = 0; n < 30; ++n) {
    const DecodedFrame frame = source.pop();
    CHECK(frame.pts_us == n * kFrameUs);
    CHECK(frame.epoch == 0);
    CHECK(frame.id.value > previous_id);
    previous_id = frame.id.value;
  }
  CHECK(source.listener.wait_end(0));
  CHECK_FALSE(source.sink.pop(source.inbox, 50ms).has_value());
  CHECK(source.listener.failure_count() == 0);
}

TEST_CASE("SourceThread: a refusing sink makes it wait for a Credit, without a busy loop",
          "[media][source]") {
  Running source(full_clip(), 8, 3);
  REQUIRE(source.sink.wait_refusals(1));
  std::this_thread::sleep_for(50ms);
  CHECK(source.sink.attempts() == 1);  // no retry without a Credit
  CHECK(source.sink.queued() == 0);

  for (int refusal = 2; refusal <= 3; ++refusal) {
    REQUIRE(source.inbox.try_push(Credit{}));
    REQUIRE(source.sink.wait_refusals(refusal));
  }
  REQUIRE(source.inbox.try_push(Credit{}));  // the fourth attempt passes
  for (int n = 0; n < 30; ++n) CHECK(source.pop().pts_us == n * kFrameUs);
  CHECK(source.listener.wait_end(0));
}

TEST_CASE("SourceThread: a frame nobody takes is told, until it leaves", "[media][source]") {
  Running source(full_clip(), 2);
  REQUIRE(source.listener.wait_held_back());
  CHECK(source.sink.queued() == 2);
  for (int n = 0; n < 30; ++n) CHECK(source.pop().pts_us == n * kFrameUs);
  CHECK(source.listener.wait_end(0));
  CHECK_FALSE(source.listener.is_held_back());
}

TEST_CASE("SourceThread: with audio packets still to deliver, the source is not said held back",
          "[media][source]") {
  auto audio = PacketQueue::create({.max_duration_us = 20'000}, [] {});  // full at the first packet
  REQUIRE(audio.has_value());
  Running source(full_clip(), 2, 0, {{.track = 1, .sink = audio->get()}});
  REQUIRE(source.sink.wait_refusals(1));
  std::this_thread::sleep_for(50ms);
  CHECK_FALSE(source.listener.is_held_back());
}

// An audio sink the picture follows, as the player's: the last instant it received, per epoch.
struct FollowedSink final : PacketSink {
  mutable std::mutex mutex;
  bool followed = true;
  std::vector<std::pair<std::uint32_t, std::int64_t>> got;  // epoch, pts
  bool try_push(Packet&& packet) override {
    const std::scoped_lock lock(mutex);
    got.emplace_back(packet.epoch, packet.pts_us);
    return true;
  }
  bool lacks(std::uint32_t epoch, std::int64_t pts_us) const override {
    const std::scoped_lock lock(mutex);
    if (!followed) return false;
    return got.empty() || got.back().first != epoch || got.back().second < pts_us;
  }
  bool reaches(std::int64_t pts_us) const { return !lacks(0, pts_us); }
  std::size_t count() const {
    const std::scoped_lock lock(mutex);
    return got.size();
  }
};

ClipSpec audio_hole_clip(const std::string& name, std::int64_t from_ms, std::int64_t to_ms, int frames) {
  return {.name = name,
          .codec = VideoCodec::Mpeg4,
          .frames = frames,
          .audio_hole_ms = {from_ms, to_ms},
          .audio = {{.language = "jpn", .is_default = true}}};
}

TEST_CASE("SourceThread: the sound past a hole is read while no frame leaves", "[media][source]") {
  FollowedSink audio;
  Running source(audio_hole_clip("source-audio-hole.mkv", 200, 1'600, 75), 2, 0,
                 {{.track = 1, .sink = &audio}});
  std::vector<std::int64_t> expected(75);
  for (std::size_t n = 0; n < expected.size(); ++n) expected[n] = static_cast<std::int64_t>(n) * 40'000;
  // At 200 ms, then nobody takes the frames.
  std::vector<std::int64_t> shown = play_count(source, 6);
  CHECK(eventually([&] { return audio.reaches(1'600'000); }));
  // What was read ahead is decoded afterwards: nothing lost, nothing twice.
  std::ranges::copy(play_count(source, 69), std::back_inserter(shown));
  CHECK(shown == expected);
  CHECK(source.listener.wait_end(0));
  CHECK(source.listener.failure_count() == 0);
  CHECK(audio.count() == 80);  // 3 s in packets of 20 ms, less the hole
}

TEST_CASE("SourceThread: a sound that does not come back is not looked for up to the end of the file",
          "[media][source]") {
  FollowedSink audio;
  FollowedSink subs;
  subs.followed = false;
  ClipSpec spec = audio_hole_clip("source-audio-ends.mkv", 200, 400'000, 1'000);
  spec.subtitles = {{.language = "fre",
                     .events = {{.start_ms = 1'000, .duration_ms = 500, .text = "Near"},
                                {.start_ms = 30'000, .duration_ms = 500, .text = "Far"}}}};
  spec.interleave_subtitles = true;
  Running source(spec, 2, 0, {{.track = 1, .sink = &audio}, {.track = 2, .sink = &subs}});
  CHECK(play_count(source, 6).back() == 200'000);
  // It stops looking, and says so.
  CHECK(eventually([&] { return subs.count() == 1 && source.listener.is_held_back(); }));
  std::this_thread::sleep_for(50ms);
  CHECK(subs.count() == 1);
  SECTION("played to the end") {
    CHECK(play_count(source, 994).back() == 999 * 40'000);
    CHECK(source.listener.wait_end(0));
  }
  SECTION("a seek forgets what was read ahead") {
    REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
    REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 80'000, .exact = true}}));
    std::vector<std::int64_t> pts;
    while (pts.size() < 5) {
      const DecodedFrame frame = source.pop();
      if (frame.epoch == 1) pts.push_back(frame.pts_us);
    }
    CHECK(pts == std::vector<std::int64_t>{80'000, 120'000, 160'000, 200'000, 240'000});
  }
  CHECK(source.listener.failure_count() == 0);
}

TEST_CASE("SourceThread: Flush then exact seek deliver the frame visible at the target", "[media][source]") {
  Running source(seek_clip(), 2);
  std::uint32_t last_id = 0;
  for (int n = 0; n < 3; ++n) last_id = source.pop().id.value;

  // In the middle of image 17: keyframes at 0, 10, 20, so 7 images decoded then dropped.
  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 17 * kFrameUs + 15'000, .exact = true}}));
  const DecodedFrame first = source.pop_epoch(1);
  CHECK(first.pts_us == 17 * kFrameUs);
  CHECK(luma_frame(first) == 17);
  CHECK(first.id.value > last_id);
  for (int n = 18; n < 30; ++n) {
    const DecodedFrame frame = source.pop();
    CHECK(frame.epoch == 1);
    CHECK(frame.pts_us == n * kFrameUs);
    CHECK(luma_frame(frame) == n);
  }
  CHECK(source.listener.wait_end(1));

  // After the end, a new seek restarts playback.
  REQUIRE(source.inbox.try_push(Flush{.epoch = 2}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 3 * kFrameUs, .exact = true}}));
  const DecodedFrame again = source.pop_epoch(2);
  CHECK(again.pts_us == 3 * kFrameUs);
  CHECK(luma_frame(again) == 3);
}

// The chain opened to resume further on is sized for the target: a frame from the start of the file, at
// another size, would refuse it.
TEST_CASE("SourceThread: from_seek, nothing leaves before the first Seek", "[media][source]") {
  SourceInbox inbox{kSourceInboxBounds};
  TestSink sink(4);
  TestListener listener;
  auto thread = SourceThread::start(open_media(require_clip(seek_clip())),
                                    {.frames = &sink, .listener = &listener, .from_seek = true}, inbox);
  REQUIRE(thread.has_value());
  std::this_thread::sleep_for(100ms);
  CHECK(sink.attempts() == 0);
  REQUIRE(inbox.try_push(Flush{.epoch = 1}));
  REQUIRE(inbox.try_push(Command{cmd::Seek{.target_us = 400'000, .exact = true}}));
  const auto frame = sink.pop(inbox);
  REQUIRE(frame.has_value());
  CHECK(frame->epoch == 1);
  CHECK(frame->pts_us == 400'000);
}

// A capture whose size changes and whose timestamps start over: the first frame of the second part says where
// it is in the file, and reading resumes there.
TEST_CASE("SourceThread: a keyframe gives its place in the file, a source resumes there", "[media][source]") {
  const auto part = [](std::string name, int width, int height) {
    return ClipSpec{.name = std::move(name),
                    .container = "mpegts",
                    .codec = VideoCodec::Mpeg4,
                    .width = width,
                    .height = height,
                    .frames = 20};
  };
  const ClipSpec first = part("source-part-1.ts", 64, 48);
  const auto joined = join_clips("source-starts-over.ts", first, part("source-part-2.ts", 128, 96));
  REQUIRE(joined.has_value());
  Running source(*joined, 4);
  std::vector<DecodedFrame> frames;
  for (int i = 0; i < 40; ++i) frames.push_back(source.pop());
  CHECK(frames[0].file_pos >= 0);
  CHECK(frames[1].file_pos == -1);  // not a keyframe
  const auto resized = std::ranges::find(frames, 128, &DecodedFrame::width);
  REQUIRE(resized - frames.begin() == 20);
  CHECK(resized->pts_us == frames[0].pts_us);
  CHECK(resized->file_pos >= static_cast<std::int64_t>(std::filesystem::file_size(require_clip(first))));

  auto demuxer = Demuxer::open(*joined);
  REQUIRE(demuxer.has_value());
  REQUIRE(demuxer->seek_byte(resized->file_pos).has_value());
  auto packet = demuxer->read();
  REQUIRE(packet.has_value());
  REQUIRE(packet->has_value());
  CHECK((*packet)->keyframe);
  CHECK((*packet)->av->pos == resized->file_pos);
}

TEST_CASE("SourceThread: a part of the file with an earlier origin keeps its sound", "[media][source]") {
  // The second part's timestamps start two seconds before the file's origin, which the first one sets.
  const auto part = [](std::string name, int delay) {
    return ClipSpec{.name = std::move(name),
                    .container = "mpegts",
                    .m2ts = true,
                    .codec = VideoCodec::Mpeg2,
                    .frames = 20,
                    .video_delay = delay,
                    .audio_start_ms = delay * 40,
                    .audio = {{.encoder = "truehd"}}};
  };
  const ClipSpec first = part("source-origin-1.m2ts", 50);
  const auto joined = join_clips("source-origins.m2ts", first, part("source-origin-2.m2ts", 0));
  REQUIRE(joined.has_value());
  SourceMedia media = open_media(*joined);
  REQUIRE(media.demuxer.seek_byte(static_cast<std::int64_t>(std::filesystem::file_size(require_clip(first))))
              .has_value());

  SourceInbox inbox{kSourceInboxBounds};
  TestSink sink(64);
  TestListener listener;
  auto audio = PacketQueue::create({}, [] {});
  REQUIRE(audio.has_value());
  auto thread = SourceThread::start(std::move(media),
                                    {.frames = &sink,
                                     .listener = &listener,
                                     .packets = {{.track = 1, .sink = audio->get()}},
                                     .mid_file = true},
                                    inbox);
  REQUIRE(thread.has_value());
  REQUIRE(listener.wait_end(0));
  const auto sound = (*audio)->try_pop();
  REQUIRE(sound.has_value());
  CHECK(sound->pts_us < -1'900'000);
  CHECK_FALSE(sound->discard_before_us.has_value());
}

// The parts of a recording put end to end, in transport streams.
ClipSpec recording(std::string name, int from_ms, int frames, bool sound = true) {
  ClipSpec spec{.name = std::move(name),
                .container = "mpegts",
                .codec = VideoCodec::Mpeg4,
                .frames = frames,
                .video_delay = from_ms / 40,
                .audio_start_ms = from_ms};
  if (sound) spec.audio = {{.encoder = "aac"}};
  return spec;
}

// A source that nothing holds back, with its sound.
struct Recording {
  SourceInbox inbox{kSourceInboxBounds};
  TestSink sink{1'000};
  TestListener listener;
  FollowedSink audio;
  std::unique_ptr<SourceThread> thread;

  explicit Recording(const std::filesystem::path& path, bool restarts = true) {
    audio.followed = false;
    auto started = SourceThread::start(open_media(path),
                                       {.frames = &sink,
                                        .listener = &listener,
                                        .packets = {{.track = 1, .sink = &audio}},
                                        .restarts = restarts},
                                       inbox);
    REQUIRE(started.has_value());
    thread = std::move(*started);
  }
  // The dates of an epoch, to its end of stream.
  std::vector<std::int64_t> pictures(std::uint32_t epoch) {
    REQUIRE(listener.wait_end(epoch));
    std::vector<std::int64_t> pts;
    while (sink.queued() > 0) {
      const auto frame = sink.pop(inbox);
      REQUIRE(frame.has_value());
      if (frame->epoch == epoch) pts.push_back(frame->pts_us);
    }
    return pts;
  }
  std::vector<std::int64_t> sound(std::uint32_t epoch) const {
    const std::scoped_lock lock(audio.mutex);
    std::vector<std::int64_t> pts;
    for (const auto& [of, at_us] : audio.got) {
      if (of == epoch) pts.push_back(at_us);
    }
    return pts;
  }
};

TEST_CASE("SourceThread: the stream stops where the timestamps start over, and goes on after a ReadOn",
          "[media][source]") {
  const auto joined = join_clips("source-splice.ts", recording("source-splice-1.ts", 0, 50),
                                 recording("source-splice-2.ts", 0, 60));
  REQUIRE(joined.has_value());
  Recording whole(*joined, false);
  const std::vector<std::int64_t> all_pictures = whole.pictures(0);
  const std::vector<std::int64_t> all_sound = whole.sound(0);
  REQUIRE(all_pictures.size() == 110);
  CHECK(whole.listener.read().restarts_us == kNoPts);

  Recording source(*joined);
  const std::vector<std::int64_t> first = source.pictures(0);
  const std::vector<std::int64_t> first_sound = source.sound(0);
  CHECK(first == std::vector(all_pictures.begin(), all_pictures.begin() + 50));
  CHECK(std::ranges::is_sorted(first_sound));
  CHECK(source.listener.read().played_us >= 2'000'000);
  CHECK(source.listener.read().played_us < 2'100'000);
  CHECK(source.listener.read().restarts_us == std::min(all_sound.front(), all_pictures.front()));

  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  SECTION("read on") {
    REQUIRE(source.inbox.try_push(ReadOn{}));
    CHECK(source.pictures(1) == std::vector(all_pictures.begin() + 50, all_pictures.end()));
    // Nothing lost, nothing twice, each side with its own.
    std::vector<std::int64_t> heard = first_sound;
    std::ranges::copy(source.sound(1), std::back_inserter(heard));
    CHECK(heard == all_sound);
    CHECK(std::ranges::is_sorted(source.sound(1)));
    CHECK(source.listener.read().restarts_us == kNoPts);
    CHECK(source.listener.read().played_us >= 2'400'000);
  }
  SECTION("a seek instead") {
    REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = first[10], .exact = true}}));
    CHECK(source.pictures(1) == std::vector(first.begin() + 10, first.end()));
    CHECK(source.listener.read().restarts_us != kNoPts);
  }
  CHECK(source.listener.failure_count() == 0);
}

TEST_CASE("SourceThread: a picture that goes back alone leaves in the order of the file", "[media][source]") {
  const std::filesystem::path path = std::filesystem::path(KIRARI_MEDIA_CLIP_DIR) / "source-stray.ts";
  {
    std::ofstream out(path, std::ios::binary);
    for (const ClipSpec& part :
         {recording("source-stray-1.ts", 0, 50), recording("source-stray-2.ts", 0, 5, false),
          recording("source-stray-3.ts", 2'200, 50)})
      out << std::ifstream(require_clip(part), std::ios::binary).rdbuf();
  }
  Recording plain(path, false);
  Recording source(path);
  const std::vector<std::int64_t> pictures = source.pictures(0);
  CHECK(pictures == plain.pictures(0));
  CHECK_FALSE(std::ranges::is_sorted(pictures));
  CHECK(source.sound(0) == plain.sound(0));
  CHECK(source.listener.read().restarts_us == kNoPts);
}

TEST_CASE("SourceThread: a keyframe that repeats a field keeps its place in the file", "[media][source]") {
  std::vector<kirari::media::test::CodedPicture> pictures;
  for (int i = 0; i < 24; ++i)
    pictures.push_back(
        {.top = i, .bottom = i, .progressive = true, .top_first = i % 4 < 2, .repeat_first = i % 2 == 0});
  // Decoded as the container announces it: the pictures were not looked at (settle_fields).
  Running source(require_clip({.name = "source-soft-telecine.vob",
                               .container = "vob",
                               .codec = VideoCodec::Mpeg2,
                               .width = 320,
                               .height = 96,
                               .frame_rate = {30'000, 1'001},
                               .gop = 12,
                               .pictures = pictures}),
                 4);
  std::vector<DecodedFrame> frames;
  for (int i = 0; i < 24; ++i) frames.push_back(source.pop());
  CHECK(frames[0].file_pos >= 0);
  CHECK(frames[1].file_pos == -1);
  CHECK(frames[12].file_pos > frames[0].file_pos);
}

TEST_CASE("SourceThread: fast seek to the nearest keyframe, without rejection", "[media][source]") {
  Running source(seek_clip(), 2);
  source.pop();
  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 18 * kFrameUs, .exact = false}}));
  const DecodedFrame frame = source.pop_epoch(1);
  CHECK(frame.pts_us == 20 * kFrameUs);
  CHECK(luma_frame(frame) == 20);
}

TEST_CASE("SourceThread: audio and subtitle packets delivered per track", "[media][source]") {
  SourceInbox* inbox = nullptr;
  auto credit = [&inbox] { std::ignore = inbox->try_push(Credit{}); };
  auto audio = PacketQueue::create({.max_duration_us = 80'000}, credit);  // 4 packets of 20 ms
  auto subs = PacketQueue::create({.max_duration_us = std::nullopt}, credit);
  REQUIRE(audio.has_value());
  REQUIRE(subs.has_value());
  Running source(seek_clip(), 4, 0, {{.track = 1, .sink = audio->get()}, {.track = 2, .sink = subs->get()}});
  inbox = &source.inbox;  // before any try_pop: no Credit could have been returned yet

  std::vector<Packet> audio_packets;
  std::vector<Packet> sub_packets;
  int frames = 0;
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while ((frames < 30 || audio_packets.size() < 60) && std::chrono::steady_clock::now() < deadline) {
    if (auto frame = source.sink.pop(source.inbox, 1ms)) ++frames;
    while (auto packet = (*audio)->try_pop()) audio_packets.push_back(std::move(*packet));
    while (auto packet = (*subs)->try_pop()) sub_packets.push_back(std::move(*packet));
  }
  CHECK(frames == 30);
  REQUIRE(audio_packets.size() == 60);
  for (std::size_t k = 0; k < audio_packets.size(); ++k) {
    CHECK(audio_packets[k].track == 1);
    CHECK(audio_packets[k].pts_us == static_cast<std::int64_t>(k) * 20'000);
    CHECK(audio_packets[k].epoch == 0);
    CHECK(audio_packets[k].av != nullptr);
  }
  REQUIRE(sub_packets.size() == 3);
  const auto text = [](const Packet& p) {
    return std::string_view(reinterpret_cast<const char*>(p.data().data()), p.data().size());
  };
  CHECK(text(sub_packets[0]).ends_with(",One"));
  CHECK(text(sub_packets[1]).ends_with(",Two"));
  CHECK(sub_packets[2].pts_us == 900'000);
  CHECK(sub_packets[2].duration_us == 200'000);
}

// The end of stream is only reported once the reserve of side packets is delivered; reported earlier, the
// source goes idle and the audio of the end of the file stays in its reserve.
TEST_CASE("SourceThread: the end of the stream waits until the reserve's audio is delivered",
          "[media][source]") {
  SourceInbox* inbox = nullptr;
  auto credit = [&inbox] { std::ignore = inbox->try_push(Credit{}); };
  auto audio = PacketQueue::create({.max_duration_us = 80'000}, credit);  // 4 packets of 20 ms
  REQUIRE(audio.has_value());
  Running source(seek_clip(), 4, 0, {{.track = 1, .sink = audio->get()}});
  inbox = &source.inbox;
  // The whole video, without removing audio: the audio queue is full, the rest waits in the reserve.
  int frames = 0;
  while (frames < 30 && source.sink.pop(source.inbox)) ++frames;
  REQUIRE(frames == 30);
  std::this_thread::sleep_for(200ms);
  CHECK_FALSE(source.listener.ended(0));
  std::vector<Packet> audio_packets;
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (audio_packets.size() < 60 && std::chrono::steady_clock::now() < deadline) {
    while (auto packet = (*audio)->try_pop()) audio_packets.push_back(std::move(*packet));
    std::this_thread::sleep_for(1ms);
  }
  CHECK(audio_packets.size() == 60);
  CHECK(source.listener.wait_end(0));
}

// Regression test of an old deadlock: 16 frame threads hold the first image until the 16th video packet, and
// 30 audio packets precede it in the file. Without the priming reserve, the source waited on the full audio
// queue (8 packets) for a Credit the consumer only returns after the first image: 10 s then failure, on any
// machine since the thread count is explicit.
TEST_CASE("SourceThread: the first frame passes without the audio being drained, even at 16 threads",
          "[media][source]") {
  SourceInbox* inbox = nullptr;
  auto credit = [&inbox] { std::ignore = inbox->try_push(Credit{}); };
  auto audio = PacketQueue::create({.max_duration_us = 160'000}, credit);  // 8 paquets
  auto subs = PacketQueue::create({.max_duration_us = std::nullopt}, credit);
  REQUIRE(audio.has_value());
  REQUIRE(subs.has_value());
  Running source(seek_clip(), 4, 0, {{.track = 1, .sink = audio->get()}, {.track = 2, .sink = subs->get()}},
                 16);
  inbox = &source.inbox;

  CHECK(source.pop().pts_us == 0);  // audio is not removed
  CHECK((*audio)->size() == 8);
  // Once primed, the full audio queue no longer holds the video back as long as gpu takes its images and the
  // reserve stays under half its cap: a badly interleaved file does not starve the video.
  CHECK(source.sink.pop(source.inbox, 200ms).has_value());
  CHECK((*audio)->size() == 8);

  std::vector<Packet> audio_packets;
  int frames = 2;
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while ((frames < 30 || audio_packets.size() < 60) && std::chrono::steady_clock::now() < deadline) {
    if (auto frame = source.sink.pop(source.inbox, 1ms)) ++frames;
    while (auto packet = (*audio)->try_pop()) audio_packets.push_back(std::move(*packet));
    while ((*subs)->try_pop()) {
    }
  }
  CHECK(frames == 30);
  REQUIRE(audio_packets.size() == 60);
  for (std::size_t k = 0; k < audio_packets.size(); ++k) {
    CHECK(audio_packets[k].pts_us == static_cast<std::int64_t>(k) * 20'000);  // the reserve keeps the order
    CHECK(audio_packets[k].epoch == 0);
  }
  CHECK(source.listener.wait_end(0));
  CHECK(source.listener.failure_count() == 0);
}

TEST_CASE("SourceThread: a full priming reserve is a PacketBacklog refusal, not a wait", "[media][source]") {
  // 64 KiB: 16 PCM packets of 20 ms (3840 bytes + kPacketOverhead). Before the first image at 16 threads, 30
  // audio packets arrive: 8 in the queue, 22 for the reserve.
  auto audio = PacketQueue::create({.max_duration_us = 160'000}, [] {});
  REQUIRE(audio.has_value());
  Running source(seek_clip(), 4, 0, {{.track = 1, .sink = audio->get()}}, 16, kMinReserveBytes);
  const auto failure = source.listener.wait_failure();
  REQUIRE(failure.has_value());
  CHECK(failure->code == RefusalCode::PacketBacklog);
  CHECK(failure->detail.find("track 1") != std::string::npos);
  CHECK_FALSE(source.sink.pop(source.inbox, 50ms).has_value());
}

TEST_CASE("SourceThread: a Flush that does not increase the epoch is refused, playback continues",
          "[media][source]") {
  Running source(full_clip(), 2);
  CHECK(source.pop().pts_us == 0);
  REQUIRE(source.inbox.try_push(Flush{.epoch = 0}));
  const auto failure = source.listener.wait_failure();
  REQUIRE(failure.has_value());
  CHECK(failure->code == RefusalCode::FieldOutOfRange);
  std::int64_t last = 0;
  for (int n = 1; n < 30; ++n) last = source.pop().pts_us;  // nothing lost: the epoch has not changed
  CHECK(last == 29 * kFrameUs);
}

TEST_CASE("SourceThread: a seek outside the file is refused, the position is kept", "[media][source]") {
  Running source(full_clip(), 2);
  CHECK(source.pop().pts_us == 0);
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 60'000'000}}));
  const auto failure = source.listener.wait_failure();
  REQUIRE(failure.has_value());
  CHECK(failure->code == RefusalCode::SeekFailed);
  for (int n = 1; n < 30; ++n) CHECK(source.pop().pts_us == n * kFrameUs);
}

TEST_CASE("SourceThread: Quit stops the loop", "[media][source]") {
  Running source(full_clip(), 1);
  REQUIRE(source.sink.wait_refusals(1));  // one image delivered, the next one waits
  REQUIRE(source.inbox.try_push(Command{cmd::Quit{}}));
  std::this_thread::sleep_for(50ms);
  const int attempts = source.sink.attempts();
  CHECK(source.sink.pop(source.inbox, 50ms).has_value());  // returns a Credit
  std::this_thread::sleep_for(50ms);
  CHECK(source.sink.attempts() == attempts);
}

TEST_CASE("SourceThread: incomplete or wrong links are refused", "[media][source]") {
  SourceInbox inbox(kSourceInboxBounds);
  TestSink sink(2);
  TestListener listener;
  auto queue = PacketQueue::create({}, [] {});
  REQUIRE(queue.has_value());
  const auto refusal = [&](SourceLinks links) {
    auto started = SourceThread::start(open_media(require_clip(full_clip())), std::move(links), inbox);
    REQUIRE_FALSE(started);
    return started.error().code;
  };
  CHECK(refusal({.frames = nullptr, .listener = &listener}) == RefusalCode::FieldMissing);
  CHECK(refusal({.frames = &sink, .listener = nullptr}) == RefusalCode::FieldMissing);
  CHECK(refusal({.frames = &sink, .listener = &listener, .packets = {{.track = 0, .sink = queue->get()}}}) ==
        RefusalCode::TrackUnavailable);  // video is not routed as packets
  CHECK(refusal({.frames = &sink, .listener = &listener, .packets = {{.track = 5, .sink = queue->get()}}}) ==
        RefusalCode::TrackUnavailable);  // an attachment has no packets
  CHECK(refusal({.frames = &sink, .listener = &listener, .packets = {{.track = 1, .sink = nullptr}}}) ==
        RefusalCode::TrackUnavailable);
  CHECK(refusal({.frames = &sink,
                 .listener = &listener,
                 .packets = {{.track = 1, .sink = queue->get()}, {.track = 1, .sink = queue->get()}}}) ==
        RefusalCode::TrackUnavailable);
  CHECK(refusal({.frames = &sink, .listener = &listener, .reserve_bytes = kMinReserveBytes - 1}) ==
        RefusalCode::FieldOutOfRange);
  CHECK(refusal({.frames = &sink, .listener = &listener, .reserve_bytes = kMaxReserveBytes + 1}) ==
        RefusalCode::FieldOutOfRange);
  auto not_video = open_source(*Demuxer::open(require_clip(full_clip())), 1, {.attempts = {HwApi::Software}});
  REQUIRE_FALSE(not_video);
  CHECK(not_video.error().code == RefusalCode::TrackUnavailable);
}

TEST_CASE("SourceThread: an MKV truncated at 50% plays up to its readable end, then end of stream",
          "[media][source]") {
  Running source(damaged_copy("truncated.mkv", 0.5), 4);
  const std::vector<std::int64_t> pts = play_to_end(source);
  CHECK(source.listener.wait_end(0));
  REQUIRE(pts.size() >= 40);  // about half of the 100 images
  CHECK(pts.size() < 100);
  for (std::size_t n = 0; n < pts.size(); ++n) CHECK(pts[n] == static_cast<std::int64_t>(n) * kFrameUs);
  for (const auto& failure : source.listener.failures()) CHECK(failure.recoverable);
  // The end of stream says where the file stops: with its last image, half way to the announced duration.
  CHECK(source.listener.read().played_us >= pts.back() + kFrameUs);
  CHECK(source.listener.read().played_us < 80 * kFrameUs);
}

TEST_CASE("What was read ends with its last packet, whatever is laid over the whole video",
          "[media][source]") {
  ReadExtent read;
  read.add(TrackKind::Video, kirari::kNoPts, 40'000);
  CHECK(read.played_us == kirari::kNoPts);
  CHECK(read.all_us == kirari::kNoPts);
  read.add(TrackKind::Subtitle, 0, 1'400'000'000);  // a watermark over the episode
  read.add(TrackKind::Video, 20'040'000, 40'000);
  read.add(TrackKind::Video, 20'000'000, 40'000);  // decoding order
  CHECK(read.played_us == 20'080'000);
  CHECK(read.all_us == 20'080'000);
  read.add(TrackKind::Audio, 20'090'000, 20'000);
  CHECK(read.played_us == 20'110'000);
  read.add(TrackKind::Subtitle, 25'000'000, 3'000'000);  // credits over the last image
  CHECK(read.played_us == 20'110'000);
  CHECK(read.all_us == 28'000'000);
  read.add(TrackKind::Subtitle, std::numeric_limits<std::int64_t>::max() - 1, 40'000);  // a damaged timestamp
  CHECK(read.all_us == std::numeric_limits<std::int64_t>::max());
}

TEST_CASE("SourceThread: a damaged block in the middle does not stop playback", "[media][source]") {
  Running source(damaged_copy("corrupt.mkv", 1.0, 0.45, 0.50), 4);
  const std::vector<std::int64_t> pts = play_to_end(source);
  CHECK(source.listener.wait_end(0));
  REQUIRE_FALSE(pts.empty());
  CHECK(pts.front() == 0);
  CHECK(pts.back() >= 90 * kFrameUs);  // the images after the damage arrive
  for (const auto& failure : source.listener.failures()) CHECK(failure.recoverable);
}

TEST_CASE("SourceThread: a transient read error is retried, nothing is lost", "[media][source]") {
  // Three input-output failures in the middle of the file, like a hesitating network share.
  Running source(require_clip(long_clip()), 4, 0, {}, 0, kDefaultReserveBytes,
                 ReadFault{.after_packets = 60, .count = 3, .error = AVERROR(EIO)});
  const std::vector<std::int64_t> pts = play_count(source, 100);
  CHECK(source.listener.wait_end(0));
  REQUIRE(pts.size() == 100);
  CHECK(pts.back() == 99 * kFrameUs);
  CHECK(source.listener.failure_count() == 0);
}

// The end of stream that follows is not an end of file. The refusal that precedes it says so, with an I/O
// code that the session takes as a failure, without chaining the next episode.
TEST_CASE("SourceThread: a lasting read error is reported as IoFailed before the end of the stream",
          "[media][source]") {
  Running source(require_clip(long_clip()), 4, 0, {}, 0, kDefaultReserveBytes,
                 ReadFault{.after_packets = 60, .count = 1000, .error = AVERROR(EIO), .io_budget_ms = 200});
  const std::vector<std::int64_t> pts = play_to_end(source);
  CHECK(source.listener.wait_end(0));
  // The images already read come out of the decoder before the end of stream.
  REQUIRE(pts.size() >= 25);
  CHECK(pts.size() < 100);
  for (std::size_t n = 0; n < pts.size(); ++n) CHECK(pts[n] == static_cast<std::int64_t>(n) * kFrameUs);
  const auto failures = source.listener.failures();
  REQUIRE(failures.size() == 1);
  CHECK(failures.front().code == RefusalCode::IoFailed);
  CHECK(failures.front().recoverable);
}

// An error that does not heal (memory, argument, internal bug) does not wait the 20 s of an I/O failure.
TEST_CASE("SourceThread: a read error that does not heal is refused at once", "[media][source]") {
  const auto started = std::chrono::steady_clock::now();
  Running source(require_clip(long_clip()), 4, 0, {}, 0, kDefaultReserveBytes,
                 ReadFault{.after_packets = 60, .count = 1000, .error = AVERROR(ENOMEM)});
  play_to_end(source);
  CHECK(source.listener.wait_end(0));
  CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds(5));
  const auto failures = source.listener.failures();
  REQUIRE(failures.size() == 1);
  CHECK(failures.front().code == RefusalCode::DecodeFailed);
  CHECK(failures.front().recoverable);
}

// An MP4 demuxer returns AVERROR_EOF after an I/O error, the error staying in the AVIOContext. It is not an
// end: retries, then a refusal that says so.
ClipSpec long_mp4_clip() {
  ClipSpec spec = long_clip();
  spec.name = "long.mp4";
  spec.container = "mp4";
  spec.codec = VideoCodec::Ffv1;  // heavy enough for the file not to fit in one read
  spec.audio.clear();
  return spec;
}

TEST_CASE("SourceThread: an end of file on a sticky I/O error is retried", "[media][source]") {
  Running source(require_clip(long_mp4_clip()), 4, 0, {}, 0, kDefaultReserveBytes,
                 ReadFault{.after_packets = 60, .count = 3, .error = AVERROR(EIO)});
  const std::vector<std::int64_t> pts = play_count(source, 100);
  CHECK(source.listener.wait_end(0));
  REQUIRE(pts.size() == 100);
  CHECK(pts.back() == 99 * kFrameUs);
  CHECK(source.listener.failure_count() == 0);
}

TEST_CASE("SourceThread: an end of file on a lasting I/O error is reported", "[media][source]") {
  Running source(require_clip(long_mp4_clip()), 4, 0, {}, 0, kDefaultReserveBytes,
                 ReadFault{.after_packets = 60, .count = 1000, .error = AVERROR(EIO), .io_budget_ms = 200});
  const std::vector<std::int64_t> pts = play_to_end(source);
  CHECK(source.listener.wait_end(0));
  CHECK(pts.size() < 100);
  const auto failures = source.listener.failures();
  REQUIRE(failures.size() == 1);
  CHECK(failures.front().code == RefusalCode::IoFailed);
  CHECK(failures.front().recoverable);
}

TEST_CASE("SourceThread: after an end on error, a seek reads the file again", "[media][source]") {
  Running source(require_clip(long_clip()), 4, 0, {}, 0, kDefaultReserveBytes,
                 ReadFault{.after_packets = 60, .count = 70, .error = AVERROR_INVALIDDATA});
  play_to_end(source);
  CHECK(source.listener.wait_end(0));
  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 0, .exact = true}}));
  const std::vector<std::int64_t> pts = play_to_end(source);
  CHECK(source.listener.wait_end(1));
  REQUIRE(pts.size() == 100);  // the failed attempts are used up: the whole file reads
}

TEST_CASE("SourceThread: a source with odd dimensions arrives even, without refusal", "[media][source]") {
  ClipSpec spec = full_clip();
  spec.name = "odd.mkv";
  spec.width = 65;  // like 853×480: the chain processes even pixels, without hiding the logical size
  spec.height = 49;
  const std::filesystem::path path = require_clip(spec);
  auto demuxer = Demuxer::open(path);
  REQUIRE(demuxer.has_value());
  CHECK(demuxer->tracks().front().width == 65);
  CHECK(demuxer->tracks().front().height == 49);
  CHECK(demuxer->tracks().front().decoded_width() == 64);
  CHECK(demuxer->tracks().front().decoded_height() == 48);
  CHECK(demuxer->tracks().front().decoded_crop());
  Running source(path, 4);
  const DecodedFrame first = source.pop();
  CHECK(first.width == 64);
  CHECK(first.height == 48);
  // The pixels kept are the source's, without offset: the top-left corner of the pattern.
  const auto luma = first.data->host_plane(0);
  CHECK(static_cast<int>(luma[0]) == pattern(0, 0, 0, 0, 8));
  CHECK(static_cast<int>(luma[63]) == pattern(0, 63, 0, 0, 8));
  const std::vector<std::int64_t> rest = play_to_end(source);
  CHECK(rest.size() == 29);
  CHECK(source.listener.failure_count() == 0);
}

// A seek refused without touching the file (target beyond the duration) after a Flush. The Flush dropped the
// held image: playback resumes at it, under the new epoch, without a gap.
TEST_CASE("SourceThread: a seek refused without moving the file resumes at the last held frame",
          "[media][source]") {
  Running source(require_clip(long_clip()), 4);
  play_count(source, 20);
  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 3'600'000'000, .exact = true}}));
  std::int64_t last_old = 19 * kFrameUs;
  std::vector<std::int64_t> fresh;
  while (fresh.size() < 10) {
    auto frame = source.sink.pop(source.inbox);
    if (!frame) break;
    if (frame->epoch == 0) {
      last_old = std::max(last_old, frame->pts_us);
    } else {
      fresh.push_back(frame->pts_us);
    }
  }
  REQUIRE(fresh.size() == 10);
  CHECK(fresh.front() > last_old - kFrameUs);
  CHECK(fresh.front() <= last_old + kFrameUs);
  for (std::size_t n = 0; n < fresh.size(); ++n)
    CHECK(fresh[n] == fresh.front() + static_cast<std::int64_t>(n) * kFrameUs);
  const auto failures = source.listener.failures();
  REQUIRE(failures.size() == 1);
  CHECK(failures.front().code == RefusalCode::SeekFailed);
  CHECK(failures.front().recoverable);
}

// Audio that is no longer removed lets the video advance, then the reserve at half its cap holds it back: a
// wait, never the PacketBacklog refusal that would stop playback.
TEST_CASE("SourceThread: the reserve at half its ceiling holds back the video without refusal",
          "[media][source]") {
  SourceInbox* inbox = nullptr;
  auto credit = [&inbox] { std::ignore = inbox->try_push(Credit{}); };
  auto audio = PacketQueue::create({.max_duration_us = 160'000}, credit);
  auto subs = PacketQueue::create({.max_duration_us = std::nullopt}, credit);
  REQUIRE(audio.has_value());
  REQUIRE(subs.has_value());
  // Two decoding threads: at one thread per core (16 on a Ryzen 9), the decoder holds more packets before its
  // second image than half the minimum reserve lets through, and the test only measured that number of cores
  // (1 image on 8 cores or more). The default reserve (64 MiB) does not have this limit.
  Running source(seek_clip(), 4, 0, {{.track = 1, .sink = audio->get()}, {.track = 2, .sink = subs->get()}},
                 2, kMinReserveBytes);
  inbox = &source.inbox;
  int frames = 0;
  while (source.sink.pop(source.inbox, 300ms)) ++frames;
  CHECK(frames > 1);
  CHECK(frames < 30);  // held back before the end, audio never being removed
  CHECK(source.listener.failure_count() == 0);
}

// The audio packets after a seek carry the instant where playback really resumes. Successful exact seek: the
// target. Seek refused, playback back at the last held image: that image, not the missed target, which would
// drop all audio up to it.
TEST_CASE("SourceThread: the audio after a seek is trimmed where playback resumes", "[media][source]") {
  auto audio =
      PacketQueue::create({.max_duration_us = kMaxQueueDurationUs, .max_bytes = kMaxQueueBytes}, [] {});
  REQUIRE(audio.has_value());
  constexpr std::int64_t kSinkCapacity = 4;
  Running source(seek_clip(), kSinkCapacity, 0, {{.track = 1, .sink = audio->get()}});
  const auto trims_of = [&](std::uint32_t epoch) {
    std::vector<std::optional<std::int64_t>> trims;
    while (auto packet = (*audio)->try_pop())
      if (packet->epoch == epoch) trims.push_back(packet->discard_before_us);
    return trims;
  };
  play_count(source, 5);
  const auto opening = trims_of(0);
  REQUIRE_FALSE(opening.empty());
  for (const auto& trim : opening) CHECK(trim == 0);  // the start of the file

  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 17 * kFrameUs + 15'000, .exact = true}}));
  REQUIRE(source.pop_epoch(1).pts_us == 17 * kFrameUs);
  const auto exact = trims_of(1);
  REQUIRE_FALSE(exact.empty());
  for (const auto& trim : exact) CHECK(trim == 17 * kFrameUs + 15'000);

  const std::int64_t shown = source.pop().pts_us;
  REQUIRE(source.inbox.try_push(Flush{.epoch = 2}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 3'600'000'000, .exact = true}}));
  const DecodedFrame back = source.pop_epoch(2);
  // The last held image is the last decoded, not the one the test removed: the source may have filled the
  // sink (4 slots) and decoded one more image, waiting for a slot.
  CHECK(back.pts_us >= shown);
  CHECK(back.pts_us <= shown + (kSinkCapacity + 1) * kFrameUs);
  const auto recovered = trims_of(2);
  REQUIRE_FALSE(recovered.empty());
  for (const auto& trim : recovered) {
    REQUIRE(trim.has_value());
    CHECK(*trim < 3'600'000'000);
    CHECK(*trim <= back.pts_us);
  }

  REQUIRE(source.inbox.try_push(Flush{.epoch = 3}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 5 * kFrameUs, .exact = false}}));
  std::ignore = source.pop_epoch(3);
  for (const auto& trim : trims_of(3)) CHECK_FALSE(trim.has_value());  // fast seek: nothing to trim
}

// A seek refused before the first held image resumes at the start, realigned: audio starts again from 0
// (trimmed at 0) instead of continuing without a position, its first packets dropped by the Flush.
TEST_CASE("SourceThread: a seek refused before the first frame resumes at the start",
          "[media][source][seek]") {
  auto audio =
      PacketQueue::create({.max_duration_us = kMaxQueueDurationUs, .max_bytes = kMaxQueueBytes}, [] {});
  REQUIRE(audio.has_value());
  const auto before = [](SourceInbox& inbox) {
    REQUIRE(inbox.try_push(Flush{.epoch = 1}));
    REQUIRE(inbox.try_push(Command{cmd::Seek{.target_us = 3'600'000'000, .exact = true}}));
  };
  Running source(require_clip(seek_clip()), 4, 0, {{.track = 1, .sink = audio->get()}}, 0,
                 kDefaultReserveBytes, {}, before);
  const DecodedFrame first = source.pop_epoch(1);
  CHECK(first.pts_us == 0);
  std::vector<std::optional<std::int64_t>> trims;
  while (auto packet = (*audio)->try_pop())
    if (packet->epoch == 1) trims.push_back(packet->discard_before_us);
  REQUIRE_FALSE(trims.empty());
  for (const auto& trim : trims) CHECK(trim == std::optional<std::int64_t>{0});
}

// Exact seek far into a long GOP with B-frames: the unreferenced images more than one second before the
// target (the first eleven) are not decoded (AVDISCARD_NONREF), and the delivered image and the next one stay
// the right ones. The luma encodes the number up to image 37.
TEST_CASE("SourceThread: exact seek in a long GOP with B frames, correct frames", "[media][source][seek]") {
  ClipSpec spec = seek_clip();
  spec.name = "long-gop-b.mkv";
  spec.frames = 38;
  spec.gop = 38;
  spec.b_frames = 2;
  spec.subtitles.clear();
  Running source(spec, 2);
  REQUIRE(source.sink.pop(source.inbox).has_value());
  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 36 * kFrameUs + 15'000, .exact = true}}));
  const DecodedFrame first = source.pop_epoch(1);
  CHECK(first.pts_us == 36 * kFrameUs);
  CHECK(luma_frame(first) == 36);
  const DecodedFrame next = source.pop();
  CHECK(next.pts_us == 37 * kFrameUs);
  CHECK(luma_frame(next) == 37);
}

// At a variable rate, the packet's duration (here 1 ms) is not the image's. The image at 1000 ms lasts until
// 1083 ms: an exact seek at 1060 ms displays it, and not the image after.
TEST_CASE("SourceThread: exact seek at variable frame rate, the frame covering the target is delivered",
          "[media][source][seek]") {
  ClipSpec spec{.name = "cadence-variable.mkv", .frames = 6, .frame_rate = {1000, 1}, .gop = 1};
  spec.frame_ticks = {0, 40, 80, 1000, 1083, 1125};
  Running source(spec, 4);
  REQUIRE(source.sink.pop(source.inbox).has_value());
  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 1'060'000, .exact = true}}));
  const DecodedFrame frame = source.pop_epoch(1);
  CHECK(frame.pts_us == 1'000'000);
  CHECK(frame.duration_us == 83'000);
}

// A second seek refused before the first image of the first one goes back to the first one's target, not to
// the position before.
TEST_CASE("SourceThread: a refused seek goes back to the target of the previous seek",
          "[media][source][seek]") {
  Running source(require_clip(long_clip()), 2);
  CHECK(source.pop().pts_us == 0);
  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 2'000'000, .exact = true}}));
  REQUIRE(source.inbox.try_push(Flush{.epoch = 2}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 3'600'000'000, .exact = true}}));
  const DecodedFrame frame = source.pop_epoch(2);
  CHECK(frame.pts_us >= 2'000'000);
}

// A read error while seeking is a refused seek, not the source giving up: the session then warns and replays
// the seek, instead of freezing on the last image and failing at the end of the episode (F27-02).
TEST_CASE("SourceThread: a seek refused by a read error is SeekFailed", "[media][source][seek]") {
  const auto before = [](SourceInbox& inbox) {
    REQUIRE(inbox.try_push(Flush{.epoch = 1}));
    REQUIRE(inbox.try_push(Command{cmd::Seek{.target_us = 2 * 1'000'000, .exact = true}}));
  };
  // Every read fails from the start: the seek, then the way back to the start.
  Running source(
      require_clip(long_clip()), 4, 0, {}, 0, kDefaultReserveBytes,
      ReadFault{.after_packets = 0, .count = 1'000'000, .error = AVERROR(EIO), .io_budget_ms = 200}, before);
  REQUIRE(source.listener.wait_failure().has_value());
  const auto deadline = std::chrono::steady_clock::now() + 10s;
  while (source.listener.failure_count() < 2 && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(10ms);
  const auto failures = source.listener.failures();
  REQUIRE(failures.size() == 2);
  for (const kirari::Refusal& refused : failures) {
    INFO(refused.detail);
    CHECK(refused.code == RefusalCode::SeekFailed);
    CHECK(refused.recoverable);
  }
  CHECK(failures.back().detail.starts_with("position lost"));
}
