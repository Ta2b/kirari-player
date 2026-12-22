// The source thread's exact seek on edge cases: B-frames in an MP4 (index in dts), target on an image
// boundary, target at the end of the file; every image of a closed-GOP HEVC and of an AV1 clip, on one and on
// several threads; Flush that suspends delivery until the Seek; packet epoch after Flush.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string_view>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

extern "C" {
#include <libavutil/mathematics.h>
}

#include "clips.h"
#include "encoded_clips.h"
#include "media/source.h"
#include "packet_queue.h"
#include "source_harness.h"

using namespace kirari::media;
using namespace kirari::media::test;
using kirari::Command;
using kirari::DecodedFrame;
using kirari::Flush;
namespace cmd = kirari::cmd;

namespace {

// threads 0: automatic, up to kAutoDecoderThreads depending on the machine.
SourceMedia open_media(const std::filesystem::path& clip, int threads = 0) {
  auto demuxer = Demuxer::open(clip);
  REQUIRE(demuxer.has_value());
  auto media =
      open_source(std::move(*demuxer), 0, DecoderOptions{.attempts = {HwApi::Software}, .threads = threads});
  REQUIRE(media.has_value());
  return std::move(*media);
}

struct Running {
  SourceInbox inbox{kSourceInboxBounds};
  TestSink sink;
  TestListener listener;
  std::unique_ptr<SourceThread> thread;

  Running(const ClipSpec& spec, std::size_t capacity, std::vector<PacketRoute> routes = {}, int threads = 0)
      : Running(require_clip(spec), capacity, std::move(routes), threads) {}
  Running(const std::filesystem::path& clip, std::size_t capacity, std::vector<PacketRoute> routes = {},
          int threads = 0)
      : sink(capacity) {
    auto started =
        SourceThread::start(open_media(clip, threads),
                            {.frames = &sink, .listener = &listener, .packets = std::move(routes)}, inbox);
    REQUIRE(started.has_value());
    thread = std::move(*started);
  }

  // Sends Flush then Seek, and returns the first image of the new epoch.
  DecodedFrame seek(std::uint32_t epoch, std::int64_t target_us, bool exact = true) {
    REQUIRE(inbox.try_push(Flush{.epoch = epoch}));
    REQUIRE(inbox.try_push(Command{cmd::Seek{.target_us = target_us, .exact = exact}}));
    while (true) {
      auto frame = sink.pop(inbox);
      REQUIRE(frame.has_value());
      if (frame->epoch == epoch) return std::move(*frame);
      REQUIRE(frame->epoch < epoch);
    }
  }
};

int luma_frame(const DecodedFrame& frame) {
  const auto plane = frame.data->host_plane(0);
  return frame_of_flat_luma(static_cast<int>(plane[20 * frame.data->host_stride(0) + 30]));
}

std::int64_t bframes_pts(int n) {
  return av_rescale(static_cast<std::int64_t>(n) * 1001, 1'000'000, 24000);
}

}  // namespace

TEST_CASE("exact seek: B frames of an MP4, each targeted frame is the first delivered", "[media][seek]") {
  Running source(bframes_clip(), 2);
  std::uint32_t epoch = 0;
  for (int n = 0; n < 24; ++n) {
    // On the image's boundary, then in the middle of its duration.
    for (const std::int64_t target : {bframes_pts(n), (bframes_pts(n) + bframes_pts(n + 1)) / 2}) {
      INFO("frame " << n << ", target " << target << " µs");
      const DecodedFrame frame = source.seek(++epoch, target);
      CHECK(frame.pts_us == bframes_pts(n));
      CHECK(luma_frame(frame) == n);
    }
  }
}

TEST_CASE("exact seek: every frame of a closed-GOP HEVC and of an AV1 clip", "[media][seek]") {
  const auto [clip, threads] =
      GENERATE(table<const char*, int>({{"hevc", 1}, {"hevc", 8}, {"av1", 1}, {"av1", 8}}));
  INFO(clip << ", " << threads << " threads");
  Running source(std::string_view(clip) == "hevc" ? closed_gop_hevc() : av1(), 2, {}, threads);
  std::uint32_t epoch = 0;
  for (int n = 0; n < 36; ++n) {
    INFO("frame " << n);
    const DecodedFrame frame = source.seek(++epoch, (bframes_pts(n) + bframes_pts(n + 1)) / 2);
    CHECK(luma_frame(frame) == n);
  }
  CHECK(source.listener.failure_count() == 0);
}

// Going back while the codec holds ready images of the old position (HEVC on one thread, as all hardware
// decoding): none comes out after the seek.
TEST_CASE("exact seek back: the first frame is never one of the old position", "[media][seek]") {
  Running source(closed_gop_hevc(), 1, {}, 1);
  std::uint32_t epoch = 0;
  for (int n = 12; n < 36; ++n) {
    INFO("from frame " << n);
    REQUIRE(luma_frame(source.seek(++epoch, (bframes_pts(n) + bframes_pts(n + 1)) / 2)) == n);
    CHECK(luma_frame(source.seek(++epoch, (bframes_pts(1) + bframes_pts(2)) / 2)) == 1);
  }
  CHECK(source.listener.failure_count() == 0);
}

TEST_CASE("exact seek: target 0 delivers the first frame", "[media][seek]") {
  Running source(seek_clip(), 2);
  const DecodedFrame frame = source.seek(1, 0);
  CHECK(frame.pts_us == 0);
  CHECK(luma_frame(frame) == 0);
}

TEST_CASE("exact seek: every frame of a clip with B-frames, in each container", "[media][seek]") {
  struct Case {
    const char* name;
    const char* container;
    VideoCodec codec;
    bool m2ts = false;
  };
  const Case c = GENERATE(Case{"every_frame.mkv", "matroska", VideoCodec::Mpeg4},
                          Case{"every_frame.mp4", "mp4", VideoCodec::Mpeg4},
                          Case{"every_frame.avi", "avi", VideoCodec::Mpeg4},
                          Case{"every_frame.ts", "mpegts", VideoCodec::Mpeg4},
                          Case{"every_frame.m2ts", "mpegts", VideoCodec::Mpeg4, true},
                          Case{"every_frame.vob", "vob", VideoCodec::Mpeg2});
  constexpr int kFrames = 34;
  const ClipSpec spec{.name = c.name,
                      .container = c.container,
                      .m2ts = c.m2ts,
                      .codec = c.codec,
                      .frames = kFrames,
                      .gop = 12,
                      .b_frames = 2};
  // When playback from the start shows each image: AVI has no pts, its images come out one later.
  std::vector<std::int64_t> shown_us;
  {
    Running whole(spec, 2);
    while (shown_us.size() < kFrames) {
      const auto frame = whole.sink.pop(whole.inbox);
      REQUIRE(frame.has_value());
      REQUIRE(luma_frame(*frame) == static_cast<int>(shown_us.size()));
      shown_us.push_back(frame->pts_us);
    }
  }
  Running source(spec, 2);
  std::uint32_t epoch = 0;
  for (int k = 0; k < kFrames; ++k) {
    const int n = (k * 13) % kFrames;  // forward and back
    INFO(c.name << ", image " << n);
    // The middle of the image: rounding to the container's time base cannot change the image. Inside the
    // announced duration, beyond which a seek is refused.
    const std::int64_t middle_us = shown_us[static_cast<std::size_t>(n)] + kFrameUs / 2;
    const DecodedFrame frame = source.seek(++epoch, std::min(middle_us, kFrames * kFrameUs));
    CHECK(luma_frame(frame) == n);
  }
  CHECK(source.listener.failure_count() == 0);
}

TEST_CASE("exact seek: a target at the end of the file delivers the last frame", "[media][seek]") {
  Running source(seek_clip(), 2);
  const DecodedFrame frame = source.seek(1, 30 * kFrameUs);  // file duration
  CHECK(frame.pts_us == 29 * kFrameUs);
  CHECK(luma_frame(frame) == 29);
  CHECK(source.listener.wait_end(1));
  CHECK_FALSE(source.sink.pop(source.inbox, 50ms).has_value());
  CHECK(source.listener.failure_count() == 0);
}

TEST_CASE("exact seek: a target before the first video frame delivers that frame", "[media][seek]") {
  Running source(late_video_clip(), 2);  // video from image 5, audio from 0
  std::uint32_t epoch = 0;
  for (const std::int64_t target : {std::int64_t{0}, 3 * kFrameUs, 5 * kFrameUs}) {
    INFO("target " << target << " µs");
    const DecodedFrame frame = source.seek(++epoch, target);
    CHECK(frame.pts_us == 5 * kFrameUs);
    CHECK(luma_frame(frame) == 0);
  }
  CHECK(source.listener.failure_count() == 0);
}

TEST_CASE("Flush: nothing leaves before the following Seek, not even with room", "[media][seek]") {
  Running source(seek_clip(), 4);
  REQUIRE(source.sink.pop(source.inbox).has_value());
  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  // The epoch 0 images already delivered are returned: their Credits wake the source, which must deliver
  // nothing from the old position under epoch 1.
  while (auto old = source.sink.pop(source.inbox, 100ms)) CHECK(old->epoch == 0);
  CHECK(source.sink.queued() == 0);

  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 7 * kFrameUs}}));
  auto frame = source.sink.pop(source.inbox);
  REQUIRE(frame.has_value());
  CHECK(frame->epoch == 1);
  CHECK(luma_frame(*frame) == 7);
}

TEST_CASE("Flush: a Seek refused afterwards is reported and playback resumes", "[media][seek]") {
  Running source(seek_clip(), 2);
  REQUIRE(source.sink.pop(source.inbox).has_value());
  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = -1}}));
  const auto failure = source.listener.wait_failure();
  REQUIRE(failure.has_value());
  CHECK(failure->code == kirari::RefusalCode::SeekFailed);
  while (true) {  // playback resumes under epoch 1 until the end
    auto frame = source.sink.pop(source.inbox);
    REQUIRE(frame.has_value());
    if (frame->epoch == 1 && luma_frame(*frame) == 29) break;
  }
  CHECK(source.listener.wait_end(1));
}

TEST_CASE("exact seek: audio and subtitle packets of the new epoch, from the keyframe", "[media][seek]") {
  SourceInbox* inbox = nullptr;
  auto credit = [&inbox] { std::ignore = inbox->try_push(kirari::Credit{}); };
  auto audio = PacketQueue::create({.max_duration_us = 160'000}, credit);  // 8 packets of 20 ms
  auto subs = PacketQueue::create({.max_duration_us = std::nullopt}, credit);
  REQUIRE(audio.has_value());
  REQUIRE(subs.has_value());
  // 16 frame threads: the first image waits for the 16th video packet, preceded by 30 audio packets. The
  // audio queue takes 8, the priming reserve the rest, and the source stops on it once the image is
  // delivered.
  Running source(seek_clip(), 2, {{.track = 1, .sink = audio->get()}, {.track = 2, .sink = subs->get()}}, 16);
  inbox = &source.inbox;

  // Lets playback fill the queues, then seeks to image 25 (keyframe 20). The Flush empties the reserve:
  // nothing from the old position leaves again under epoch 1.
  REQUIRE(source.sink.pop(source.inbox).has_value());
  REQUIRE((*audio)->size() == 8);
  REQUIRE(source.inbox.try_push(Flush{.epoch = 1}));
  REQUIRE(source.inbox.try_push(Command{cmd::Seek{.target_us = 25 * kFrameUs}}));

  // Like audio and subs: a packet from a past epoch is dropped when it leaves the queue.
  std::vector<Packet> audio_packets;
  std::vector<Packet> sub_packets;
  const auto take = [](PacketQueue& queue, std::vector<Packet>& out) {
    while (auto packet = queue.try_pop()) {
      if (packet->epoch >= 1) out.push_back(std::move(*packet));
    }
  };
  bool last_frame = false;
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (!(last_frame && !audio_packets.empty() && audio_packets.back().pts_us == 59 * 20'000) &&
         std::chrono::steady_clock::now() < deadline) {
    if (auto frame = source.sink.pop(source.inbox, 1ms)) {
      if (frame->epoch == 1 && luma_frame(*frame) == 29) last_frame = true;
    }
    take(**audio, audio_packets);
    take(**subs, sub_packets);
  }
  CHECK(source.listener.wait_end(1));
  take(**subs, sub_packets);

  REQUIRE(last_frame);
  REQUIRE_FALSE(audio_packets.empty());
  for (const Packet& packet : audio_packets) CHECK(packet.epoch == 1);
  // Nothing before the keyframe of image 20, then everything until the end, without a gap.
  CHECK(audio_packets.front().pts_us >= 18 * kFrameUs);
  CHECK(audio_packets.front().pts_us <= 20 * kFrameUs);
  for (std::size_t k = 1; k < audio_packets.size(); ++k) {
    CHECK(audio_packets[k].pts_us == audio_packets[k - 1].pts_us + 20'000);
  }
  REQUIRE(sub_packets.size() == 1);  // "Three" at 900 ms; "Two" (500-800 ms) is over
  CHECK(sub_packets[0].epoch == 1);
  CHECK(sub_packets[0].pts_us == 900'000);
}
