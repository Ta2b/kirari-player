// Packets and the tests' bounded queue (packet_queue.h).
#include "media/packet.h"

#include <limits>

#include <catch2/catch_test_macros.hpp>

#include "packet_queue.h"

using kirari::RefusalCode;
using kirari::media::kMaxQueueBytes;
using kirari::media::kMaxQueueDurationUs;
using kirari::media::kMinQueueBytes;
using kirari::media::kPacketOverhead;
using kirari::media::Packet;
using kirari::media::PacketQueue;
using kirari::media::PacketQueueLimits;

namespace {

// 20 ms without data: footprint kPacketOverhead.
Packet audio(std::int64_t pts_us) {
  return Packet{.track = 1, .pts_us = pts_us, .duration_us = 20'000};
}

}  // namespace

TEST_CASE("PacketQueue: out-of-range bounds refused", "[media][packet]") {
  const auto refused = [](PacketQueueLimits limits) {
    auto queue = PacketQueue::create(limits, [] {});
    return !queue && queue.error().code == RefusalCode::FieldOutOfRange;
  };
  CHECK(refused({.max_duration_us = 0}));
  CHECK(refused({.max_duration_us = -1}));
  CHECK(refused({.max_duration_us = kMaxQueueDurationUs + 1}));
  CHECK(refused({.max_bytes = kMinQueueBytes - 1}));
  CHECK(refused({.max_bytes = kMaxQueueBytes + 1}));
  CHECK(PacketQueue::create({.max_duration_us = kMaxQueueDurationUs, .max_bytes = kMinQueueBytes}, [] {}));
  CHECK(PacketQueue::create({.max_duration_us = std::nullopt, .max_bytes = kMaxQueueBytes}, [] {}));
  CHECK(PacketQueue::create({}, [] {}));
}

TEST_CASE("PacketQueue: bounded in duration, wakes the producer once", "[media][packet]") {
  int wakeups = 0;
  auto queue = PacketQueue::create({.max_duration_us = 60'000}, [&] { ++wakeups; });
  REQUIRE(queue);
  PacketQueue& q = **queue;
  CHECK(q.try_push(audio(0)));
  CHECK(q.try_pop().has_value());
  CHECK(wakeups == 0);  // no refusal: nobody waits

  CHECK(q.try_push(audio(20'000)));
  CHECK(q.try_push(audio(40'000)));
  CHECK(q.try_push(audio(60'000)));  // exactly 60 ms
  CHECK(q.duration_us() == 60'000);
  CHECK_FALSE(q.try_push(audio(80'000)));
  CHECK_FALSE(q.try_push(audio(80'000)));
  CHECK(q.size() == 3);
  auto first = q.try_pop();
  REQUIRE(first);
  CHECK(first->pts_us == 20'000);  // arrival order
  CHECK(wakeups == 1);
  CHECK(q.duration_us() == 40'000);
  CHECK(q.try_pop()->pts_us == 40'000);
  CHECK(q.try_pop()->pts_us == 60'000);
  CHECK(wakeups == 1);
  CHECK_FALSE(q.try_pop().has_value());
  CHECK(q.duration_us() == 0);
  CHECK(q.bytes() == 0);
}

TEST_CASE("PacketQueue: bounded in bytes, an unknown duration does not count", "[media][packet]") {
  // Subtitles: no duration bound, hundreds of events at the same instant.
  auto queue =
      PacketQueue::create({.max_duration_us = std::nullopt, .max_bytes = 4 * kPacketOverhead}, [] {});
  REQUIRE(queue);
  PacketQueue& q = **queue;
  CHECK(q.try_push(Packet{.track = 2, .pts_us = 0, .duration_us = 3'600'000'000}));
  CHECK(q.try_push(Packet{.track = 2, .pts_us = 0, .duration_us = -5}));
  CHECK(q.try_push(Packet{.track = 2, .pts_us = 0}));
  CHECK(q.try_push(Packet{.track = 2, .pts_us = 0}));
  CHECK(q.bytes() == 4 * kPacketOverhead);
  CHECK_FALSE(q.try_push(Packet{.track = 2, .pts_us = 0}));

  auto timed = PacketQueue::create({.max_duration_us = 40'000}, [] {});
  REQUIRE(timed);
  CHECK((*timed)->try_push(Packet{.duration_us = -1}));
  CHECK((*timed)->try_push(Packet{.duration_us = 0}));
  CHECK((*timed)->duration_us() == 0);
}

TEST_CASE("PacketQueue: an empty queue always accepts a packet", "[media][packet]") {
  auto queue = PacketQueue::create({.max_duration_us = 20'000, .max_bytes = kMinQueueBytes}, [] {});
  REQUIRE(queue);
  PacketQueue& q = **queue;
  CHECK(q.try_push(Packet{.duration_us = 5'000'000}));  // longer than the bound
  CHECK_FALSE(q.try_push(audio(0)));
  CHECK(q.try_pop().has_value());
  CHECK(q.try_push(audio(0)));
}

TEST_CASE("Packet: an empty packet weighs only its overhead", "[media][packet]") {
  CHECK(Packet{}.data().empty());
  CHECK(Packet{}.footprint() == kPacketOverhead);
}

// After an exact seek, audio that ends well before the target is not delivered.
TEST_CASE("audio_before_preroll: only audio that ends more than one second before the target is discarded",
          "[media][packet]") {
  using kirari::media::audio_before_preroll;
  using kirari::media::kAudioPrerollUs;
  const auto packet = [](std::int64_t pts, std::int64_t duration) {
    Packet p;
    p.pts_us = pts;
    p.duration_us = duration;
    return p;
  };
  constexpr std::int64_t kTarget = 25'000'000;
  CHECK_FALSE(audio_before_preroll(packet(0, 1000), std::nullopt));  // no exact seek
  CHECK(audio_before_preroll(packet(0, 1000), kTarget));
  CHECK(audio_before_preroll(packet(kTarget - kAudioPrerollUs - 20'000, 10'000), kTarget));
  CHECK_FALSE(audio_before_preroll(packet(kTarget - kAudioPrerollUs, 10'000), kTarget));  // pre-roll
  CHECK_FALSE(audio_before_preroll(packet(kTarget - 500'000, 10'000), kTarget));
  CHECK_FALSE(audio_before_preroll(packet(kirari::kNoPts, 10'000), kTarget));  // untimed: delivered
  // A forged file's timestamps at the limits do not overflow (F27-07; UBSan would stop here).
  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
  CHECK_FALSE(audio_before_preroll(packet(kMax - 5, 10'000), kTarget));
  CHECK(audio_before_preroll(packet(0, 10'000), kMax));
  CHECK_FALSE(audio_before_preroll(packet(0, 10'000), std::numeric_limits<std::int64_t>::min() + 1));
}
