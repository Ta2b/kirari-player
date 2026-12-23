// AudioPlayer when the screen is master (fixed refresh): alignment on present's clock, drift following,
// realignments. Simulated device.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "audio/player.h"
#include "core/clock_pll.h"
#include "rig.h"

using kirari::Command;
using namespace kirari::audio;
using kirari::audio::test::channel;
using kirari::audio::test::encode_sine;
using kirari::audio::test::EncodedClip;
using kirari::audio::test::FakeMaster;
using kirari::audio::test::kLatency;
using kirari::audio::test::Rig;
using kirari::audio::test::tone_amplitude;
namespace cmd = kirari::cmd;

TEST_CASE("AudioPlayer: display master, late audio is cut up to the frame", "[audio][sync]") {
  Rig rig;
  auto master = std::make_shared<FakeMaster>();
  master->set({.media_us = 300'000, .host_us = rig.now_us(), .rate = 0.0, .valid = true});
  rig.player->handle(SyncTo{master});
  rig.feed(encode_sine({.hz = 1'001.0, .seconds = 1.0}));  // sin(2π·1001·0,3) ≠ 0
  CHECK(std::abs(rig.clock().media_us - 300'000) <= 21);
  CHECK(rig.fake->data()[0] != 0.0F);  // no silence: we cut, not waited
}

TEST_CASE("AudioPlayer: display master, early audio waits in a silence", "[audio][sync]") {
  Rig rig;
  auto master = std::make_shared<FakeMaster>();
  master->set({.media_us = 0, .host_us = rig.now_us(), .rate = 0.0, .valid = true});
  rig.player->handle(SyncTo{master});
  rig.feed(encode_sine({.hz = 1'001.0, .seconds = 1.0, .start_us = 200'000}));
  const auto data = rig.fake->data();
  REQUIRE(data.size() > 9'600 * 2 + 100);
  for (std::size_t i = 0; i < 9'600 * 2; ++i) REQUIRE(data[i] == 0.0F);
  CHECK(data[9'600 * 2 + 2] != 0.0F);
  CHECK(rig.clock().media_us == 200'000);
}

TEST_CASE("AudioPlayer: display master, a long lead leaves as silence in bounded pieces", "[audio][sync]") {
  Rig rig;
  auto master = std::make_shared<FakeMaster>();
  const std::int64_t t0 = rig.now_us();
  master->set({.media_us = 0, .host_us = t0, .rate = 1.0, .valid = true});
  rig.player->handle(SyncTo{master});
  // The audio starts 5 s after the image: 5 s of silence, but never more than the queue in memory.
  rig.feed(encode_sine({.hz = 1'001.0, .seconds = 1.0, .start_us = 5'000'000}));
  CHECK(rig.queued_us() == 200'000);
  rig.player->handle(Command{cmd::Play{}});

  std::int64_t longest_queue_us = 0;
  std::int64_t host = t0;
  for (int k = 1; k <= 550; ++k) {  // 5.5 s of playback, 10 ms per reading
    host = t0 + k * 10'000;
    rig.player->handle(rig.fake->play(480, host));
    longest_queue_us = std::max(longest_queue_us, rig.queued_us());
  }
  CHECK(longest_queue_us <= 2 * 200'000 + 21'334);  // the target, the last piece and a block
  REQUIRE(rig.clock().valid);
  CHECK(std::abs(rig.clock().media_at(host) - master->snapshot().media_at(host)) <= 21);
  // The first non-zero sample is heard when the screen reaches 5 s: the device plays 480 frames per reading,
  // and index i is heard once i + kLatency frames are consumed.
  const auto data = rig.fake->data();
  const auto first = std::ranges::find_if(data, [](float sample) { return sample != 0.0F; });
  const auto frame = static_cast<std::int64_t>(std::distance(data.begin(), first)) / 2;
  CHECK(std::abs(frames_to_us(frame + kLatency, 48'000) - 5'000'000) <= 21);
}

TEST_CASE("AudioPlayer: display master and exact seek, only the remaining gap becomes silence",
          "[audio][sync]") {
  Rig rig;
  auto master = std::make_shared<FakeMaster>();
  master->set({.media_us = 0, .host_us = rig.now_us(), .rate = 0.0, .valid = true});
  rig.player->handle(SyncTo{master});
  EncodedClip clip = encode_sine({.hz = 1'001.0, .seconds = 1.0});
  clip.packets.front().discard_before_us = 100'000;
  rig.feed(clip);
  // The screen is at 0: 100 ms of silence, then audio from 100 ms. Blocks entirely before the seek target add
  // no silence.
  const auto data = rig.fake->data();
  REQUIRE(data.size() > 4'800 * 2 + 100);
  for (std::size_t i = 0; i < 4'800 * 2; ++i) REQUIRE(data[i] == 0.0F);
  CHECK(data[4'800 * 2 + 2] != 0.0F);
}

TEST_CASE("AudioPlayer: display master not yet valid, the audio waits without pushing anything",
          "[audio][sync]") {
  Rig rig;
  auto master = std::make_shared<FakeMaster>();
  rig.player->handle(SyncTo{master});
  rig.feed(encode_sine({.seconds = 1.0}));
  CHECK(rig.queued_us() == 0);
  master->set({.media_us = 100'000, .host_us = rig.now_us(), .rate = 0.0, .valid = true});
  rig.player->handle(rig.fake->play(0, rig.now_us()));
  CHECK(rig.queued_us() > 0);
  CHECK(std::abs(rig.clock().media_us - 100'000) <= 21);
}

// The screen says its speed: libswresample takes it with the decoding, and the shorter filter of SDL's ratio
// has nothing left to make up for.
TEST_CASE("AudioPlayer: display master at 1.001, the decoding takes the speed, SDL does not resample",
          "[audio][sync]") {
  Rig rig;
  const auto clip = encode_sine({.hz = 1'000.0, .seconds = 62.0});
  auto master = std::make_shared<FakeMaster>();
  const std::int64_t t0 = rig.now_us();
  master->set({.media_us = 0, .host_us = t0, .rate = 1.001, .valid = true});
  rig.player->handle(SyncTo{master});
  rig.feed(clip);
  rig.player->handle(Command{cmd::Play{}});
  std::int64_t error_us = 0;
  for (std::int64_t k = 1; k <= 60'000 / 20; ++k) {
    const std::int64_t host = t0 + k * 20'000;
    rig.player->handle(rig.fake->play(960, host));
    REQUIRE(rig.fake->ratio() == 1.0);
    error_us = rig.clock().media_at(host) - master->snapshot().media_at(host);
  }
  CHECK(std::abs(error_us) < 1'000);
  CHECK(rig.fake->clears() == 1);  // the only flush is the one of the switch to screen master
  // The device hears the tone 1.001 times higher, as it would through SDL's ratio.
  const std::vector<float> left = channel(rig.fake->data(), 2, 0);
  const std::vector<float> steady(left.begin() + 48'000, left.begin() + 10 * 48'000);
  CHECK(std::abs(tone_amplitude(steady, 48'000, 1'001.0) - 0.5) < 0.01);
}

TEST_CASE("AudioPlayer: display master, the device's own drift is followed through the ratio, bounded",
          "[audio][sync]") {
  // 8 kHz mono for a light one-minute simulation; the device plays 256 frames every 32 ms.
  Rig rig({}, {.sample_rate = 8'000, .channels = 1}, 0);
  const auto clip = encode_sine({.sample_rate = 8'000, .channels = 1, .hz = 440.0, .seconds = 70.0});
  auto master = std::make_shared<FakeMaster>();
  const std::int64_t t0 = rig.now_us();
  master->set({.media_us = 0, .host_us = t0, .rate = 1.0, .valid = true});
  rig.player->handle(SyncTo{master});
  rig.feed(clip);
  rig.player->handle(Command{cmd::Play{}});

  double worst = 0.0;
  std::int64_t error_us = 0;
  for (std::int64_t k = 1; k <= 60'000 / 32; ++k) {
    const std::int64_t host = t0 + k * 32'032;  // a sound card 0.1% slow
    rig.player->handle(rig.fake->play(256, host));
    worst = std::max(worst, std::abs(rig.fake->ratio() - 1.0));
    error_us = rig.clock().media_at(host) - master->snapshot().media_at(host);
  }
  CHECK(worst <= limits::kMaxDriftCorrection + 1e-12);
  CHECK(rig.fake->ratio() > 1.0005);  // the queue is read faster to follow the screen
  CHECK(std::abs(error_us) < 5'000);
  CHECK(rig.fake->clears() == 1);  // the only flush is the one of the switch to screen master
}

TEST_CASE("AudioPlayer: display master, a large gap resyncs outright", "[audio][sync]") {
  Rig rig;
  const auto clip = encode_sine({.seconds = 2.0});
  auto master = std::make_shared<FakeMaster>();
  const std::int64_t t0 = rig.now_us();
  master->set({.media_us = 0, .host_us = t0, .rate = 1.0, .valid = true});
  rig.player->handle(SyncTo{master});
  rig.feed(clip);
  rig.player->handle(Command{cmd::Play{}});
  rig.player->handle(rig.fake->play(1'024, t0 + 21'333));
  const int clears = rig.fake->clears();

  master->set({.media_us = 500'000, .host_us = t0 + 21'333, .rate = 1.0, .valid = true});  // the screen jumps
  rig.player->handle(rig.fake->play(1'024, t0 + 42'666));
  CHECK(rig.fake->clears() == clears + 1);
  // The next block is heard when the screen reaches its time.
  const DeviceReading reading = rig.fake->play(static_cast<double>(kLatency), t0 + 52'666);
  rig.player->handle(reading);
  CHECK(std::abs(rig.clock().media_us - master->snapshot().media_at(reading.host_us)) <= 21);
}

TEST_CASE("AudioPlayer: display master, the delay resyncs the audio without losing anything",
          "[audio][sync]") {
  Rig rig;
  auto master = std::make_shared<FakeMaster>();
  master->set({.media_us = 1'000'000, .host_us = rig.now_us(), .rate = 0.0, .valid = true});
  rig.player->handle(SyncTo{master});
  rig.feed(encode_sine({.hz = 1'001.0, .seconds = 2.0}));
  const auto pushed = static_cast<std::size_t>(rig.fake->pushed_frames());

  rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = 100'000}});
  // The audio at 1 s, already queued, comes back after 100 ms of silence: it will be heard when the screen
  // shows 1.1 s.
  const auto data = rig.fake->data();
  for (std::size_t i = 0; i < 4'800 * 2; ++i) REQUIRE(data[pushed * 2 + i] == 0.0F);
  for (std::size_t i = 0; i < 2'000; ++i) REQUIRE(data[(pushed + 4'800) * 2 + i] == data[i]);
  rig.player->handle(Command{cmd::Play{}});
  rig.player->handle(rig.fake->play(static_cast<double>(4'800 + kLatency), rig.now_us() + 110'000));
  CHECK(std::abs(rig.clock().media_us - 1'100'000) <= 21);
}

TEST_CASE("AudioPlayer: back to audio master, the ratio returns to 1 without a flush", "[audio][sync]") {
  Rig rig;
  auto master = std::make_shared<FakeMaster>();
  const std::int64_t t0 = rig.now_us();
  master->set({.media_us = 0, .host_us = t0, .rate = 1.0, .valid = true});
  rig.player->handle(SyncTo{master});
  rig.feed(encode_sine({.seconds = 12.0}));
  rig.player->handle(Command{cmd::Play{}});
  // A sound card 0.1% slow. The 1 ms per second deviation first stays in the dead zone (ratio exactly 1, SDL
  // does not resample), then the regulator leaves it and learns the 1.001.
  for (std::int64_t k = 1; k <= 20; ++k) rig.player->handle(rig.fake->play(1'024, t0 + k * 21'354));
  CHECK(rig.fake->ratio() == 1.0);
  for (std::int64_t k = 21; k <= 400; ++k) rig.player->handle(rig.fake->play(1'024, t0 + k * 21'354));
  CHECK(rig.fake->ratio() > 1.0);
  const int clears = rig.fake->clears();

  rig.player->handle(SyncTo{});  // VRR screen: audio becomes master again
  CHECK(rig.fake->ratio() == 1.0);
  CHECK(rig.fake->clears() == clears);
  const DeviceReading reading = rig.fake->play(1'024, t0 + 401 * 21'354);
  rig.player->handle(reading);
  CHECK(std::abs(rig.clock().rate - 1.0) <= kirari::core::ClockPll::kMaxSpeed + 1e-9);  // the product's PLL
  CHECK(rig.clock().host_us == reading.host_us);
}
