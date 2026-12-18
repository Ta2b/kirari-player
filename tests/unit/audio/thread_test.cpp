// The audio thread end to end, on SDL's "dummy" driver which consumes in real time.
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "audio/audio_thread.h"
#include "core/clock.h"
#include "core/clock_pll.h"
#include "dummy_audio.h"
#include "sine.h"

using kirari::ClockSnapshot;
using kirari::Command;
using kirari::Credit;
using kirari::host_now_us;
using kirari::RefusalCode;
using namespace kirari::audio;
using kirari::audio::test::encode_sine;
using kirari::audio::test::use_dummy_audio;
using namespace std::chrono_literals;
namespace cmd = kirari::cmd;

namespace {

std::unique_ptr<AudioOutput> open_dummy() {
  use_dummy_audio();
  auto output = AudioOutput::open_sdl({.sample_rate = 48'000, .channels = 2});
  REQUIRE(output);
  return std::move(*output);
}

// Waits for a condition to become true, at most timeout.
template <class Condition>
bool eventually(Condition condition, std::chrono::milliseconds timeout = 2'000ms) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!condition()) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::sleep_for(5ms);
  }
  return true;
}

}  // namespace

TEST_CASE("AudioThread : un sinus joue, l'horloge avance au rythme du périphérique", "[audio][thread][sdl]") {
  auto thread = AudioThread::start(open_dummy(), {});
  REQUIRE(thread);
  const auto clip = encode_sine({.seconds = 2.0, .start_us = 1'000'000});
  REQUIRE((*thread)->post(AudioTrack{clip.codec}));
  for (AudioPacket packet : clip.packets) REQUIRE((*thread)->push_packet(std::move(packet)));
  const auto clock = (*thread)->clock();
  REQUIRE(eventually([&] { return clock->snapshot().valid; }));
  CHECK(clock->snapshot().media_us == 1'000'000);  // position known, not yet heard

  const std::int64_t start = host_now_us();
  REQUIRE((*thread)->post(Command{cmd::Play{}}));
  std::this_thread::sleep_for(400ms);
  const ClockSnapshot playing = clock->snapshot();
  // The product's PLL corrects the published speed by at most ±0.05% (core/clock_pll.h).
  CHECK(std::abs(playing.rate - 1.0) <= kirari::core::ClockPll::kMaxSpeed + 1e-9);
  // A single instant for both readings: the test thread delayed between two reads of the clock no longer
  // skews the difference.
  const std::int64_t now = host_now_us();
  const std::int64_t elapsed = now - start;
  const std::int64_t advanced = playing.media_at(now) - 1'000'000;
  CHECK(advanced > elapsed - 150'000);  // device startup and its buffer
  CHECK(advanced < elapsed + 30'000);

  REQUIRE((*thread)->post(Command{cmd::Pause{}}));
  REQUIRE(eventually([&] { return clock->snapshot().rate == 0.0; }));
  const std::int64_t paused_at = clock->snapshot().media_at(host_now_us());
  std::this_thread::sleep_for(150ms);
  CHECK(clock->snapshot().media_at(host_now_us()) == paused_at);
}

TEST_CASE("AudioThread : Flush et fin de flux passent par la boîte, l'horloge suit l'époque",
          "[audio][thread][sdl]") {
  auto thread = AudioThread::start(open_dummy(), {.max_packets = 64});
  REQUIRE(thread);
  const auto clip = encode_sine({.seconds = 1.0});
  REQUIRE((*thread)->post(AudioTrack{clip.codec}));
  for (AudioPacket packet : clip.packets) REQUIRE((*thread)->push_packet(std::move(packet)));
  const auto clock = (*thread)->clock();
  REQUIRE(eventually([&] { return clock->snapshot().valid; }));
  REQUIRE((*thread)->post(Command{cmd::Play{}}));

  // Seek: epoch 0 is dropped, its slots come back, epoch 1 resumes at 30 s.
  REQUIRE((*thread)->post(kirari::Flush{.epoch = 1}));
  const auto later = encode_sine({.seconds = 0.3, .start_us = 30'000'000, .epoch = 1});
  for (AudioPacket packet : later.packets) {
    REQUIRE(eventually([&] { return (*thread)->push_packet(AudioPacket{packet}); }));
  }
  REQUIRE((*thread)->post(EndOfStream{.epoch = 1}));
  // During playback, the published speed is the device's corrected by the PLL (on by default): rarely exactly
  // 1. Waiting for exactly 1.0 sometimes only succeeded at the end of the track, when the clock moves to the
  // host (30.31 s measured under macOS); a non-zero speed is enough.
  REQUIRE(eventually([&] {
    const ClockSnapshot now = clock->snapshot();
    return now.valid && now.epoch == 1 && now.rate > 0.0;
  }));
  const ClockSnapshot playing = clock->snapshot();
  CHECK(playing.media_us >= 30'000'000);
  CHECK(playing.media_us < 30'300'000);
  // After the track's 300 ms, the clock continues on the host instead of stopping.
  std::this_thread::sleep_for(500ms);
  const ClockSnapshot ended = clock->snapshot();
  CHECK(ended.rate == 1.0);
  CHECK(ended.media_at(host_now_us()) > 30'350'000);
}

TEST_CASE("AudioThread : borne des paquets atteinte, un crédit revient quand une place se libère",
          "[audio][thread][sdl]") {
  std::atomic<int> credits{0};
  auto thread = AudioThread::start(
      open_dummy(),
      {.max_packets = 4, .player = {.queue_target_us = 20'000}, .credit = [&credits](Credit) { ++credits; }});
  REQUIRE(thread);
  const auto clip = encode_sine({.seconds = 1.0});
  REQUIRE((*thread)->post(AudioTrack{clip.codec}));
  std::size_t sent = 0;
  while (sent < clip.packets.size()) {
    AudioPacket packet = clip.packets[sent];
    if (!(*thread)->push_packet(std::move(packet))) break;
    ++sent;
  }
  // The device is paused: the bound and one decoded packet, then nothing more.
  CHECK(sent >= 4);
  CHECK(sent < 12);

  // During the pause, the thread decodes a packet and can return a credit while the loop is still filling the
  // bound: that credit is already consumed. The producer retries at each credit (one credit too many only
  // costs a retry); a credit returned after the read must let the packet through.
  REQUIRE((*thread)->post(Command{cmd::Play{}}));
  int seen = 0;
  bool pushed = false;
  for (int tries = 0; tries < 8 && !pushed; ++tries) {
    REQUIRE(eventually([&] { return credits.load() > seen; }));
    seen = credits.load();
    AudioPacket next = clip.packets[sent];
    pushed = (*thread)->push_packet(std::move(next));
  }
  CHECK(pushed);
}

TEST_CASE("AudioThread : réglages refusés hors bornes, signalés à l'OSD", "[audio][thread][sdl]") {
  const auto no_packets = AudioThread::start(open_dummy(), {.max_packets = 0});
  REQUIRE_FALSE(no_packets);
  CHECK(no_packets.error().code == RefusalCode::FieldOutOfRange);
  const auto tiny_queue = AudioThread::start(open_dummy(), {.player = {.queue_target_us = 1'000}});
  REQUIRE_FALSE(tiny_queue);
  CHECK(tiny_queue.error().code == RefusalCode::FieldOutOfRange);
  const auto no_output = AudioThread::start(nullptr, {});
  REQUIRE_FALSE(no_output);
  CHECK(no_output.error().code == RefusalCode::AudioDeviceUnavailable);

  std::atomic<int> refusals{0};
  auto thread =
      AudioThread::start(open_dummy(), {.refused = [&refusals](const kirari::Refusal&) { ++refusals; }});
  REQUIRE(thread);
  REQUIRE((*thread)->post(Command{cmd::SetVolume{.gain = 2.5F}}));
  REQUIRE((*thread)->post(AudioTrack{.codec = {.codec = "inexistant"}}));
  CHECK(eventually([&] { return refusals.load() == 2; }));
}

TEST_CASE("AudioThread : l'arrêt par stop_token est immédiat, même en pleine lecture",
          "[audio][thread][sdl]") {
  auto thread = AudioThread::start(open_dummy(), {});
  REQUIRE(thread);
  const auto clip = encode_sine({.seconds = 1.0});
  REQUIRE((*thread)->post(AudioTrack{clip.codec}));
  for (AudioPacket packet : clip.packets) REQUIRE((*thread)->push_packet(std::move(packet)));
  REQUIRE((*thread)->post(Command{cmd::Play{}}));
  std::this_thread::sleep_for(50ms);
  const auto before = std::chrono::steady_clock::now();
  thread->reset();
  CHECK(std::chrono::steady_clock::now() - before < 500ms);
}
