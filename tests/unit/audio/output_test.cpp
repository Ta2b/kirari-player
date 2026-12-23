#include "audio/output.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include <SDL3/SDL_audio.h>
#include <SDL3/SDL_events.h>
#include <SDL3/SDL_hints.h>
#include <catch2/catch_test_macros.hpp>

#include "../../support/eventually.h"
#include "../../support/scratch_dir.h"
#include "core/clock.h"
#include "dummy_audio.h"
#include "fake_sink.h"

using kirari::host_now_us;
using kirari::RefusalCode;
using namespace kirari::audio;
using kirari::audio::test::FakeSink;
using kirari::audio::test::use_dummy_audio;
using namespace std::chrono_literals;

namespace {

std::vector<float> frames_of(std::int64_t frames, int channels, float value = 0.25F) {
  return std::vector<float>(static_cast<std::size_t>(frames * channels), value);
}

std::unique_ptr<AudioOutput> open_dummy() {
  use_dummy_audio();
  auto output = AudioOutput::open_sdl({.sample_rate = 48'000, .channels = 2});
  REQUIRE(output);
  return std::move(*output);
}

}  // namespace

TEST_CASE("AudioOutput: position = pushed - queued - device buffer, delay included", "[audio][output]") {
  auto sink = std::make_unique<FakeSink>(PcmFormat{.sample_rate = 48'000, .channels = 2}, 480);
  FakeSink& fake = *sink;
  AudioOutput output(std::move(sink));
  REQUIRE(output.push(2'000'000, frames_of(4'800, 2)));
  CHECK(output.queued_us() == 100'000);
  output.resume();
  const DeviceReading reading = fake.play(2'400, host_now_us());
  CHECK(output.queued_us() == 50'000);
  CHECK(output.position(reading) == 2'040'000);  // (2400 - 480) frames heard
  REQUIRE(output.set_delay(150'000));
  CHECK(output.position(reading) == 2'190'000);
  REQUIRE(output.set_delay(-150'000));
  CHECK(output.position(reading) == 1'890'000);
}

TEST_CASE("AudioOutput: delay outside ±10 s refused, the old one stays", "[audio][output]") {
  AudioOutput output(std::make_unique<FakeSink>(PcmFormat{}));
  REQUIRE(output.set_delay(10'000'000));
  const auto refused = output.set_delay(10'000'001);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
  CHECK(output.delay_us() == 10'000'000);
  CHECK_FALSE(output.set_delay(-10'000'001));
}

TEST_CASE("AudioOutput: a padding silence gives no position", "[audio][output]") {
  auto sink = std::make_unique<FakeSink>(PcmFormat{.sample_rate = 48'000, .channels = 2});
  FakeSink& fake = *sink;
  AudioOutput output(std::move(sink));
  REQUIRE(output.push_silence(480));
  REQUIRE(output.push(1'000'000, frames_of(4'800, 2)));
  output.resume();
  CHECK_FALSE(output.position(fake.play(240, host_now_us())));
  CHECK(output.position(fake.play(720, host_now_us())) == 1'010'000);
  CHECK(fake.data()[0] == 0.0F);
  CHECK(fake.data()[480 * 2] == 0.25F);
}

TEST_CASE("AudioOutput: after a flush, a measurement from before is stale", "[audio][output]") {
  auto sink = std::make_unique<FakeSink>(PcmFormat{.sample_rate = 48'000, .channels = 2});
  FakeSink& fake = *sink;
  AudioOutput output(std::move(sink));
  output.resume();
  REQUIRE(output.push(0, frames_of(4'800, 2)));
  const DeviceReading stale = fake.play(1'000, host_now_us());
  output.clear();
  CHECK(fake.clears() == 1);
  CHECK(output.queued_us() == 0);
  REQUIRE(output.push(9'000'000, frames_of(4'800, 2)));
  CHECK_FALSE(output.position(stale));
  CHECK(output.position(fake.play(480, host_now_us())) == 9'010'000);
}

TEST_CASE("AudioOutput: take_back returns the audio not yet consumed, without the silence",
          "[audio][output]") {
  auto sink = std::make_unique<FakeSink>(PcmFormat{.sample_rate = 48'000, .channels = 2});
  FakeSink& fake = *sink;
  AudioOutput output(std::move(sink));
  output.resume();
  REQUIRE(output.push_silence(480));
  REQUIRE(output.push(0, frames_of(4'800, 2, 0.5F)));
  REQUIRE(output.push(100'000, frames_of(4'800, 2, 0.75F)));
  fake.play(480 + 2'400, host_now_us());  // the silence and half of the first block
  const std::vector<PcmBlock> back = output.take_back();
  REQUIRE(back.size() == 2);
  CHECK(back[0].pts_us == 50'000);
  CHECK(back[0].frames() == 2'400);
  CHECK(back[0].samples.front() == 0.5F);
  CHECK(back[1].pts_us == 100'000);
  CHECK(back[1].frames() == 4'800);
  CHECK(output.queued_us() == 0);
  CHECK(output.take_back().empty());
}

TEST_CASE("AudioOutput: volume from 0 to 2 and ratio within 0.125%, otherwise refused", "[audio][output]") {
  auto sink = std::make_unique<FakeSink>(PcmFormat{});
  FakeSink& fake = *sink;
  AudioOutput output(std::move(sink));
  REQUIRE(output.set_volume(1.5F));
  CHECK(fake.gain() == 1.5F);
  CHECK(output.set_volume(0.0F));
  CHECK(output.set_volume(2.0F));
  for (const float bad : {2.01F, -0.1F, std::numeric_limits<float>::quiet_NaN()}) {
    const auto refused = output.set_volume(bad);
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
  }
  CHECK(fake.gain() == 2.0F);

  CHECK(output.set_ratio(1.0 + limits::kMaxDriftCorrection));
  CHECK(output.set_ratio(1.0 - limits::kMaxDriftCorrection));
  REQUIRE(output.set_ratio(1.001));
  CHECK(fake.ratio() == 1.001);
  CHECK_FALSE(output.set_ratio(1.002));
  CHECK_FALSE(output.set_ratio(0.998));
  CHECK(output.ratio() == 1.001);
}

TEST_CASE("SDL AudioOutput: opening of the dummy driver at the requested or preferred format",
          "[audio][output][sdl]") {
  use_dummy_audio();
  auto preferred = AudioOutput::open_sdl();
  REQUIRE(preferred);
  CHECK(checked((*preferred)->format()));
  CHECK((*preferred)->paused());
  auto exact = AudioOutput::open_sdl({.sample_rate = 48'000, .channels = 6});
  REQUIRE(exact);
  CHECK((*exact)->format() == PcmFormat{.sample_rate = 48'000, .channels = 6});
  const auto refused = AudioOutput::open_sdl({.sample_rate = 48'000, .channels = 9});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
}

// No audio driver starts at launch. The output opens anyway, dormant, in the requested format; when a driver
// becomes available, reopen_default() wakes it without restarting anything.
TEST_CASE("SDL AudioOutput: without a driver at launch, the dormant output wakes up later",
          "[audio][output][sdl]") {
  SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, "not-a-driver", SDL_HINT_OVERRIDE);
  auto opened = AudioOutput::open_sdl({.sample_rate = 48'000, .channels = 2});
  REQUIRE(opened);
  AudioOutput& output = **opened;
  CHECK_FALSE(output.ready());
  CHECK(output.format() == PcmFormat{.sample_rate = 48'000, .channels = 2});
  CHECK(output.paused());
  CHECK(output.queued_us() == 0);
  CHECK(output.latency_us() == 0);
  CHECK_FALSE(output.push(0, frames_of(480, 2)));  // a dormant queue refuses, it does not crash
  CHECK(output.set_volume(0.5F));
  CHECK(output.volume() == 0.5F);
  CHECK(output.set_ratio(1.001));
  output.pause();
  output.resume();
  output.clear();
  CHECK(output.take_back().empty());
  CHECK_FALSE(output.reopen_default());  // still no driver

  use_dummy_audio();  // the driver arrives
  const auto woken = output.reopen_default();
  REQUIRE(woken);
  CHECK(output.ready());
  CHECK(output.volume() == 0.5F);  // the settings set during sleep are taken back
  CHECK(output.ratio() == 1.001);
  REQUIRE(output.push(1'000'000, frames_of(4'800, 2)));
  output.resume();
  CHECK(kirari::test::eventually([&] { return output.queued_us() < 100'000; }));  // the new queue plays
}

TEST_CASE("SDL AudioOutput: the position follows the device, pause stops it", "[audio][output][sdl]") {
  const auto output = open_dummy();
  REQUIRE(output->push(1'000'000, frames_of(48'000, 2)));
  std::this_thread::sleep_for(50ms);
  CHECK(output->queued_us() == 1'000'000);  // paused, nothing leaves

  const std::int64_t start = host_now_us();
  output->resume();
  // Until the device has consumed 100 ms, however late the dummy driver starts on a loaded runner.
  DeviceReading reading{};
  REQUIRE(kirari::test::eventually([&] {
    reading = output->reading();
    return frames_to_us(reading.consumed_frames, 48'000) > 100'000;
  }));
  const std::int64_t consumed_us = frames_to_us(reading.consumed_frames, 48'000);
  CHECK(consumed_us < reading.host_us - start + 50'000);  // one buffer ahead at most
  const auto heard = output->position(reading);
  REQUIRE(heard);
  CHECK(std::abs(*heard - (1'000'000 + consumed_us - output->latency_us())) <= 1);

  output->pause();
  std::this_thread::sleep_for(50ms);
  const std::int64_t paused_at = output->reading().consumed_frames;
  std::this_thread::sleep_for(150ms);
  CHECK(output->reading().consumed_frames == paused_at);
}

// Released, the device no longer runs; the queue waits as it is, and the resume goes on from the same frame.
TEST_CASE("SDL AudioOutput: a released device is taken back without losing a frame", "[audio][output][sdl]") {
  const auto output = open_dummy();
  int removed = 0;
  output->on_removed([&removed] { ++removed; });
  REQUIRE(output->set_volume(0.5F));
  REQUIRE(output->set_ratio(1.001));
  REQUIRE(output->push(1'000'000, frames_of(48'000, 2)));
  output->resume();
  REQUIRE(kirari::test::eventually([&] { return output->queued_us() < 950'000; }));
  output->release();  // playing: kept
  CHECK(output->latency_us() > 0);
  output->pause();
  std::this_thread::sleep_for(100ms);
  const std::int64_t consumed = output->reading().consumed_frames;
  const std::int64_t opened_latency = output->latency_us();
  CHECK(opened_latency > 0);

  output->release();
  CHECK(output->latency_us() == 0);  // no device any more
  CHECK(output->ready());
  CHECK(output->reading().consumed_frames == consumed);
  REQUIRE(output->push(2'000'000, frames_of(4'800, 2)));  // the queue still takes sound
  CHECK(output->pushed_frames() == 52'800);
  std::this_thread::sleep_for(50ms);
  CHECK(output->reading().consumed_frames == consumed);

  DeviceReading first{};
  std::mutex mutex;
  bool read = false;
  output->on_demand([&](const DeviceReading& reading) {
    const std::scoped_lock lock(mutex);
    if (!std::exchange(read, true)) first = reading;
  });
  output->resume();
  REQUIRE(kirari::test::eventually([&] { return output->reading().consumed_frames > consumed; }));
  output->on_demand({});
  CHECK(output->latency_us() == opened_latency);
  CHECK(output->volume() == 0.5F);
  CHECK(first.consumed_frames == consumed);
  const auto heard = output->position(first);
  REQUIRE(heard);
  CHECK(std::abs(*heard - (1'000'000 + frames_to_us(consumed, 48'000) - opened_latency)) <= 1);
  CHECK(removed == 0);
}

// What the device receives, written to a file by SDL's "disk" driver: a sound stopped in the middle of its
// wave is a step, heard as a click.
TEST_CASE("SDL AudioOutput: a pause and a flush do not stop the sound with a step", "[audio][output][sdl]") {
  const kirari::test::ScratchDir folder("audio-output");
  const std::filesystem::path file = folder / "heard.raw";
  SDL_SetHint(SDL_HINT_AUDIO_DISK_OUTPUT_FILE, file.string().c_str());
  SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, "disk", SDL_HINT_OVERRIDE);
  constexpr float kStep = 0.35F * 0.013F;  // at most, from one frame to the next
  std::vector<float> wave(std::size_t{96'000} * 2);
  for (std::size_t i = 0; i < wave.size(); ++i)
    wave[i] = 0.35F * std::sin(static_cast<float>(i / 2) * 0.013F);
  {
    auto opened = AudioOutput::open_sdl({.sample_rate = 48'000, .channels = 2});
    REQUIRE(opened);
    AudioOutput& output = **opened;
    REQUIRE(output.push(0, wave));
    const auto play_on = [&](std::int64_t frames) {
      const std::int64_t from = output.reading().consumed_frames;
      REQUIRE(kirari::test::eventually([&] { return output.reading().consumed_frames >= from + frames; }));
    };
    output.resume();
    play_on(4'800);
    output.pause();
    std::this_thread::sleep_for(100ms);
    output.resume();
    play_on(4'800);
    output.clear();
    std::this_thread::sleep_for(100ms);
  }
  SDL_ResetHint(SDL_HINT_AUDIO_DISK_OUTPUT_FILE);
  use_dummy_audio();

  std::ifstream in(file, std::ios::binary);
  std::vector<float> heard(std::filesystem::file_size(file) / sizeof(float));
  in.read(reinterpret_cast<char*>(heard.data()), static_cast<std::streamsize>(heard.size() * sizeof(float)));
  float loudest = 0.0F;
  float worst = 0.0F;
  for (std::size_t i = 2; i < heard.size(); i += 2) {
    loudest = std::max(loudest, std::abs(heard[i]));
    worst = std::max(worst, std::abs(heard[i] - heard[i - 2]));
  }
  CHECK(loudest > 0.3F);
  CHECK(worst < 1.5F * kStep);
}

TEST_CASE("SDL AudioOutput: the device calls back at each request, consistent measurement",
          "[audio][output][sdl]") {
  const auto output = open_dummy();
  std::mutex mutex;
  std::vector<DeviceReading> readings;
  output->on_demand([&](const DeviceReading& reading) {
    const std::scoped_lock lock(mutex);
    readings.push_back(reading);
  });
  REQUIRE(output->push(0, frames_of(24'000, 2)));
  output->resume();
  REQUIRE(kirari::test::eventually([&] {
    const std::scoped_lock lock(mutex);
    return readings.size() >= 3;
  }));
  output->on_demand({});
  const std::int64_t pushed = output->pushed_frames();

  const std::scoped_lock lock(mutex);
  REQUIRE(readings.size() >= 3);
  for (std::size_t i = 1; i < readings.size(); ++i) {
    CHECK(readings[i].consumed_frames >= readings[i - 1].consumed_frames);
    CHECK(readings[i].host_us >= readings[i - 1].host_us);
  }
  CHECK(readings.back().consumed_frames <= pushed);
}

TEST_CASE("SDL AudioOutput: volume read back in the SDL queue, flush on seek", "[audio][output][sdl]") {
  const auto output = open_dummy();
  REQUIRE(output->set_volume(0.5F));
  CHECK(output->volume() == 0.5F);
  REQUIRE(output->set_ratio(1.00125));
  REQUIRE(output->push(0, frames_of(48'000, 2)));
  CHECK(output->queued_us() == 1'000'000);
  output->clear();
  CHECK(output->queued_us() == 0);
  CHECK(output->pushed_frames() == 48'000);  // the indices do not go back
}

// A 5.1 queue reopened on a stereo device: the queue takes its channels, and what was not heard is mixed by
// libswresample, levels kept, instead of SDL's normalized matrix (front left −10.6 dB) (F31-02).
TEST_CASE("AudioOutput: reopened on a stereo device, the queue follows", "[audio][output]") {
  auto sink = std::make_unique<FakeSink>(PcmFormat{.sample_rate = 48'000, .channels = 6});
  FakeSink& fake = *sink;
  AudioOutput output(std::move(sink));
  std::vector<float> front_left(static_cast<std::size_t>(4'800) * 6, 0.0F);
  for (std::size_t i = 0; i < front_left.size(); i += 6) front_left[i] = 0.5F;
  REQUIRE(output.push(0, front_left));
  fake.set_next_channels(2);
  const auto back = output.reopen_default();
  REQUIRE(back);
  CHECK(output.format().channels == 2);
  REQUIRE(back->size() == 1);
  CHECK(back->front().channels == 2);
  CHECK(back->front().frames() == 4'800);
  CHECK(std::abs(back->front().samples.at(200) - 0.5F) < 0.01F);  // left, at its level
  CHECK(std::abs(back->front().samples.at(201)) < 0.01F);
}

// SDL_EVENT_AUDIO_DEVICE_FORMAT_CHANGED comes for the physical device and for each logical one opened on it:
// only the queue's own counts.
TEST_CASE("SDL AudioOutput: told when the format of its own device changes", "[audio][output][sdl]") {
  const auto output = open_dummy();
  int told = 0;
  output->on_reformatted([&told] { ++told; });
  // SDL numbers devices upwards: this one, opened after the queue, bounds the search for the queue's.
  const SDL_AudioDeviceID other = SDL_OpenAudioDevice(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, nullptr);
  REQUIRE(other != 0);
  const auto announce = [](SDL_AudioDeviceID id) {
    SDL_Event event{};
    event.type = SDL_EVENT_AUDIO_DEVICE_FORMAT_CHANGED;
    event.adevice.which = id;
    SDL_PushEvent(&event);
  };
  announce(other);
  CHECK(told == 0);
  for (SDL_AudioDeviceID id = 1; id < other; ++id) announce(id);
  CHECK(told == 1);
  SDL_CloseAudioDevice(other);
  SDL_FlushEvents(SDL_EVENT_AUDIO_DEVICE_ADDED, SDL_EVENT_AUDIO_DEVICE_FORMAT_CHANGED);
}
