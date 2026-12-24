// AudioPlayer on a simulated device, audio master (the common case): queue, epochs, seek, settings and
// published clock. Host master (alignment) is in sync_test.cpp.
#include "audio/player.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

#include <catch2/catch_test_macros.hpp>

#include "rig.h"

using kirari::ClockSnapshot;
using kirari::Command;
using kirari::Flush;
using kirari::RefusalCode;
using namespace kirari::audio;
using kirari::audio::test::encode_sine;
using kirari::audio::test::EncodedClip;
using kirari::audio::test::kLatency;
using kirari::audio::test::Rig;
namespace cmd = kirari::cmd;

TEST_CASE("AudioPlayer: audio master, the clock publishes the heard position", "[audio][player]") {
  Rig rig;
  rig.feed(encode_sine({.seconds = 1.0, .start_us = 2'000'000}));
  const ClockSnapshot before = rig.clock();  // known before being heard, stopped
  CHECK(before.valid);
  CHECK(before.rate == 0.0);
  CHECK(before.media_us == 2'000'000);

  rig.player->handle(Command{cmd::Play{}});
  CHECK_FALSE(rig.fake->paused());
  const std::int64_t t = rig.now_us() + 100'000;
  rig.player->handle(rig.fake->play(4'800, t));
  const ClockSnapshot now = rig.clock();
  CHECK(now.rate == 1.0);
  CHECK(now.host_us == t);
  CHECK(now.media_us == 2'000'000 + frames_to_us(4'800 - kLatency, 48'000));
  CHECK(now.media_at(t + 50'000) == now.media_us + 50'000);
}

TEST_CASE("AudioPlayer: the delay shifts the audio clock, right away", "[audio][player]") {
  Rig rig;
  rig.feed(encode_sine({.seconds = 1.0}));
  rig.player->handle(Command{cmd::Play{}});
  const std::int64_t t = rig.now_us() + 100'000;
  rig.player->handle(rig.fake->play(4'800, t));
  const std::int64_t heard = rig.clock().media_us;

  rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = 100'000}});
  CHECK(rig.clock().media_us == heard + 100'000);
  rig.player->handle(rig.fake->play(4'800, t + 100'000));
  CHECK(rig.clock().media_us == frames_to_us(9'600 - kLatency, 48'000) + 100'000);

  rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = 20'000'000}});
  REQUIRE(rig.refusals.size() == 1);
  CHECK(rig.refusals[0].code == RefusalCode::FieldOutOfRange);
  CHECK(rig.player->output().delay_us() == 100'000);
}

TEST_CASE("AudioPlayer: pause stops the device and the clock", "[audio][player]") {
  Rig rig;
  rig.feed(encode_sine({.seconds = 1.0}));
  const std::int64_t t0 = rig.now_us();
  rig.player->handle(Command{cmd::TogglePause{}});
  rig.player->handle(rig.fake->play(4'800, t0 + 100'000));
  rig.player->handle(Command{cmd::Pause{}});
  CHECK(rig.fake->paused());
  const ClockSnapshot paused = rig.clock();
  CHECK(paused.rate == 0.0);
  CHECK(paused.media_us == frames_to_us(4'800 - kLatency, 48'000));
  CHECK(paused.media_at(paused.host_us + 5'000'000) == paused.media_us);
  rig.player->handle(rig.fake->play(4'800, t0 + 5'000'000));  // nothing plays when paused
  CHECK(rig.clock().media_us == paused.media_us);

  // On resume, the clock waits for the device to play, then starts again from where it was.
  rig.player->handle(Command{cmd::TogglePause{}});
  CHECK_FALSE(rig.fake->paused());
  CHECK(rig.clock().rate == 0.0);
  rig.player->handle(rig.fake->play(0, t0 + 5'030'000));  // device startup
  CHECK(rig.clock().rate == 1.0);
  CHECK(rig.clock().media_us == paused.media_us);
  rig.player->handle(rig.fake->play(480, t0 + 5'040'000));
  CHECK(rig.clock().media_us == paused.media_us + 10'000);
}

// An open output, even paused, keeps the computer from going to sleep: a long pause gives it back to the
// system, and the resume starts again at the frame where the sound stopped.
TEST_CASE("AudioPlayer: a long pause releases the device", "[audio][player]") {
  Rig rig(PlayerConfig{.pause_release_us = 10'000'000});
  rig.feed(encode_sine({.seconds = 2.0}));
  const std::int64_t t0 = rig.now_us();
  rig.player->handle(Command{cmd::Play{}});
  rig.player->handle(rig.fake->play(4'800, t0 + 100'000));
  rig.player->handle(Command{cmd::Pause{}});
  const ClockSnapshot paused = rig.clock();
  const std::int64_t queued = rig.queued_us();
  CHECK(rig.player->release_idle() == 10'000'000);
  const auto resume = [&](std::int64_t at) {
    rig.player->handle(Command{cmd::Play{}});
    rig.player->handle(rig.fake->play(0, at));
    CHECK(rig.clock().valid);
    CHECK(rig.clock().rate == 1.0);
    CHECK(rig.clock().media_us == paused.media_us);  // neither lost nor played twice
    CHECK(rig.refusals.empty());
    CHECK_FALSE(rig.player->release_idle());  // playing: nothing to give back
  };

  SECTION("a short pause changes nothing") {
    rig.fake->play(0, t0 + 9'100'000);
    CHECK(rig.player->release_idle() == 1'000'000);
    CHECK_FALSE(rig.fake->released());
    resume(t0 + 9'200'000);
    CHECK(rig.fake->releases() == 0);
  }
  SECTION("a long one, then the resume") {
    rig.fake->play(0, t0 + 10'100'000);
    CHECK_FALSE(rig.player->release_idle());  // nothing more to wait for
    CHECK(rig.fake->released());
    CHECK_FALSE(rig.player->release_idle());
    CHECK(rig.fake->releases() == 1);
    CHECK(rig.queued_us() == queued);
    resume(t0 + 60'000'000);
    CHECK_FALSE(rig.fake->released());
    CHECK(rig.fake->reopens() == 0);
    // The next pause has its own delay.
    rig.player->handle(Command{cmd::Pause{}});
    CHECK(rig.player->release_idle() == 10'000'000);
  }
  SECTION("a long one, then the resume on an output with other channels") {
    rig.fake->play(0, t0 + 10'100'000);
    CHECK_FALSE(rig.player->release_idle());
    rig.fake->set_next_channels(6);
    rig.player->handle(Command{cmd::Play{}});
    CHECK(rig.player->output().format().channels == 6);
    CHECK_FALSE(rig.fake->paused());
    CHECK(rig.fake->taken_back() == 1);
    CHECK(rig.fake->in_place_reopens() == 1);
    // A new queue: from the first frame the device had not consumed.
    rig.player->handle(rig.fake->play(kLatency, t0 + 60'000'000));
    CHECK(rig.clock().rate == 1.0);
    CHECK(rig.clock().media_us == paused.media_us + frames_to_us(kLatency, 48'000));
    CHECK(rig.refusals.empty());
    // The next pause has its own delay.
    rig.player->handle(Command{cmd::Pause{}});
    CHECK(rig.player->release_idle() == 10'000'000);
  }
  SECTION("a seek during the long pause") {
    rig.fake->play(0, t0 + 10'100'000);
    CHECK_FALSE(rig.player->release_idle());
    rig.player->handle(kirari::Flush{.epoch = 1});
    for (AudioPacket packet : encode_sine({.seconds = 1.0, .start_us = 30'000'000, .epoch = 1}).packets)
      rig.player->handle(std::move(packet));
    CHECK(rig.fake->released());  // the device is not taken back for a seek
    CHECK(rig.clock().valid);     // the image already knows where the sound starts again
    CHECK(rig.clock().media_us == 30'000'000);
    rig.player->handle(Command{cmd::Play{}});
    rig.player->handle(rig.fake->play(4'800, t0 + 60'000'000));
    CHECK(rig.clock().media_us == 30'000'000 + frames_to_us(4'800 - kLatency, 48'000));
  }
  SECTION("the device gone at the resume") {
    bool removed = false;
    rig.fake->on_removed([&removed] { removed = true; });
    rig.fake->play(0, t0 + 10'100'000);
    CHECK_FALSE(rig.player->release_idle());
    rig.fake->set_missing(true);
    rig.player->handle(Command{cmd::Play{}});
    REQUIRE(removed);
    rig.player->handle(DeviceRemoved{});  // the thread passes it on
    CHECK(rig.fake->reopens() == 1);
    CHECK_FALSE(rig.fake->paused());
    rig.player->handle(rig.fake->play(kLatency, t0 + 60'000'000));
    CHECK(rig.clock().media_us == paused.media_us + frames_to_us(kLatency, 48'000));
  }
}

TEST_CASE("AudioPlayer: opened paused, the device is released too, a missing one is not",
          "[audio][player][startup]") {
  Rig rig(PlayerConfig{.pause_release_us = 10'000'000});  // never played: opened on a paused image
  const std::int64_t t0 = rig.now_us();
  CHECK(rig.player->release_idle() == 10'000'000);
  rig.fake->play(0, t0 + 10'000'000);
  CHECK_FALSE(rig.player->release_idle());
  CHECK(rig.fake->released());
  // The chosen device comes back during the pause: the queue moves to it, then gives it back in its turn.
  rig.fake->set_chosen_available(true);
  rig.player->handle(DeviceReturned{});
  CHECK_FALSE(rig.fake->released());
  CHECK(rig.player->release_idle() == 10'000'000);
  rig.fake->play(0, t0 + 20'000'000);
  CHECK_FALSE(rig.player->release_idle());
  CHECK(rig.fake->released());

  Rig lost(PlayerConfig{.reopen_retry_us = 3'600'000'000, .pause_release_us = 0}, {}, kLatency,
           /*dormant=*/true);
  CHECK_FALSE(lost.player->release_idle());
  CHECK(lost.fake->releases() == 0);
}

// The system's default output changes under the queue. On Linux, SDL opens the new one with the queue's
// channels and reports nothing: a 5.1 amplifier would only get the two channels of the headphones before it.
TEST_CASE("AudioPlayer: the queue takes the channels of the new default output", "[audio][player]") {
  Rig rig;
  rig.feed(encode_sine({.seconds = 4.0}));
  const std::int64_t t0 = rig.now_us();
  rig.player->handle(Command{cmd::Play{}});
  std::int64_t t = t0;
  std::int64_t last = 0;
  const auto play_for = [&](int buffers) {
    for (int k = 0; k < buffers; ++k) {
      t += 10'000;
      rig.player->handle(rig.fake->play(480, t));
      CHECK(rig.clock().media_at(t) >= last);
      last = rig.clock().media_at(t);
    }
  };
  play_for(150);
  CHECK(rig.player->output().format().channels == 2);

  rig.fake->set_next_channels(6);
  rig.fake->move();
  play_for(110);  // looked at every second, not at each request of the device
  CHECK(rig.fake->in_place_reopens() == 1);
  CHECK(rig.player->output().format().channels == 6);
  CHECK_FALSE(rig.fake->paused());
  CHECK(rig.refusals.empty());  // no device was lost
  // 260 buffers of 10 ms, less the device's: the sound neither jumped nor started again.
  CHECK(std::abs(last - 2'590'000) <= 20'000);

  rig.fake->move();  // another one with the same channels: the queue is kept
  play_for(110);
  CHECK(rig.fake->in_place_reopens() == 1);
}

TEST_CASE("AudioPlayer: the audio clock does not go back when the device is slow to start",
          "[audio][player]") {
  Rig rig;
  rig.feed(encode_sine({.seconds = 1.0, .start_us = 4'000'000}));
  const std::int64_t t0 = rig.now_us();
  rig.player->handle(Command{cmd::Play{}});
  std::int64_t last = rig.clock().media_at(t0);
  // The device takes 30 ms to pull its first frames, then plays 10 ms every 10 ms.
  rig.player->handle(rig.fake->play(0, t0 + 30'000));
  for (std::int64_t k = 1; k <= 20; ++k) {
    const std::int64_t host = t0 + 30'000 + k * 10'000;
    const std::int64_t before = rig.clock().media_at(host);
    rig.player->handle(rig.fake->play(480, host));
    const std::int64_t after = rig.clock().media_at(host);
    CHECK(after >= before);
    CHECK(after >= last);
    last = after;
  }
  CHECK(last == 4'000'000 + 190'000);  // 20 × 10 ms played, minus the 10 ms buffer
}

TEST_CASE("AudioPlayer: a delay set before the first packet, negative or not, lets the clock run",
          "[audio][player]") {
  for (const std::int64_t delay_us : {std::int64_t{-300'000}, std::int64_t{300'000}}) {
    CAPTURE(delay_us);
    const std::int64_t start_us = std::min<std::int64_t>(delay_us, 0);  // a positive delay is a silence
    Rig rig;
    rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = delay_us}});  // as at the start of playback
    rig.feed(encode_sine({.seconds = 1.0}));
    CHECK(rig.clock().valid);
    CHECK(rig.clock().media_us == start_us);
    rig.player->handle(Command{cmd::Play{}});
    const std::int64_t t0 = rig.now_us();
    rig.player->handle(rig.fake->play(0, t0 + 30'000));  // device startup
    for (std::int64_t k = 1; k <= 10; ++k) rig.player->handle(rig.fake->play(480, t0 + 30'000 + k * 10'000));
    const ClockSnapshot now = rig.clock();
    CHECK(now.valid);
    CHECK(now.rate == 1.0);
    CHECK(now.media_us == start_us + 90'000);  // 10 × 10 ms played, minus the 10 ms buffer
  }
}

TEST_CASE("AudioPlayer: a positive delay starts with silence, the clock where playback starts",
          "[audio][player]") {
  // At opening or after a fast seek the first sound is the start; an exact seek gives its target.
  for (const std::int64_t target_us : {std::int64_t{0}, std::int64_t{300'000}}) {
    CAPTURE(target_us);
    Rig rig;
    rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = 500'000}});
    auto clip = encode_sine({.seconds = 1.0});
    if (target_us > 0) clip.packets.front().discard_before_us = target_us;
    rig.feed(clip);
    CHECK(rig.clock().media_us == target_us);
    const std::span<const float> pushed = rig.fake->data();
    REQUIRE(pushed.size() > 24'000 * 2);
    const auto heard = std::ranges::find_if(pushed, [](float sample) { return sample != 0.0F; });
    CHECK(std::abs((heard - pushed.begin()) / 2 - 24'000) < 48);  // 500 ms at 48 kHz, within 1 ms
    rig.player->handle(Command{cmd::Play{}});
    const std::int64_t t0 = rig.now_us();
    for (std::int64_t k = 0; k <= 60; ++k) {
      rig.player->handle(rig.fake->play(k == 0 ? 0 : 480, t0 + 30'000 + k * 10'000));
      const std::int64_t expected = target_us + std::max<std::int64_t>(k * 10'000 - 10'000, 0);
      CHECK(std::abs(rig.clock().media_us - expected) <= 25);  // a frame at 48 kHz is 21 µs
    }
  }
}

TEST_CASE("AudioPlayer: a track that starts after the target of a seek does not move the clock",
          "[audio][player]") {
  Rig rig;
  auto clip = encode_sine({.seconds = 1.0, .start_us = 2'350'000});
  clip.packets.front().discard_before_us = 2'000'000;
  rig.feed(clip);
  CHECK(std::abs(rig.clock().media_us - 2'000'000) <= 25);
}

TEST_CASE("AudioPlayer: an output found again does not go back to the target of the seek",
          "[audio][player]") {
  Rig rig({.reopen_retry_us = 0}, {}, kLatency, true);  // no output yet
  rig.fake->fail_reopens(1);
  rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = 500'000}});
  auto clip = encode_sine({.seconds = 1.0, .start_us = 3'000'000});
  rig.player->handle(AudioTrack{clip.codec});
  for (AudioPacket packet : clip.packets) {
    packet.discard_before_us = 1'000'000;
    rig.player->handle(std::move(packet));
  }
  REQUIRE(rig.clock().valid);
  CHECK(rig.clock().media_us >= 3'000'000);
}

TEST_CASE("AudioPlayer: the queue stays at its target, the packets wait their turn", "[audio][player]") {
  Rig rig({.queue_target_us = 50'000});
  const auto clip = encode_sine({.seconds = 1.0});
  rig.feed(clip);
  CHECK(rig.queued_us() >= 50'000);
  CHECK(rig.queued_us() < 50'000 + 21'334);  // one packet of 1024 frames at most beyond
  CHECK(rig.player->held_packets() + rig.released == clip.packets.size());
  CHECK(rig.player->held_packets() > 30);

  rig.player->handle(Command{cmd::Play{}});
  const std::size_t released = rig.released;
  rig.player->handle(rig.fake->play(4'800, rig.now_us() + 100'000));
  CHECK(rig.released > released);  // the freed room let other packets in
  CHECK(rig.queued_us() >= 50'000);
}

TEST_CASE("AudioPlayer: Flush drops the past epoch and gives back every place", "[audio][player]") {
  Rig rig;
  const auto clip = encode_sine({.seconds = 1.0});
  rig.feed(clip);
  REQUIRE(rig.player->held_packets() > 0);
  rig.player->handle(Flush{.epoch = 1});
  CHECK(rig.player->held_packets() == 0);
  CHECK(rig.released == clip.packets.size());
  CHECK(rig.fake->clears() == 1);
  CHECK(rig.queued_us() == 0);
  CHECK_FALSE(rig.clock().valid);
  CHECK(rig.clock().epoch == 1);

  AudioPacket late = clip.packets.at(5);  // epoch 0, arrived after the Flush
  rig.player->handle(std::move(late));
  CHECK(rig.queued_us() == 0);
  CHECK(rig.released == clip.packets.size() + 1);

  for (AudioPacket packet : encode_sine({.seconds = 0.2, .start_us = 30'000'000, .epoch = 1}).packets) {
    rig.player->handle(std::move(packet));
  }
  CHECK(rig.queued_us() > 0);
  CHECK(rig.clock().valid);
  CHECK(rig.clock().media_us == 30'000'000);
}

TEST_CASE("AudioPlayer: packets ahead of their Flush open the epoch", "[audio][player]") {
  Rig rig;
  rig.feed(encode_sine({.seconds = 0.5}));
  for (AudioPacket packet : encode_sine({.seconds = 0.5, .start_us = 10'000'000, .epoch = 2}).packets) {
    rig.player->handle(std::move(packet));
  }
  const std::int64_t queued = rig.queued_us();
  CHECK(queued > 0);
  CHECK(rig.clock().media_us == 10'000'000);
  rig.player->handle(Flush{.epoch = 2});  // already applied: drops nothing
  rig.player->handle(Flush{.epoch = 1});
  CHECK(rig.queued_us() == queued);
  CHECK(rig.fake->clears() == 1);
}

TEST_CASE("AudioPlayer: an end of stream ahead of its Flush opens the epoch", "[audio][player]") {
  Rig rig;
  const auto clip = encode_sine({.seconds = 0.5});
  rig.feed(clip);
  // Seek after the last audio packet: the source only sends the end of stream.
  rig.player->handle(EndOfStream{.epoch = 1});
  CHECK(rig.fake->clears() == 1);
  CHECK(rig.queued_us() == 0);
  CHECK(rig.player->held_packets() == 0);
  CHECK(rig.released == clip.packets.size());
  CHECK_FALSE(rig.clock().valid);
  CHECK(rig.clock().epoch == 1);
  rig.player->handle(Flush{.epoch = 1});  // already applied
  CHECK(rig.fake->clears() == 1);
  rig.player->handle(EndOfStream{.epoch = 0});  // from before the seek: ignored
  CHECK(rig.clock().epoch == 1);
}

TEST_CASE("AudioPlayer: exact seek, the samples before the target are dropped", "[audio][player]") {
  Rig rig;
  EncodedClip clip = encode_sine({.seconds = 1.0});
  clip.packets.front().discard_before_us = 250'000;
  rig.feed(clip);
  CHECK(std::abs(rig.clock().media_us - 250'000) <= 21);
  CHECK(rig.fake->pushed_frames() <= 48'000 - 12'000);
}

TEST_CASE("AudioPlayer: volume applied, or refused outside 0 to 2", "[audio][player]") {
  Rig rig;
  rig.player->handle(Command{cmd::SetVolume{.gain = 0.25F}});
  CHECK(rig.fake->gain() == 0.25F);
  for (const float bad : {3.0F, -0.5F, std::numeric_limits<float>::quiet_NaN()}) {
    rig.player->handle(Command{cmd::SetVolume{.gain = bad}});
  }
  REQUIRE(rig.refusals.size() == 3);
  for (const kirari::Refusal& refusal : rig.refusals) CHECK(refusal.code == RefusalCode::FieldOutOfRange);
  CHECK(rig.fake->gain() == 0.25F);
}

TEST_CASE("AudioPlayer: track without a decoder refused, its packets give back their place",
          "[audio][player]") {
  Rig rig;
  rig.player->handle(AudioTrack{.codec = {.codec = "nonexistent"}});
  REQUIRE(rig.refusals.size() == 1);
  CHECK(rig.refusals[0].code == RefusalCode::AudioCodecUnavailable);
  CHECK(rig.refusals[0].recoverable);  // the video plays without sound: told on screen
  rig.player->handle(AudioPacket{.data = {1, 2, 3, 4}, .pts_us = 0});
  CHECK(rig.released == 1);
  CHECK(rig.queued_us() == 0);
}

TEST_CASE("AudioPlayer: short of audio the clock waits, at the end of the track it goes on",
          "[audio][player]") {
  Rig starving;
  starving.feed(encode_sine({.seconds = 0.1}));
  starving.player->handle(Command{cmd::Play{}});
  const std::int64_t t0 = starving.now_us();
  starving.player->handle(starving.fake->play(48'000, t0 + 200'000));
  const ClockSnapshot stopped = starving.clock();
  CHECK(stopped.rate == 0.0);  // the image waits for the missing audio
  CHECK(stopped.media_us == 100'000 - frames_to_us(kLatency, 48'000));
  // The end of track arrives during the shortage: the clock starts again on the host, from where it was.
  starving.player->handle(EndOfStream{.epoch = 0});
  const DeviceReading later = starving.fake->play(480, t0 + 210'000);
  starving.player->handle(later);
  CHECK(starving.clock().rate == 1.0);
  CHECK(starving.clock().media_us == stopped.media_us);
  CHECK(starving.clock().host_us == later.host_us);

  Rig ended;
  ended.feed(encode_sine({.seconds = 0.1}));
  ended.player->handle(EndOfStream{.epoch = 0});
  ended.player->handle(Command{cmd::Play{}});
  const std::int64_t t1 = ended.now_us();
  ended.player->handle(ended.fake->play(2'400, t1 + 50'000));
  const ClockSnapshot playing = ended.clock();
  ended.player->handle(ended.fake->play(48'000, t1 + 1'050'000));
  CHECK(ended.clock().rate == 1.0);
  CHECK(ended.clock().media_us == playing.media_us);  // no more readings: the host takes over
  CHECK(ended.clock().host_us == playing.host_us);

  // Pause then resume after the end: the clock starts again on the host from the pause.
  ended.player->handle(Command{cmd::Pause{}});
  const ClockSnapshot paused = ended.clock();
  CHECK(paused.rate == 0.0);
  ended.player->handle(Command{cmd::Play{}});
  ended.player->handle(ended.fake->play(480, t1 + 3'000'000));
  CHECK(ended.clock().rate == 1.0);
  CHECK(ended.clock().media_us == paused.media_us);
}

TEST_CASE("AudioPlayer: the clock waits for the missing audio when SDL keeps a few frames of the queue",
          "[audio][player]") {
  Rig rig;
  rig.feed(encode_sine({.seconds = 0.1}));
  rig.player->handle(Command{cmd::Play{}});
  const std::int64_t t0 = rig.now_us();
  rig.player->handle(rig.fake->play(2'400, t0 + 50'000));
  CHECK(rig.clock().rate == 1.0);
  rig.player->handle(rig.fake->play(2'393, t0 + 100'000));  // 7 frames stay in the resampler
  CHECK(rig.clock().rate == 0.0);
}

TEST_CASE("AudioPlayer: dry once everything received has been played, not when the track cannot be heard",
          "[audio][player]") {
  Rig rig;
  const EncodedClip clip = encode_sine({.seconds = 0.1});
  CHECK_FALSE(rig.player->dry());  // no track open
  rig.player->handle(AudioTrack{clip.codec});
  CHECK(rig.player->dry());  // a track that starts late
  for (AudioPacket packet : clip.packets) rig.player->handle(std::move(packet));
  CHECK_FALSE(rig.player->dry());
  rig.player->handle(Command{cmd::Play{}});
  const std::int64_t t0 = rig.now_us();
  rig.player->handle(rig.fake->play(2'400, t0 + 50'000));
  CHECK_FALSE(rig.player->dry());
  rig.player->handle(rig.fake->play(2'400, t0 + 100'000));
  CHECK(rig.player->dry());
  // A packet the decoder refuses: the sound is missing, not absent.
  const EncodedClip aac = encode_sine({.encoder = "aac", .seconds = 0.1});
  rig.player->handle(AudioTrack{aac.codec});
  rig.player->handle(AudioPacket{.data = std::vector<std::uint8_t>(64, 0xFF), .pts_us = 100'000});
  CHECK_FALSE(rig.player->dry());
  // Without an output, the sound does not play at all.
  rig.player->handle(Flush{.epoch = 1});
  CHECK(rig.player->dry());
  rig.fake->fail_reopens(1);
  rig.player->handle(DeviceRemoved{});
  CHECK_FALSE(rig.player->dry());
}

TEST_CASE("AudioPlayer: the PLL filters the jitter of the device readings", "[audio][player][clock]") {
  // The device reads 10 ms every 10 ms; the host instant of each reading jitters by ±2 ms. The error of the
  // published clock, read at the true instant of each reading, has a standard deviation divided by at least
  // 3.
  const auto sigma_ms = [](bool pll) {
    Rig rig(PlayerConfig{.pll = pll});
    rig.feed(encode_sine({.seconds = 4.0, .start_us = 0}));
    rig.player->handle(Command{cmd::Play{}});
    std::uint32_t seed = 12345;
    const auto jitter = [&] {
      seed = seed * 1'103'515'245U + 12'345U;
      return static_cast<std::int64_t>((seed >> 8U) % 4'001U) - 2'000;
    };
    const std::int64_t t0 = rig.now_us() + 100'000;
    double sum = 0.0;
    double squares = 0.0;
    int count = 0;
    std::int64_t heard_first = 0;
    for (int k = 0; k < 300; ++k) {
      const std::int64_t truth = t0 + std::int64_t{k} * 10'000;
      rig.player->handle(rig.fake->play(480, truth + jitter()));
      const ClockSnapshot now = rig.clock();
      if (k == 0) heard_first = now.media_at(truth);
      if (k < 100) continue;  // verrouillage
      const auto error = static_cast<double>(now.media_at(truth) - heard_first - std::int64_t{k} * 10'000);
      sum += error;
      squares += error * error;
      ++count;
    }
    const double mean = sum / count;
    return std::sqrt(squares / count - mean * mean) / 1000.0;
  };
  const double raw = sigma_ms(false);
  const double filtered = sigma_ms(true);
  CHECK(raw > 0.8);
  CHECK(filtered * 3.0 < raw);
}

// Headphones unplugged on a PC without speakers, no default output. A single refusal (not one per block),
// packets do not pile up, and the output comes back by itself when the headphones are plugged back in.
TEST_CASE("AudioPlayer: without a default output, playback without sound, a refusal, then resume",
          "[audio][player]") {
  Rig rig(PlayerConfig{.reopen_retry_us = 0});
  rig.feed(encode_sine({.seconds = 1.0}));
  rig.player->handle(Command{cmd::Play{}});
  const std::int64_t t = rig.now_us() + 100'000;
  rig.player->handle(rig.fake->play(4'800, t));
  rig.fake->fail_reopens(3);
  rig.player->handle(DeviceRemoved{});
  REQUIRE(rig.refusals.size() == 1);
  CHECK(rig.refusals[0].code == RefusalCode::AudioDeviceUnavailable);
  CHECK(rig.refusals[0].recoverable);  // told on screen
  CHECK_FALSE(rig.clock().valid);      // the host clock takes over
  // Packets still arrive: each released (the source thread does not wait), no further refusal.
  const std::size_t released = rig.released;
  const EncodedClip more = encode_sine({.seconds = 0.5});
  for (AudioPacket packet : more.packets) rig.player->handle(std::move(packet));
  CHECK(rig.refusals.size() == 1);
  CHECK(rig.released > released);
  // Two more attempts fail, the third finds an output: the sound restarts.
  CHECK(rig.fake->reopens() >= 4);
  rig.feed(encode_sine({.seconds = 0.5}));
  rig.player->handle(rig.fake->play(4'800, t + 600'000));
  CHECK(rig.refusals.size() == 1);
  CHECK(rig.fake->pushed_frames() > 0);
  CHECK(rig.clock().valid);
}

// A device that refuses every block without a removal event: one refusal and the reopen schedule, not one
// refusal per block.
TEST_CASE("AudioPlayer: blocks refused in a row lose the output once", "[audio][player]") {
  Rig rig(PlayerConfig{.reopen_retry_us = 3'600'000'000});
  rig.fake->refuse_puts(true);
  rig.feed(encode_sine({.seconds = 1.0}));
  rig.player->handle(Command{cmd::Play{}});
  rig.player->handle(rig.fake->play(4'800, rig.now_us() + 100'000));
  REQUIRE_FALSE(rig.refusals.empty());
  CHECK(rig.refusals.size() <= 3);
  CHECK(rig.refusals.back().code == RefusalCode::AudioDeviceUnavailable);
  CHECK_FALSE(rig.clock().valid);
  const std::size_t refusals = rig.refusals.size();
  rig.feed(encode_sine({.seconds = 0.5}));
  CHECK(rig.refusals.size() == refusals);
}

TEST_CASE(
    "AudioPlayer: headphones unplugged, the sound resumes on the default output without losing anything "
    "(P2.7)",
    "[audio][player]") {
  Rig rig;
  rig.feed(encode_sine({.seconds = 1.0}));
  rig.player->handle(Command{cmd::Play{}});
  const std::int64_t t = rig.now_us() + 100'000;
  rig.player->handle(rig.fake->play(4'800, t));
  const std::int64_t heard = rig.clock().media_us;

  rig.player->handle(DeviceRemoved{});
  CHECK(rig.fake->reopens() == 1);
  CHECK_FALSE(rig.fake->paused());  // playback continues
  REQUIRE(rig.refusals.size() == 1);
  CHECK(rig.refusals[0].code == RefusalCode::AudioDeviceUnavailable);
  CHECK_FALSE(rig.refusals[0].recoverable);  // the sound goes on: for the statistics, not for the screen
  // What had not been heard restarts: the position resumes where it was.
  rig.player->handle(rig.fake->play(4'800, t + 100'000));
  CHECK(rig.clock().media_us == heard + frames_to_us(4'800, 48'000));
}

// The system's default output goes from 5.1 to stereo headphones: SDL moves the queue without removing
// anything, and its normalized matrix would play even a stereo track 10.6 dB lower.
TEST_CASE("AudioPlayer: the queue takes the channels of the output it is moved to", "[audio][player]") {
  Rig rig(PlayerConfig{.fallback_delay_us = 80'000}, PcmFormat{.sample_rate = 48'000, .channels = 6});
  rig.feed(encode_sine({.seconds = 1.0}));
  rig.player->handle(Command{cmd::Play{}});
  const std::int64_t t = rig.now_us() + 100'000;
  rig.player->handle(rig.fake->play(4'800, t));
  const std::int64_t heard = rig.clock().media_us;

  rig.fake->set_next_channels(2);
  rig.player->handle(DeviceReformatted{});
  CHECK(rig.fake->in_place_reopens() == 1);
  CHECK(rig.player->output().format().channels == 2);
  CHECK_FALSE(rig.fake->paused());
  CHECK(rig.refusals.empty());                  // no device was lost
  CHECK(rig.player->output().delay_us() == 0);  // nor changed for the fallback one
  // Nothing is lost or skipped, and what comes next is decoded in stereo.
  rig.player->handle(rig.fake->play(4'800, t + 100'000));
  CHECK(rig.clock().media_us == heard + frames_to_us(4'800, 48'000));
  CHECK(rig.fake->pushed_frames() >= 9'600);

  // Same channels (only the rate moved): the queue stays.
  rig.player->handle(DeviceReformatted{});
  CHECK(rig.fake->in_place_reopens() == 1);
}

// The output lost then reopened without the host leading restarts cleanly, without a silence filling the gap
// with the old end of playback.
TEST_CASE("AudioPlayer: the output that comes back does not fill the gap with the old playback (C16-06)",
          "[audio][player]") {
  Rig rig(PlayerConfig{.reopen_retry_us = 0});
  rig.feed(encode_sine({.seconds = 1.0}));
  rig.player->handle(Command{cmd::Play{}});
  const std::int64_t t = rig.now_us() + 100'000;
  rig.player->handle(rig.fake->play(4'800, t));
  rig.fake->fail_reopens(1);
  rig.player->handle(DeviceRemoved{});  // the output is lost, the first attempt fails
  const std::int64_t pushed = rig.fake->pushed_frames();
  // The sound resumes 5 s further: the first block is not compared with the old end.
  for (AudioPacket packet : encode_sine({.seconds = 0.5, .start_us = 6'000'000}).packets)
    rig.player->handle(std::move(packet));
  CHECK(rig.fake->pushed_frames() - pushed < 30'000);  // less than 0.6 s: no 5 s silence
}

TEST_CASE("AudioPlayer: with the PLL, a small delay step does not make the clock go back (A16-09)",
          "[audio][player][clock]") {
  Rig rig(PlayerConfig{.pll = true});
  rig.feed(encode_sine({.seconds = 4.0, .start_us = 0}));
  rig.player->handle(Command{cmd::Play{}});
  const std::int64_t t0 = rig.now_us() + 100'000;
  std::int64_t t = t0;
  for (int k = 0; k < 100; ++k, t += 10'000) rig.player->handle(rig.fake->play(480, t));  // locked
  for (const std::int64_t step : {5'000, 3'000, 8'000}) {
    CAPTURE(step);
    const std::int64_t delay = rig.player->output().delay_us() + step;
    rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = delay}});
    for (int k = 0; k < 20; ++k, t += 10'000) {
      const std::int64_t expected = rig.clock().media_at(t);
      rig.player->handle(rig.fake->play(480, t));
      CHECK(rig.clock().media_at(t) >= expected - 100);
    }
  }
}

TEST_CASE("AudioPlayer: the new track opens only with its epoch (A16-06)", "[audio][player]") {
  Rig rig;
  const EncodedClip clip = encode_sine({.seconds = 1.0});
  rig.feed(clip);  // the old track, epoch 0
  const std::int64_t queued = rig.queued_us();
  REQUIRE(queued > 0);
  // Set before the Flush: the old decoder keeps its packets, the new track waits for epoch 1.
  rig.player->handle(AudioTrack{.codec = {.codec = "nonexistent"}, .from_epoch = 1});
  CHECK(rig.refusals.empty());
  AudioPacket old = clip.packets.back();
  old.epoch = 0;
  rig.player->handle(std::move(old));
  CHECK(rig.refusals.empty());
  // A packet of epoch 1 gets ahead of the Flush: it opens the epoch, and the new track with it, before any
  // decoding. With the decoder refused, the packet is never read by the old one.
  AudioPacket fresh = clip.packets.front();
  fresh.epoch = 1;
  rig.player->handle(std::move(fresh));
  REQUIRE(rig.refusals.size() == 1);
  CHECK(rig.refusals[0].code == RefusalCode::AudioCodecUnavailable);
  CHECK(rig.refusals[0].recoverable);  // the video plays without sound: told on screen
  CHECK(rig.queued_us() == 0);
}

TEST_CASE("AudioPlayer: a hole in the timestamps is filled with silence, the clock does not jump (A16-10)",
          "[audio][player][clock]") {
  Rig rig;
  rig.feed(encode_sine({.seconds = 1.0, .start_us = 0}));
  for (AudioPacket packet : encode_sine({.seconds = 1.0, .start_us = 2'000'000}).packets)  // 1 s missing
    rig.player->handle(std::move(packet));
  rig.player->handle(Command{cmd::Play{}});
  std::int64_t t = rig.now_us() + 100'000;
  std::optional<std::int64_t> previous;
  std::int64_t worst_step = 0;
  for (int k = 0; k < 250; ++k, t += 10'000) {  // 2.5 s read, the gap included
    rig.player->handle(rig.fake->play(480, t));
    const ClockSnapshot now = rig.clock();
    if (!now.valid) continue;
    const std::int64_t media = now.media_at(t);
    if (previous) worst_step = std::max(worst_step, media - *previous);
    previous = media;
  }
  CHECK(worst_step < 30'000);  // 10 ms per reading, never the one-second jump
  REQUIRE(previous);
  CHECK(*previous > 2'300'000);  // the sound after the gap is played, at its time
  CHECK(*previous < 2'600'000);
}

// One frame lasts less than the jitter allowed between two packets: the sound was joined over it, with a
// click, and the image jumped by two frames.
TEST_CASE("AudioPlayer: a single damaged frame leaves its silence, the clock does not jump",
          "[audio][player][clock]") {
  EncodedClip clip = encode_sine({.encoder = "flac", .seconds = 2.0});
  const std::int64_t lost_us = clip.packets.at(11).pts_us.value() - clip.packets.at(10).pts_us.value();
  REQUIRE(lost_us < 100'000);
  std::vector<std::uint8_t>& damaged = clip.packets.at(10).data;
  damaged.at(damaged.size() / 2) ^= 0x35U;
  Rig rig;
  rig.feed(clip);
  rig.player->handle(Command{cmd::Play{}});
  std::int64_t t = rig.now_us();
  std::int64_t worst_step = 0;
  for (int k = 0; k < 150; ++k) {  // 1.5 s, the damaged frame at 0.96 s
    const std::int64_t before = rig.clock().media_at(t);
    t += 10'000;
    rig.player->handle(rig.fake->play(480, t));
    if (k > 0) worst_step = std::max(worst_step, rig.clock().media_at(t) - before);
  }
  CHECK(worst_step < 20'000);
  // The frame itself, silent on the left channel.
  std::ptrdiff_t silent = 0;
  std::ptrdiff_t longest = 0;
  for (const float sample : kirari::audio::test::channel(rig.fake->data(), 2, 0)) {
    silent = std::abs(sample) < 1e-6F ? silent + 1 : 0;
    longest = std::max(longest, silent);
  }
  CHECK(std::abs(longest - us_to_frames(lost_us, 48'000)) <= 2);
}

TEST_CASE("AudioPlayer: headphones removed, the system output takes back its own delay (A16-02)",
          "[audio][player]") {
  Rig rig(PlayerConfig{.fallback_delay_us = 20'000});
  rig.feed(encode_sine({.seconds = 1.0}));
  rig.player->handle(Command{cmd::Play{}});
  rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = 200'000}});  // that of the Bluetooth headset
  rig.player->handle(rig.fake->play(4'800, rig.now_us() + 100'000));
  REQUIRE(rig.player->output().delay_us() == 200'000);
  rig.player->handle(DeviceRemoved{});
  CHECK(rig.player->output().delay_us() == 20'000);

  Rig kept;  // without a remembered delay (we were already following the system): the session's delay stays
  kept.feed(encode_sine({.seconds = 1.0}));
  kept.player->handle(Command{cmd::SetAudioDelay{.delay_us = 200'000}});
  kept.player->handle(DeviceRemoved{});
  CHECK(kept.player->output().delay_us() == 200'000);
}

// The output did not open at launch (Bluetooth headset not connected yet, PipeWire not ready). The player
// starts anyway: a refusal reported once, playback continues without sound on the host clock, and the sound
// comes by itself when the output opens, without reopening the file.
TEST_CASE("AudioPlayer: output missing at launch, a refusal, then the sound comes without a restart",
          "[audio][player][startup]") {
  Rig rig(PlayerConfig{.reopen_retry_us = 0}, {}, kLatency, /*dormant=*/true);
  REQUIRE(rig.refusals.size() == 1);
  CHECK(rig.refusals[0].code == RefusalCode::AudioDeviceUnavailable);
  CHECK_FALSE(rig.clock().valid);  // the host clock leads

  rig.fake->fail_reopens(1'000'000);  // the output does not come, for now
  rig.feed(encode_sine({.seconds = 1.0}));
  rig.player->handle(Command{cmd::Play{}});
  CHECK(rig.fake->pushed_frames() == 0);  // nothing is pushed toward a queue that does not exist
  CHECK(rig.fake->reopens() >= 1);
  CHECK(rig.refusals.size() == 1);  // not one refusal per packet

  // The output opens: the following packets play, the position starts again from a media time.
  rig.fake->fail_reopens(0);
  rig.feed(encode_sine({.seconds = 1.0}));
  rig.player->handle(rig.fake->play(4'800, rig.now_us() + 100'000));
  CHECK(rig.fake->pushed_frames() > 0);
  CHECK(rig.clock().valid);
  CHECK(rig.refusals.size() == 1);
}

TEST_CASE("AudioPlayer: the chosen device comes back, the sound resumes on it with its delay (B31-16)",
          "[audio][player]") {
  Rig rig(PlayerConfig{.fallback_delay_us = 0});
  rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = -200'000}});  // casque Bluetooth
  rig.feed(encode_sine({.seconds = 2.0}));
  rig.player->handle(Command{cmd::Play{}});
  const std::int64_t t = rig.now_us() + 100'000;
  rig.player->handle(rig.fake->play(4'800, t));

  // The headphones disappear: fallback to the system, system delay.
  rig.player->handle(DeviceRemoved{});
  CHECK(rig.player->output().delay_us() == 0);

  // Another device arrives, not the chosen one: nothing moves.
  rig.fake->set_chosen_available(false);
  rig.player->handle(DeviceReturned{});
  CHECK(rig.fake->chosen_reopens() == 1);
  CHECK(rig.fake->reopens() == 1);

  // The headphones come back: queue reopened on them, delay taken back, unheard audio pushed again.
  rig.fake->set_chosen_available(true);
  rig.player->handle(DeviceReturned{});
  CHECK(rig.fake->chosen_reopens() == 2);
  CHECK(rig.player->output().delay_us() == -200'000);
  CHECK_FALSE(rig.fake->paused());  // playback continues
  const std::int64_t pushed = rig.fake->pushed_frames();
  rig.player->handle(rig.fake->play(4'800, t + 100'000));
  CHECK(rig.fake->pushed_frames() >= pushed);
  CHECK(rig.clock().valid);
}

TEST_CASE("AudioPlayer: the device's return reopens a lost output right away", "[audio][player]") {
  Rig rig(PlayerConfig{.reopen_retry_us = 3'600'000'000});  // the expected retry is in an hour
  rig.feed(encode_sine({.seconds = 0.5}));
  rig.player->handle(Command{cmd::Play{}});
  rig.fake->fail_reopens(1);
  rig.player->handle(DeviceRemoved{});  // no default output
  const int reopens = rig.fake->reopens();
  rig.player->handle(DeviceReturned{});  // the headphones come back
  CHECK(rig.fake->reopens() == reopens + 1);
  CHECK(rig.fake->chosen_reopens() == 0);  // the output was missing: this is the ordinary reopening
}

TEST_CASE("AudioPlayer: the output that comes back brings the delay of its device", "[audio][player]") {
  Rig rig(PlayerConfig{.fallback_delay_us = 20'000, .reopen_retry_us = 3'600'000'000});
  rig.feed(encode_sine({.seconds = 0.5}));
  rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = 200'000}});
  rig.player->handle(Command{cmd::Play{}});
  rig.fake->fail_reopens(1);
  rig.player->handle(DeviceRemoved{});  // the chosen device and the default output, together
  CHECK(rig.player->output_lost());
  SECTION("the chosen device") {
    rig.fake->set_chosen_available(true);
    rig.player->handle(DeviceReturned{});
    CHECK_FALSE(rig.player->output().on_fallback());
    CHECK(rig.player->output().delay_us() == 200'000);
  }
  SECTION("the default output, then the chosen device") {
    rig.player->handle(DeviceReturned{});
    CHECK(rig.player->output().on_fallback());
    CHECK(rig.player->output().delay_us() == 20'000);
    rig.fake->set_chosen_available(true);
    rig.player->handle(DeviceReturned{});
    CHECK_FALSE(rig.player->output().on_fallback());
    CHECK(rig.player->output().delay_us() == 200'000);
  }
  CHECK_FALSE(rig.player->output_lost());
}

// A small clock deviation does not make SDL resample.
TEST_CASE("AudioPlayer: display master at the same speed, the ratio stays exactly 1", "[audio][sync]") {
  Rig rig;
  auto master = std::make_shared<kirari::audio::test::FakeMaster>();
  const std::int64_t t0 = rig.now_us();
  master->set({.media_us = 0, .host_us = t0, .rate = 1.0, .valid = true});
  rig.player->handle(SyncTo{master});
  rig.feed(encode_sine({.seconds = 6.0}));
  rig.player->handle(Command{cmd::Play{}});
  for (std::int64_t k = 1; k <= 200; ++k) {
    rig.player->handle(rig.fake->play(1'024, t0 + k * 21'333));
    REQUIRE(rig.fake->ratio() == 1.0);
  }
}

// The chosen device was already missing at opening: the queue plays on the system output, which keeps its
// own delay; the chosen device's delay waits for its return (F31-01).
TEST_CASE("AudioPlayer: chosen device missing at opening, the system output's delay", "[audio][player]") {
  auto sink = std::make_unique<kirari::audio::test::FakeSink>(PcmFormat{}, kLatency);
  kirari::audio::test::FakeSink* fake = sink.get();
  fake->set_fallback(true);
  fake->set_chosen_available(false);
  AudioPlayer player(std::make_unique<AudioOutput>(std::move(sink)), PlayerConfig{.fallback_delay_us = 0},
                     {});
  // The headset's, sent by the session at opening.
  player.handle(Command{cmd::SetAudioDelay{.delay_us = -200'000, .opening = true}});
  CHECK(player.output().delay_us() == 0);
  fake->set_chosen_available(true);
  player.handle(DeviceReturned{});
  CHECK(fake->chosen_reopens() == 1);
  CHECK(player.output().delay_us() == -200'000);
}

TEST_CASE("AudioPlayer: a delay set while the chosen device is missing is heard", "[audio][player]") {
  Rig rig(PlayerConfig{.fallback_delay_us = 0});
  rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = 120'000, .opening = true}});
  rig.player->handle(DeviceRemoved{});
  CHECK(rig.player->output().delay_us() == 0);
  rig.player->handle(Command{cmd::SetAudioDelay{.delay_us = 50'000}});
  CHECK(rig.player->output().delay_us() == 50'000);
  // The menu shows one delay: the chosen device takes it back at its return.
  rig.player->handle(DeviceReturned{});
  CHECK(rig.player->output().delay_us() == 50'000);
}
