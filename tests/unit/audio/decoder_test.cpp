#include "audio/decoder.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "sine.h"

using kirari::RefusalCode;
using namespace kirari::audio;
using kirari::audio::test::channel;
using kirari::audio::test::concat;
using kirari::audio::test::encode_sine;
using kirari::audio::test::peak;
using kirari::audio::test::tone_amplitude;

namespace {

std::vector<PcmBlock> decode_all(AudioDecoder& decoder, const std::vector<AudioPacket>& packets) {
  std::vector<PcmBlock> blocks;
  for (const AudioPacket& packet : packets) {
    auto decoded = decoder.decode(packet);
    REQUIRE(decoded);
    for (PcmBlock& block : *decoded) blocks.push_back(std::move(block));
  }
  auto tail = decoder.drain();
  REQUIRE(tail);
  for (PcmBlock& block : *tail) blocks.push_back(std::move(block));
  return blocks;
}

}  // namespace

TEST_CASE("AudioDecoder: stereo 48 kHz PCM s16 decoded losslessly, timestamp kept", "[audio][decoder]") {
  const auto clip = encode_sine({.encoder = "pcm_s16le", .seconds = 0.25, .start_us = 5'000'000});
  auto decoder = AudioDecoder::open(clip.codec, {.sample_rate = 48'000, .channels = 2});
  REQUIRE(decoder);
  const std::vector<PcmBlock> blocks = decode_all(*decoder, clip.packets);
  REQUIRE_FALSE(blocks.empty());
  CHECK(blocks.front().pts_us == 5'000'000);
  const std::vector<float> all = concat(blocks);
  CHECK(all.size() == 12'000 * 2);
  // Sample i: 0.5 sin(2π 1000 i / 48000), quantized on 16 bits.
  for (std::size_t i = 0; i < 480; ++i) {
    const double phase = 2.0 * std::numbers::pi * 1'000.0 * static_cast<double>(i) / 48'000.0;
    const auto quantized = static_cast<double>(std::lround(0.5 * std::sin(phase) * 32767.0));
    CHECK(std::abs(all[2 * i] - quantized / 32768.0) < 1e-6);
    CHECK(all[2 * i] == all[2 * i + 1]);
  }
}

TEST_CASE("AudioDecoder: mono 44.1 kHz FLAC to stereo 48 kHz", "[audio][decoder]") {
  const auto clip = encode_sine({.encoder = "flac", .sample_rate = 44'100, .channels = 1, .seconds = 0.5});
  REQUIRE_FALSE(clip.codec.extradata.empty());  // STREAMINFO, required by the decoder
  auto decoder = AudioDecoder::open(clip.codec, {.sample_rate = 48'000, .channels = 2});
  REQUIRE(decoder);
  const std::vector<PcmBlock> blocks = decode_all(*decoder, clip.packets);
  const std::vector<float> all = concat(blocks);
  CHECK(std::abs(static_cast<std::int64_t>(all.size() / 2) - 24'000) <= 2);
  const std::vector<float> left = channel(all, 2, 0);
  const std::vector<float> right = channel(all, 2, 1);
  CHECK(left == right);
  // At its level on both speakers, whatever libswresample's own matrix (-3 dB).
  CHECK(std::abs(tone_amplitude(left, 48'000, 1'000.0) - 0.5) < 0.01);
  CHECK(tone_amplitude(left, 48'000, 3'000.0) < 0.005);  // no notable aliasing
  // The blocks follow each other in media time.
  for (std::size_t i = 1; i < blocks.size(); ++i) {
    const std::int64_t end = blocks[i - 1].pts_us + frames_to_us(blocks[i - 1].frames(), 48'000);
    CHECK(std::abs(blocks[i].pts_us - end) <= 21);
  }
}

TEST_CASE("AudioDecoder: stereo AAC to 5.1, the front channels carry the signal", "[audio][decoder]") {
  const auto clip = encode_sine({.encoder = "aac", .sample_rate = 48'000, .channels = 2, .seconds = 0.5});
  auto decoder = AudioDecoder::open(clip.codec, {.sample_rate = 48'000, .channels = 6});
  REQUIRE(decoder);
  const std::vector<float> all = concat(decode_all(*decoder, clip.packets));
  REQUIRE(all.size() % 6 == 0);
  CHECK(tone_amplitude(channel(all, 6, 0), 48'000, 1'000.0) > 0.4);  // FL
  CHECK(tone_amplitude(channel(all, 6, 1), 48'000, 1'000.0) > 0.4);  // FR
  CHECK(peak(channel(all, 6, 2)) < 1e-6);                            // empty FC: nothing is invented
  CHECK(peak(channel(all, 6, 3)) < 1e-6);                            // empty LFE
}

// AC-3 and E-AC-3 open with drc_scale at 0 (the mixer's dynamics stay whole); opening with this option
// succeeds and the stream decodes, as before.
TEST_CASE("AudioDecoder: AC-3 opens with dynamic range compression off and decodes", "[audio][decoder]") {
  const auto clip = encode_sine({.encoder = "ac3", .sample_rate = 48'000, .channels = 2, .seconds = 0.5});
  auto decoder = AudioDecoder::open(clip.codec, {.sample_rate = 48'000, .channels = 2});
  REQUIRE(decoder);
  const std::vector<float> all = concat(decode_all(*decoder, clip.packets));
  REQUIRE(all.size() % 2 == 0);
  CHECK(tone_amplitude(channel(all, 2, 0), 48'000, 1'000.0) > 0.4);
}

TEST_CASE("AudioDecoder: unknown or non-audio codec refused", "[audio][decoder]") {
  const auto unknown = AudioDecoder::open({.codec = "nonexistent"}, {});
  REQUIRE_FALSE(unknown);
  CHECK(unknown.error().code == RefusalCode::AudioCodecUnavailable);
  const auto video = AudioDecoder::open({.codec = "h264"}, {});
  REQUIRE_FALSE(video);
  CHECK(video.error().code == RefusalCode::AudioCodecUnavailable);
}

TEST_CASE("AudioDecoder: output format out of bounds refused", "[audio][decoder]") {
  const auto refused = AudioDecoder::open({.codec = "pcm_s16le", .sample_rate = 48'000, .channels = 2},
                                          {.sample_rate = 48'000, .channels = 12});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("AudioDecoder: a sample rate no recording has is refused", "[audio][decoder]") {
  const auto open_at = [](int sample_rate) {
    return AudioDecoder::open({.codec = "pcm_s16le", .sample_rate = sample_rate, .channels = 1}, {});
  };
  for (const int rate : {-1, 1, limits::kMinSourceRate - 1, limits::kMaxSourceRate + 1}) {
    INFO(rate << " Hz");
    const auto refused = open_at(rate);
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::AudioDecodeFailed);
  }
  for (const int rate : {limits::kMinSourceRate, 48'000, limits::kMaxSourceRate}) {
    INFO(rate << " Hz");
    CHECK(open_at(rate));
  }
  // A container that does not say the rate: the first frame will.
  CHECK(AudioDecoder::open({.codec = "ac3"}, {}));
}

TEST_CASE("AudioDecoder: a corrupt packet is refused, the decoder goes on", "[audio][decoder]") {
  const auto clip = encode_sine({.encoder = "flac", .sample_rate = 48'000, .channels = 2, .seconds = 0.5});
  auto decoder = AudioDecoder::open(clip.codec, {.sample_rate = 48'000, .channels = 2});
  REQUIRE(decoder);
  AudioPacket garbage{.data = std::vector<std::uint8_t>(512, 0x5A), .pts_us = 0};
  const auto refused = decoder->decode(garbage);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::AudioDecodeFailed);
  const auto good = decoder->decode(clip.packets.at(1));
  REQUIRE(good);
  CHECK_FALSE(good->empty());
}

// FLAC frames carry their own checksum: decoded all the same, a damaged one is full-scale noise.
TEST_CASE("AudioDecoder: a damaged FLAC frame is refused, not played as noise", "[audio][decoder]") {
  auto clip = encode_sine({.encoder = "flac", .sample_rate = 48'000, .channels = 2, .seconds = 2.0});
  auto decoder = AudioDecoder::open(clip.codec, {.sample_rate = 48'000, .channels = 2});
  REQUIRE(decoder);
  double loudest = 0.0;
  int refused = 0;
  int damaged = 0;
  for (std::size_t i = 0; i < clip.packets.size(); ++i) {
    AudioPacket& packet = clip.packets[i];
    if (i % 3 == 1) {
      // Past the frame header, which has a checksum of its own.
      packet.data[(packet.data.size() / 3) + (i % 7)] ^= static_cast<std::uint8_t>(0x10 + i);
      ++damaged;
    }
    const auto blocks = decoder->decode(packet);
    if (!blocks) {
      ++refused;
      continue;
    }
    for (const PcmBlock& block : *blocks) loudest = std::max(loudest, peak(block.samples));
  }
  REQUIRE(damaged > 3);
  CHECK(refused == damaged);
  CHECK(loudest < 0.51);  // the tone peaks at 0.5
}

TEST_CASE("AudioDecoder: flush forgets the stream, decoding resumes at the new instant", "[audio][decoder]") {
  const auto clip = encode_sine({.encoder = "pcm_s16le", .seconds = 0.2});
  const auto later = encode_sine({.encoder = "pcm_s16le", .seconds = 0.2, .start_us = 60'000'000});
  auto decoder = AudioDecoder::open(clip.codec, {.sample_rate = 44'100, .channels = 2});
  REQUIRE(decoder);
  REQUIRE(decoder->decode(clip.packets.at(0)));
  decoder->flush();
  const auto resumed = decoder->decode(later.packets.at(0));
  REQUIRE(resumed);
  REQUIRE_FALSE(resumed->empty());
  CHECK(resumed->front().pts_us == 60'000'000);
}
