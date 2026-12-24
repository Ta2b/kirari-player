#include "audio/converter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

extern "C" {
#include <libavutil/channel_layout.h>
}

#include <catch2/catch_test_macros.hpp>

#include "sine.h"

using namespace kirari::audio;
using kirari::audio::test::channel;
using kirari::audio::test::concat;
using kirari::audio::test::sine_frame;
using kirari::audio::test::tone_amplitude;

namespace {

// The layout's channels in the order they are stored in memory.
std::vector<AVChannel> order(std::uint64_t mask) {
  AVChannelLayout layout{};
  av_channel_layout_from_mask(&layout, mask);
  std::vector<AVChannel> channels;
  for (int i = 0; i < layout.nb_channels; ++i) {
    channels.push_back(av_channel_layout_channel_from_index(&layout, static_cast<unsigned>(i)));
  }
  av_channel_layout_uninit(&layout);
  return channels;
}

}  // namespace

TEST_CASE("PcmConverter: the channels come out in the order documented by SDL3", "[audio][converter]") {
  CHECK(order(sdl_channel_mask(1)) == std::vector{AV_CHAN_FRONT_CENTER});
  CHECK(order(sdl_channel_mask(2)) == std::vector{AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT});
  CHECK(order(sdl_channel_mask(3)) ==
        std::vector{AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT, AV_CHAN_LOW_FREQUENCY});
  CHECK(order(sdl_channel_mask(4)) ==
        std::vector{AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT, AV_CHAN_BACK_LEFT, AV_CHAN_BACK_RIGHT});
  CHECK(order(sdl_channel_mask(5)) == std::vector{AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT,
                                                  AV_CHAN_LOW_FREQUENCY, AV_CHAN_BACK_LEFT,
                                                  AV_CHAN_BACK_RIGHT});
  CHECK(order(sdl_channel_mask(6)) == std::vector{AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT,
                                                  AV_CHAN_FRONT_CENTER, AV_CHAN_LOW_FREQUENCY,
                                                  AV_CHAN_SIDE_LEFT, AV_CHAN_SIDE_RIGHT});
  CHECK(order(sdl_channel_mask(7)) ==
        std::vector{AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT, AV_CHAN_FRONT_CENTER, AV_CHAN_LOW_FREQUENCY,
                    AV_CHAN_BACK_CENTER, AV_CHAN_SIDE_LEFT, AV_CHAN_SIDE_RIGHT});
  CHECK(order(sdl_channel_mask(8)) ==
        std::vector{AV_CHAN_FRONT_LEFT, AV_CHAN_FRONT_RIGHT, AV_CHAN_FRONT_CENTER, AV_CHAN_LOW_FREQUENCY,
                    AV_CHAN_BACK_LEFT, AV_CHAN_BACK_RIGHT, AV_CHAN_SIDE_LEFT, AV_CHAN_SIDE_RIGHT});
  CHECK(sdl_channel_mask(0) == 0);
  CHECK(sdl_channel_mask(9) == 0);
}

TEST_CASE("PcmConverter: interleaved s16 to float32, same rate, exact values", "[audio][converter]") {
  PcmConverter converter({.sample_rate = 48'000, .channels = 2});
  const auto frame = sine_frame(AV_SAMPLE_FMT_S16, 48'000, 2, 480, 1'000.0, 0.5, 0);
  const auto block = converter.convert(*frame, 3'000'000);
  REQUIRE(block);
  CHECK(block->pts_us == 3'000'000);
  REQUIRE(block->frames() == 480);
  const auto* source = reinterpret_cast<const std::int16_t*>(frame->data[0]);
  for (std::size_t i = 0; i < block->samples.size(); ++i) {
    CHECK(std::abs(block->samples[i] - static_cast<float>(source[i]) / 32768.0F) < 1e-6F);
  }
}

TEST_CASE("PcmConverter: a format change mid-stream loses neither frame nor time", "[audio][converter]") {
  constexpr double kHz = 1'000.0;
  PcmConverter converter({.sample_rate = 48'000, .channels = 2});
  struct Piece {
    AVSampleFormat format;
    int rate;
    int channels;
  };
  // 0.1 s in each format: stereo 44.1 kHz, planar mono 48 kHz, 5.1 s32 22.05 kHz.
  const std::array pieces{Piece{AV_SAMPLE_FMT_S16, 44'100, 2}, Piece{AV_SAMPLE_FMT_FLTP, 48'000, 1},
                          Piece{AV_SAMPLE_FMT_S32, 22'050, 6}};
  std::vector<PcmBlock> blocks;
  std::int64_t pts_us = 0;
  for (const Piece& piece : pieces) {
    const int frames = piece.rate / 10;
    for (int start = 0; start < frames; start += 1'000) {
      const int count = std::min(1'000, frames - start);
      const auto frame = sine_frame(piece.format, piece.rate, piece.channels, count, kHz, 0.5, start);
      auto block = converter.convert(*frame, pts_us + start * 1'000'000LL / piece.rate);
      REQUIRE(block);
      if (block->frames() > 0) blocks.push_back(std::move(*block));
    }
    pts_us += 100'000;
  }
  blocks.push_back(converter.drain());

  // Each block starts where the previous one ends, within one frame.
  for (std::size_t i = 1; i < blocks.size(); ++i) {
    const std::int64_t end = blocks[i - 1].pts_us + frames_to_us(blocks[i - 1].frames(), 48'000);
    CHECK(std::abs(blocks[i].pts_us - end) <= 21);
  }
  const std::vector<float> all = concat(blocks);
  const auto total = static_cast<std::int64_t>(all.size() / 2);
  CHECK(std::abs(total - 14'400) <= 64);  // 0.3 s at 48 kHz
  // The sine goes through the three formats on both channels.
  for (int c = 0; c < 2; ++c) CHECK(tone_amplitude(channel(all, 2, c), 48'000, kHz) > 0.3);
}

TEST_CASE("PcmConverter: without a timestamp, the block follows the previous one; reset forgets it",
          "[audio][converter]") {
  PcmConverter converter({.sample_rate = 48'000, .channels = 2});
  const auto frame = sine_frame(AV_SAMPLE_FMT_FLT, 48'000, 2, 480, 1'000.0, 0.5, 0);
  const auto first = PcmConverter({.sample_rate = 48'000, .channels = 2}).convert(*frame, std::nullopt);
  REQUIRE(first);
  CHECK(first->pts_us == 0);  // the very start of the stream: 0 is its place
  REQUIRE(converter.convert(*frame, 1'000'000));
  const auto next = converter.convert(*frame, std::nullopt);
  REQUIRE(next);
  CHECK(next->pts_us == 1'010'000);
  converter.reset();
  // After a seek, an untimed frame is left out instead of being dated at the start of the file.
  const auto after_reset = converter.convert(*frame, std::nullopt);
  REQUIRE(after_reset);
  CHECK(after_reset->frames() == 0);
  const auto timed = converter.convert(*frame, 5'000'000);
  REQUIRE(timed);
  CHECK(timed->pts_us == 5'000'000);
  CHECK(timed->frames() == 480);
}

TEST_CASE("PcmConverter: a frame whose rate leaves the bounds mid-stream is refused", "[audio][converter]") {
  PcmConverter converter({.sample_rate = 48'000, .channels = 2});
  const auto good = sine_frame(AV_SAMPLE_FMT_FLT, 48'000, 2, 480, 1'000.0, 0.5, 0);
  REQUIRE(converter.convert(*good, 0));
  for (const int rate : {1, limits::kMaxSourceRate + 1}) {
    INFO(rate << " Hz");
    const auto refused = converter.convert(*sine_frame(AV_SAMPLE_FMT_FLT, rate, 2, 16, 0.1, 0.5, 0), 10'000);
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == kirari::RefusalCode::AudioDecodeFailed);
  }
  const auto after = converter.convert(*good, 20'000);  // the stream goes on
  REQUIRE(after);
  CHECK(after->frames() == 480);
}

TEST_CASE("PcmConverter: a NaN or an infinity from the decoder comes out as silence", "[audio][converter]") {
  PcmConverter converter({.sample_rate = 48'000, .channels = 2});
  const auto frame = sine_frame(AV_SAMPLE_FMT_FLT, 48'000, 2, 480, 1'000.0, 0.5, 0);
  auto* samples = reinterpret_cast<float*>(frame->data[0]);
  samples[10] = std::nanf("");
  samples[11] = INFINITY;
  const auto block = converter.convert(*frame, 0);
  REQUIRE(block);
  for (const float sample : block->samples) CHECK(std::isfinite(sample));
  CHECK(block->samples[10] == 0.0F);
}

TEST_CASE("PcmConverter: a change of speed leaves neither a step in the sound nor a gap in its time",
          "[audio][converter]") {
  constexpr double kHz = 1'000.0;
  constexpr int kFrames = 1'024;
  PcmConverter converter({.sample_rate = 48'000, .channels = 1});
  std::vector<float> heard;
  std::array<std::size_t, 3> made{};
  for (std::size_t part = 0; part < made.size(); ++part) {
    converter.set_speed(part == 1 ? 1.001 : 1.0);
    for (int i = 0; i < 100; ++i) {
      const std::int64_t first = (static_cast<std::int64_t>(part) * 100 + i) * kFrames;
      const std::int64_t pts_us = frames_to_us(first, 48'000);
      const auto block =
          converter.convert(*sine_frame(AV_SAMPLE_FMT_FLT, 48'000, 1, kFrames, kHz, 0.5, first), pts_us);
      REQUIRE(block);
      // The first frame returned is at most what the resampler holds before the input.
      CHECK(block->pts_us <= pts_us + 21);
      CHECK(block->pts_us > pts_us - 1'000);
      heard.insert(heard.end(), block->samples.begin(), block->samples.end());
      made.at(part) += block->samples.size();
    }
  }
  CHECK(made[0] == 102'400);
  // 1.001 times fewer frames for the device, which plays them at the nominal rate.
  CHECK(std::abs(static_cast<double>(made[1]) - (102'400 / 1.001)) < 40.0);
  CHECK(std::abs(static_cast<double>(made[2]) - 102'400) < 40.0);
  float step = 0.0F;
  for (std::size_t i = 1; i < heard.size(); ++i) step = std::max(step, std::abs(heard[i] - heard[i - 1]));
  CHECK(step < 0.0654F * 1.05F);  // the steepest slope of the tone
}

TEST_CASE("PcmConverter: resampling gives back its tail at the drain", "[audio][converter]") {
  PcmConverter converter({.sample_rate = 48'000, .channels = 2});
  const auto frame = sine_frame(AV_SAMPLE_FMT_S16, 44'100, 2, 4'410, 1'000.0, 0.5, 0);
  const auto block = converter.convert(*frame, 0);
  REQUIRE(block);
  const PcmBlock tail = converter.drain();
  CHECK(tail.pts_us == block->pts_us + frames_to_us(block->frames(), 48'000));
  CHECK(std::abs(block->frames() + tail.frames() - 4'800) <= 2);
}

TEST_CASE("PcmConverter: 5.1 to stereo without normalizing, peaks limited below 1 (A16-08)",
          "[audio][converter]") {
  constexpr double kHz = 1'000.0;
  // The six channels with the same signal: left = FL + 0.707 FC + 0.707 SL = 2.414 times the signal (LFE left
  // out). Normalized, the matrix divided it by 2.414: center dialogue came out at −10.7 dB.
  PcmConverter quiet({.sample_rate = 48'000, .channels = 2});
  const auto low = quiet.convert(*sine_frame(AV_SAMPLE_FMT_FLTP, 48'000, 6, 4'800, kHz, 0.25, 0), 0);
  REQUIRE(low);
  const std::vector<float> left = channel(low->samples, 2, 0);
  CHECK(std::abs(tone_amplitude(left, 48'000, kHz) - (0.25 * 2.414)) < 0.02);

  PcmConverter loud({.sample_rate = 48'000, .channels = 2});
  const auto high = loud.convert(*sine_frame(AV_SAMPLE_FMT_FLTP, 48'000, 6, 4'800, kHz, 0.6, 0), 0);
  REQUIRE(high);
  float peak = 0.0F;
  for (const float sample : high->samples) peak = std::max(peak, std::abs(sample));
  CHECK(peak < 1.0F);
  CHECK(peak > 0.9F);
}

// libswresample alone puts a mono source at −3 dB on each speaker.
TEST_CASE("PcmConverter: a mono track keeps its level on both speakers", "[audio][converter]") {
  PcmConverter converter({.sample_rate = 48'000, .channels = 2});
  const auto frame = sine_frame(AV_SAMPLE_FMT_S16, 48'000, 1, 480, 1'000.0, 0.9, 0);
  const auto block = converter.convert(*frame, 0);
  REQUIRE(block);
  REQUIRE(block->frames() == 480);
  const auto* source = reinterpret_cast<const std::int16_t*>(frame->data[0]);
  for (std::size_t i = 0; i < 480; ++i) {
    const float expected = static_cast<float>(source[i]) / 32768.0F;
    CHECK(std::abs(block->samples[2 * i] - expected) < 1e-6F);
    CHECK(std::abs(block->samples[(2 * i) + 1] - expected) < 1e-6F);
  }
}
