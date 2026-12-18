#include "audio/pcm.h"

#include <cstdint>
#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "audio/timeline.h"

using kirari::RefusalCode;
using namespace kirari::audio;

TEST_CASE("pcm : conversions trames et microsecondes arrondies au plus proche", "[audio][pcm]") {
  CHECK(frames_to_us(48'000, 48'000) == 1'000'000);
  CHECK(frames_to_us(1, 48'000) == 21);    // 20,83 µs
  CHECK(frames_to_us(-1, 48'000) == -21);  // symmetric
  CHECK(frames_to_us(1, 44'100) == 23);    // 22,68 µs
  const auto maximum = std::numeric_limits<std::int64_t>::max();
  CHECK(frames_to_us(maximum, 48'000) == maximum);
  CHECK(us_to_frames(maximum, 48'000) == 442'721'857'769'029'239);
  CHECK(us_to_frames(1'000'000, 44'100) == 44'100);
  CHECK(us_to_frames(11, 48'000) == 1);  // 0,528 trame
  CHECK(us_to_frames(-11, 48'000) == -1);
}

TEST_CASE("pcm : un format hors bornes est refusé, pas corrigé", "[audio][pcm]") {
  CHECK(checked({.sample_rate = 48'000, .channels = 8}).has_value());
  CHECK(checked({.sample_rate = 8'000, .channels = 1}).has_value());
  for (const PcmFormat bad :
       {PcmFormat{.sample_rate = 48'000, .channels = 9}, PcmFormat{.sample_rate = 48'000, .channels = 0},
        PcmFormat{.sample_rate = 7'999, .channels = 2}, PcmFormat{.sample_rate = 400'000, .channels = 2}}) {
    const auto refused = checked(bad);
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
  }
}

TEST_CASE("pcm : drop_front retire des trames entières et avance le temps", "[audio][pcm]") {
  PcmBlock block{.pts_us = 1'000'000, .channels = 2, .samples = {1, 2, 3, 4, 5, 6, 7, 8}};
  block.drop_front(1, 48'000);
  CHECK(block.frames() == 3);
  CHECK(block.samples.front() == 3.0F);
  CHECK(block.pts_us == 1'000'021);
  block.drop_front(10, 48'000);  // more than the block: everything goes
  CHECK(block.frames() == 0);
}

TEST_CASE("pcm : drop_before retire jusqu'à un instant, même aberrant", "[audio][pcm]") {
  PcmBlock block{.pts_us = 1'000'000, .channels = 1, .samples = std::vector<float>(480, 1.0F)};  // 10 ms
  block.drop_before(900'000, 48'000);  // before the block: nothing goes
  CHECK(block.frames() == 480);
  CHECK(block.pts_us == 1'000'000);
  block.drop_before(1'005'000, 48'000);
  CHECK(block.frames() == 240);
  CHECK(block.pts_us == 1'005'000);
  // A very distant instant (corrupted timestamp) empties the block without overflowing in frames.
  block.drop_before(std::numeric_limits<std::int64_t>::max() / 2, 48'000);
  CHECK(block.frames() == 0);
  CHECK(block.pts_us == 1'010'000);
}

TEST_CASE("Timeline : chaque trame retrouve son temps média", "[audio][timeline]") {
  Timeline timeline(48'000);
  CHECK_FALSE(timeline.pts_at(0));
  timeline.append(0, 4'800, 2'000'000);       // 100 ms from 2 s
  timeline.append(4'800, 480, std::nullopt);  // 10 ms of alignment silence
  timeline.append(5'280, 4'800, 2'100'000);
  CHECK(timeline.pts_at(0) == 2'000'000);
  CHECK(timeline.pts_at(2'400) == 2'050'000);
  CHECK_FALSE(timeline.pts_at(4'800));  // an alignment silence has no media time
  CHECK_FALSE(timeline.pts_at(5'000));
  CHECK(timeline.pts_at(5'280) == 2'100'000);
  CHECK(timeline.pts_at(5'280 + 480) == 2'110'000);
  CHECK(timeline.pts_at(20'000) == 2'200'000);  // beyond the end: the end
}

TEST_CASE("Timeline : un index d'avant le premier segment est inconnu", "[audio][timeline]") {
  Timeline timeline(48'000);
  timeline.append(10'000, 4'800, 5'000'000);
  CHECK_FALSE(timeline.pts_at(9'999));  // stale reading, from before a flush
  CHECK(timeline.pts_at(10'000) == 5'000'000);
  timeline.append(14'800, 4'800, 5'100'000);
  timeline.forget_before(16'000);
  CHECK_FALSE(timeline.pts_at(10'000));
  CHECK(timeline.pts_at(16'000) == 5'125'000);
  timeline.clear();
  CHECK(timeline.empty());
}
