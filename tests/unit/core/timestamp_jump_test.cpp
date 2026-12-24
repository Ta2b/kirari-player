// The clock on a jump of the file's timestamps: followed when the picture and the sound jump together, left
// alone in everything a file can hold on purpose.
#include "core/timestamp_jump.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>

#include <catch2/catch_test_macros.hpp>

namespace kirari::core {
namespace {

constexpr std::int64_t operator""_s(unsigned long long seconds) {
  return static_cast<std::int64_t>(seconds) * 1'000'000;
}
constexpr std::int64_t operator""_ms(unsigned long long ms) {
  return static_cast<std::int64_t>(ms) * 1'000;
}

using Sound = std::array<SoundJump, 1>;

TEST_CASE("Timestamp jump: only forward, and beyond the longest gap played", "[core]") {
  CHECK(jumps(0, kMaxPlayedGapUs + 1));
  CHECK_FALSE(jumps(0, kMaxPlayedGapUs));
  CHECK_FALSE(jumps(30_s, 0));  // a file whose timestamps start over
  CHECK(jumps(std::numeric_limits<std::int64_t>::min(), std::numeric_limits<std::int64_t>::max()));
}

TEST_CASE("Timestamp jump: the clock goes to the first picture or sound of the other side", "[core]") {
  const Sound sound{{{.from_us = 11_s, .to_us = 101_s}}};
  CHECK(clock_after_jump(11_s + 50_ms, 11_s + 40_ms, 101_s + 20_ms, sound) == 101_s);
  CHECK(clock_after_jump(11_s + 50_ms, 11_s + 40_ms, 100_s, sound) == 100_s);
}

TEST_CASE("Timestamp jump: what comes before it plays first", "[core]") {
  // The picture runs ahead of its sound in a transport stream: cut, it leaves up to a second of either.
  const Sound sound{{{.from_us = 11_s, .to_us = 101_s}}};
  CHECK_FALSE(clock_after_jump(10_s + 300_ms, 10_s + 200_ms, 101_s, sound));  // the sound still plays
  CHECK(clock_after_jump(11_s, 10_s + 200_ms, 101_s, sound) == 101_s);
  CHECK_FALSE(clock_after_jump(11_s + 100_ms, 11_s + 900_ms, 101_s, sound));  // the last picture still shows
  CHECK(clock_after_jump(11_s + 900_ms, 11_s + 900_ms, 101_s, sound) == 101_s);
}

TEST_CASE("Timestamp jump: a seek into the gap finds no sound before it", "[core]") {
  CHECK(clock_after_jump(50_s, 11_s, 101_s, Sound{{{.to_us = 101_s}}}) == 101_s);
  // The sound that starts with the picture says nothing of the jumps that follow.
  CHECK_FALSE(clock_after_jump(50_s, 50_s, 101_s, Sound{{{.to_us = 10_s}}}));
}

TEST_CASE("Timestamp jump: a picture held on purpose stays", "[core]") {
  // A still picture of 30 s: its sound goes on.
  CHECK_FALSE(clock_after_jump(12_s, 10_s, 40_s, {}));
  // Its sound has a jump of its own, elsewhere.
  CHECK_FALSE(clock_after_jump(26_s, 10_s, 40_s, Sound{{{.from_us = 25_s, .to_us = 39_s}}}));
  // The sound comes back during the picture, less than 10 s later.
  CHECK_FALSE(clock_after_jump(10_s, 10_s, 40_s, Sound{{{.from_us = 10_s, .to_us = 20_s}}}));
}

TEST_CASE("Timestamp jump: a long silence keeps its pictures", "[core]") {
  // The next picture comes at its time, 40 ms later.
  CHECK_FALSE(clock_after_jump(10_s, 10_s, 10_s + 40_ms, Sound{{{.from_us = 10_s, .to_us = 40_s}}}));
}

TEST_CASE("Timestamp jump: followed once, and again at the next one", "[core]") {
  const std::array<SoundJump, 2> sound{
      {{.from_us = 11_s, .to_us = 101_s}, {.from_us = 103_s, .to_us = 163_s}}};
  CHECK_FALSE(clock_after_jump(101_s, 101_s + 40_ms, 101_s + 80_ms, sound));
  CHECK(clock_after_jump(103_s, 103_s, 163_s, sound) == 163_s);
}

TEST_CASE("Timestamp jump: absurd timestamps do not overflow", "[core]") {
  constexpr std::int64_t kFar = std::numeric_limits<std::int64_t>::max();
  CHECK(clock_after_jump(10_s, 10_s, kFar, Sound{{{.from_us = 10_s, .to_us = kFar}}}) == kFar);
  CHECK_FALSE(clock_after_jump(10_s, 10_s, kFar, Sound{{{.from_us = -kFar, .to_us = kFar}}}));
}

}  // namespace
}  // namespace kirari::core
