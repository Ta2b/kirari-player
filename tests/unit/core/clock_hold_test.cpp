// When a card is asked for its steady clock (core/clock_hold.h).
#include "core/clock_hold.h"

#include <catch2/catch_test_macros.hpp>

using kirari::core::ClockHold;
using kirari::core::ClockReading;

namespace {
constexpr std::int64_t kStep = 100'000;  // between two readings
constexpr ClockReading kLow{.moving = true, .short_of = true, .clock_mhz = 1700, .held_mhz = 2250};
}  // namespace

TEST_CASE("clock hold: a low clock in motion, held until the motion stops", "[core][clock_hold]") {
  ClockHold rule;
  std::int64_t now = 0;
  // The first time, the card is given the time to raise its clock by itself.
  for (; now < ClockHold::kFirstConfirmUs; now += kStep) CHECK_FALSE(rule.read(now, kLow));
  CHECK(rule.read(now, kLow));
  // The rate is good again: held all the same.
  now += kStep;
  for (const std::int64_t end = now + 20 * kStep; now < end; now += kStep) {
    CHECK(rule.read(now, {.moving = true, .clock_mhz = 2250, .held_mhz = 2250}));
  }
  const std::int64_t last = now - kStep;
  for (; now < last + ClockHold::kCalmUs; now += kStep) CHECK(rule.read(now, {.held_mhz = 2250}));
  CHECK_FALSE(rule.read(now, {.held_mhz = 2250}));
  // Motion again: confirmed again, sooner.
  CHECK_FALSE(rule.read(now + kStep, kLow));
  CHECK_FALSE(rule.read(now + 2 * kStep, kLow));
  CHECK(rule.read(now + 3 * kStep, kLow));
}

TEST_CASE("clock hold: never without a need", "[core][clock_hold]") {
  ClockReading r = kLow;
  SECTION("the card is already as fast") {
    r.clock_mhz = 2800;
  }
  SECTION("the screen bounds the rate") {
    r.short_of = false;
  }
  SECTION("nothing moves") {
    r.moving = false;
  }
  SECTION("no steady clock known") {
    r.held_mhz = 0;
  }
  ClockHold rule;
  for (std::int64_t now = 0; now < 30 * kStep; now += kStep) CHECK_FALSE(rule.read(now, r));
}

TEST_CASE("clock hold: one low reading is not enough", "[core][clock_hold]") {
  ClockHold rule;
  for (std::int64_t now = 0; now < 30 * kStep; now += kStep) {
    ClockReading r = kLow;
    if (now / kStep % 2 == 1) r.clock_mhz = 2600;
    CHECK_FALSE(rule.read(now, r));
  }
}
