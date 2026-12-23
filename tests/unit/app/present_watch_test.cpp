// The presentation guard without a driver (app/play/session/present_watch.h): its clock injected, and the
// file that turns presentation feedback off only after two freezes.
#include "app/play/session/present_watch.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>

namespace kirari::app::play {
namespace {

std::atomic<std::int64_t> g_now_us{1'000'000};

std::int64_t fake_now_us() {
  return g_now_us.load();
}

TEST_CASE(
    "Presentation guard: one freeze is noted, a second one with the same driver confirms it (E24-01, "
    "E57-10)",
    "[app][present_watch]") {
  const std::string key = present_stall_key("NVIDIA GeForce RTX 4070 Laptop GPU", 0x9b404000U);
  const std::int64_t now = 1'800'000'000;
  const std::string first = present_stall_record("", key, now);
  CHECK(confirmed_present_stall(first).empty());
  const std::string second = present_stall_record(first, key, now + 3600);
  CHECK(confirmed_present_stall(second) == key);
  CHECK(confirmed_present_stall(present_stall_record(second, key, now + 7200)) == key);
  // Another driver, or two freezes a long time apart, start again from a first freeze.
  const std::string other = present_stall_key("NVIDIA GeForce RTX 4070 Laptop GPU", 0x9b414000U);
  CHECK(confirmed_present_stall(present_stall_record(first, other, now + 60)).empty());
  CHECK(confirmed_present_stall(present_stall_record(first, key, now + kPresentStallConfirmS + 1)).empty());
  CHECK(confirmed_present_stall(present_stall_record(first, key, now - 1)).empty());
  // The older file, the key alone, stays confirmed; Windows line endings read the same.
  CHECK(confirmed_present_stall(key + "\r\n") == key);
  CHECK(confirmed_present_stall("").empty());
}

TEST_CASE("Presentation guard: a guarded call is timed on its clock, which a sleep does not move (E24-01)",
          "[app][present_watch]") {
  std::atomic<int> stalls{0};
  PresentWatch watch(&fake_now_us, [&](const char*, std::int64_t) { ++stalls; });
  {
    const PresentWatch::Scope call(&watch, "acquiring a swapchain image");
    // The host clock may jump by a whole sleep: the guard's clock, which stops during it, does not.
    std::this_thread::sleep_for(std::chrono::milliseconds(700));
    CHECK(stalls.load() == 0);
    g_now_us += 5'000'000;  // five seconds inside the call, on the guard's clock
    for (int i = 0; i < 40 && stalls.load() == 0; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(stalls.load() == 1);
  }
  // Said once per guarded call, and a call that returned is no freeze.
  g_now_us += 10'000'000;
  std::this_thread::sleep_for(std::chrono::milliseconds(600));
  CHECK(stalls.load() == 1);
}

TEST_CASE("Presentation guard: without feedback too, with more patience", "[app][present_watch]") {
  using enum PresentLevel;
  for (const PresentLevel level : {Wayland, Wait, Timing, TimingAbsolute})
    for (const bool wayland : {false, true}) CHECK(stall_limit(level, wayland, false) == kPresentStallLimit);
  // The driver offers no feedback, --no-present, or two freezes turned it off: nothing else would end a
  // frozen window.
  CHECK(stall_limit(Open, false, false) == kOpenStallLimit);
  CHECK(kOpenStallLimit > kPresentStallLimit);
  // A hidden window, or a software device behind its networks, holds the call without a freeze.
  CHECK_FALSE(stall_limit(Open, true, false));
  CHECK_FALSE(stall_limit(Open, false, true));

  std::atomic<int> stalls{0};
  PresentWatch watch(&fake_now_us, [&](const char*, std::int64_t) { ++stalls; }, kOpenStallLimit);
  const PresentWatch::Scope call(&watch, "acquiring a swapchain image");
  g_now_us += 20'000'000;
  std::this_thread::sleep_for(std::chrono::milliseconds(600));
  CHECK(stalls.load() == 0);
  g_now_us += 11'000'000;
  for (int i = 0; i < 40 && stalls.load() == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK(stalls.load() == 1);
}

}  // namespace
}  // namespace kirari::app::play
