// A step libplacebo gave up on after a failure (render_faults.h): told once, tried again, further and further
// apart while it keeps failing.
#include "app/play/screen/render_faults.h"

#include <cstdint>

#include <catch2/catch_test_macros.hpp>

using kirari::app::play::RenderFaults;

namespace {
constexpr std::uint32_t kTexture = 1U << 0U;
constexpr std::uint32_t kHooks = 1U << 10U;
constexpr std::int64_t kFrameUs = 10'000;
}  // namespace

TEST_CASE("render faults: a passing failure is told once and tried again", "[app][screen]") {
  RenderFaults faults;
  CHECK_FALSE(faults.seen(0, 0).tell);
  CHECK_FALSE(faults.seen(0, 0).retry);
  const RenderFaults::Action first = faults.seen(kTexture, 0);
  CHECK(first.tell);
  CHECK_FALSE(first.retry);  // not at once: video memory is still full
  std::int64_t at = 0;
  while (!faults.seen(kTexture, at).retry) at += kFrameUs;
  CHECK(at == RenderFaults::kFirstRetryUs);
  // It succeeds: nothing more to do.
  for (int i = 0; i < 1000; ++i) CHECK_FALSE(faults.seen(0, at += kFrameUs).retry);
  // A second failure, later: known already, tried again just as soon.
  const std::int64_t again = at;
  CHECK_FALSE(faults.seen(kTexture, at).tell);
  while (!faults.seen(kTexture, at).retry) at += kFrameUs;
  CHECK(at - again == RenderFaults::kFirstRetryUs);
}

TEST_CASE("render faults: a lasting failure is tried less and less often", "[app][screen]") {
  RenderFaults faults;
  int told = 0;
  int tries = 0;
  constexpr std::int64_t kHourUs = 3'600'000'000;
  for (std::int64_t at = 0; at < kHourUs; at += 100'000) {
    // Another step fails too, after a while.
    const RenderFaults::Action action = faults.seen(at < kHourUs / 2 ? kHooks : kHooks | kTexture, at);
    told += action.tell ? 1 : 0;
    tries += action.retry ? 1 : 0;
  }
  CHECK(told == 2);
  CHECK(tries >= 60);
  CHECK(tries <= 70);
}
