// Waiting for a deadline to the microsecond: a coarse system wait until 1.5 ms (2.5 ms on Windows and macOS)
// before the deadline, then a precise absolute wait. Pure function; the caller does the waits
// (SDL_WaitEventTimeout, then sleep_until_precise from loop_wait.cpp).
#pragma once

#include <algorithm>
#include <cstdint>

namespace kirari::core {

inline constexpr std::int64_t kWaitMarginUs = 1500;
// On Windows, the coarse wait (SDL_WaitEventTimeout) sleeps like Sleep, which slips by 1 to 2 ms even with
// timeBeginPeriod(1): a 1.5 ms margin let the wake-up fall after the deadline (the round that picks the frame
// late by a fraction of a period at 165 Hz). The high-resolution timer does the rest. macOS delays such a
// wait too, to group its timers with others: 1.4 ms past a deadline of 4 ms on a hosted Mac, the best of
// five.
inline constexpr std::int64_t kWaitMarginWideUs = 2500;

struct WaitPlan {
  std::int64_t coarse_ms = 0;         // coarse wait (0: go straight to the precise one)
  std::int64_t precise_until_us = 0;  // deadline of the absolute wait
};

inline WaitPlan wait_plan(std::int64_t now_us, std::int64_t deadline_us,
                          std::int64_t margin_us = kWaitMarginUs) {
  const std::int64_t room = deadline_us - now_us - margin_us;
  return {.coarse_ms = std::max<std::int64_t>(room / 1000, 0), .precise_until_us = deadline_us};
}

}  // namespace kirari::core
