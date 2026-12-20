// A wait on a condition instead of a fixed sleep: a test that sleeps 100 ms and then checks fails on a loaded
// runner (TSan, ASan, ctest -j) without a defect in the code; this one only waits as long as needed, up to a
// deadline far beyond any normal delay.
#pragma once

#include <chrono>
#include <thread>

namespace kirari::test {

// True as soon as condition() is, false if it still is not after timeout.
template <class Condition>
bool eventually(Condition&& condition, std::chrono::milliseconds timeout = std::chrono::milliseconds(5'000)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!condition()) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return true;
}

}  // namespace kirari::test
