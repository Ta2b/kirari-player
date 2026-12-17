// Unix time of the host, on the wall clock: the dates written into a file or sent to the network (relaunch,
// list tokens, update check, Discord's remaining time). A duration is measured on host_now_us (core/clock.h),
// which the wall clock can move backwards. Part of core_types: no dependency outside the standard library.
#pragma once

#include <chrono>
#include <cstdint>

namespace kirari::core {

inline std::int64_t unix_now_s() {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::seconds>(now).count();
}

inline std::int64_t unix_now_ms() {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
}

}  // namespace kirari::core
