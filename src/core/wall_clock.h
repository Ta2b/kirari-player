// Unix time of the host and its day, on the wall clock: the dates written into a file or sent to the network
// (relaunch, list tokens, update check, Discord's remaining time). A duration is measured on host_now_us
// (core/clock.h), which the wall clock can move backwards. Part of core_types: no dependency outside the
// standard library.
#pragma once

#include <chrono>
#include <cstdint>
#include <ctime>
#include <format>
#include <string>

namespace kirari::core {

inline std::int64_t unix_now_s() {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::seconds>(now).count();
}

inline std::int64_t unix_now_ms() {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
}

// The day of this Unix time where the user lives, "YYYY-MM-DD": the date of a file they read. Not
// std::chrono::current_zone, which throws where the system has no time zone database.
inline std::string local_day(std::int64_t unix_s) {
  const auto at = static_cast<std::time_t>(unix_s);
  std::tm local{};
#ifdef _WIN32
  localtime_s(&local, &at);
#else
  localtime_r(&at, &local);
#endif
  return std::format("{:04}-{:02}-{:02}", local.tm_year + 1900, local.tm_mon + 1, local.tm_mday);
}
inline std::string local_today() {
  return local_day(unix_now_s());
}

}  // namespace kirari::core
