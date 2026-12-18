// The log's asynchronous queue, in a binary of its own: the asynchronous log is only set once per process
// (install_log_sinks), the other log tests are synchronous.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <spdlog/sinks/callback_sink.h>

#include "core/log.h"

TEST_CASE("Journal : les lignes jetées par la file pleine sont comptées dans le journal (B20-05)", "[log]") {
  std::mutex mutex;
  std::vector<std::string> lines;
  std::atomic<bool> held{true};
  std::atomic<bool> first_seen{false};
  // The disk slowing down: the first line blocks writing while held holds.
  auto slow = std::make_shared<spdlog::sinks::callback_sink_mt>([&](const spdlog::details::log_msg& msg) {
    first_seen = true;
    while (held) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const std::scoped_lock lock(mutex);
    lines.emplace_back(msg.payload.begin(), msg.payload.end());
  });
  kirari::install_log_sinks({slow}, spdlog::level::info, true);
  kirari::log_channel("app")->info("première");
  while (!first_seen) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  constexpr std::size_t kExtra = 100;
  for (std::size_t i = 0; i < kirari::kLogQueue + kExtra; ++i)
    kirari::log_channel("app")->info("ligne {}", i);
  held = false;
  // The queue drains (the first line, the kLogQueue kept ones and the count line) before the last one, which
  // therefore does not overflow.
  for (int waited = 0; waited < 10000; ++waited) {
    {
      const std::scoped_lock lock(mutex);
      if (lines.size() >= kirari::kLogQueue + 2) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  kirari::log_channel("app")->info("dernière");
  kirari::close_log();
  const std::scoped_lock lock(mutex);
  bool counted = false;
  for (const std::string& line : lines)
    if (line.contains("lost before this one"))
      counted = line.starts_with("log: " + std::to_string(kExtra) + " line");
  CHECK(counted);
  CHECK(lines.back() == "dernière");
}
