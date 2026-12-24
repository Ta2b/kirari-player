// close_log, in a binary of its own: it closes spdlog for the whole process, and the other log tests
// (log_test.cpp) would not recover.
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/callback_sink.h>

#include "../../support/scratch_dir.h"
#include "core/log.h"

TEST_CASE("Log: close_log flushes the file, and a log call after it does not crash (A18-01)", "[log]") {
  const std::filesystem::path file = kirari::test::scratch_root() / "kirari-log-close-test.log";
  std::filesystem::remove(file);
  // Like main.cpp: a file sink behind an asynchronous logger.
  kirari::install_log_sinks({std::make_shared<spdlog::sinks::basic_file_sink_mt>(file.string(), true)},
                            spdlog::level::info, true);
  kirari::log_channel("app")->info("line before closing");
  kirari::close_log();
  std::ifstream in(file);
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  CHECK(text.contains("line before closing"));
  // A detached thread that answers after shutdown: nothing is written, nothing crashes.
  kirari::log_channel("app")->info("line after closing");
  kirari::log_channel("new")->warn("channel created after closing");
  kirari::close_log();  // a second shutdown (std::terminate handler) does not crash either
  in.close();
  std::filesystem::remove(file);
}

TEST_CASE("Log: sinks installed after close_log start a new log", "[log]") {
  int lines = 0;
  const auto counted = [&lines] {
    return std::make_shared<spdlog::sinks::callback_sink_mt>(
        [&lines](const spdlog::details::log_msg&) { ++lines; });
  };
  kirari::install_log_sinks({counted()}, spdlog::level::info);
  kirari::log_channel("app")->info("first log");
  kirari::close_log();
  kirari::log_channel("app")->info("line after closing");
  CHECK(lines == 1);
  kirari::install_log_sinks({counted()}, spdlog::level::info, true);
  kirari::log_channel("app")->info("second log");
  kirari::close_log();  // writes the queue
  CHECK(lines == 2);
}

// std::_Exit after a stuck closing skips close_log: the cause line must be in the file before it (E60-01).
// A slow writer shows that flush_log waits for the queue instead of only posting a flush request.
TEST_CASE("Log: flush_log writes the asynchronous queue without closing the log (E60-01)", "[log]") {
  const std::filesystem::path file = kirari::test::scratch_root() / "kirari-log-flush-test.log";
  std::filesystem::remove(file);
  auto slow = std::make_shared<spdlog::sinks::callback_sink_mt>(
      [](const spdlog::details::log_msg&) { std::this_thread::sleep_for(std::chrono::milliseconds(2)); });
  kirari::install_log_sinks({slow, std::make_shared<spdlog::sinks::basic_file_sink_mt>(file.string(), true)},
                            spdlog::level::info, true);
  for (int i = 0; i < 50; ++i) kirari::log_channel("app")->info("line {}", i);
  kirari::log_channel("app")->warn("closing the chain blocked");
  REQUIRE(kirari::flush_log(std::chrono::seconds(10)));
  std::ifstream in(file);
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  CHECK(text.contains("line 49"));
  CHECK(text.contains("closing the chain blocked"));
  in.close();
  kirari::close_log();
  CHECK(kirari::flush_log(std::chrono::milliseconds(10)));  // closed: nothing left to write
  std::filesystem::remove(file);
}

// A writer stuck in the disk: flush_log gives up after its limit, the exit that follows is not held up.
TEST_CASE("Log: flush_log is bounded by its limit when the writer is stuck (E60-01)", "[log]") {
  std::atomic<bool> held{true};
  auto stuck = std::make_shared<spdlog::sinks::callback_sink_mt>([&](const spdlog::details::log_msg&) {
    while (held) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  });
  kirari::install_log_sinks({stuck}, spdlog::level::info, true);
  kirari::log_channel("app")->info("stuck line");
  const auto from = std::chrono::steady_clock::now();
  CHECK_FALSE(kirari::flush_log(std::chrono::milliseconds(50)));
  CHECK(std::chrono::steady_clock::now() - from < std::chrono::seconds(5));
  held = false;
  kirari::close_log();
}
