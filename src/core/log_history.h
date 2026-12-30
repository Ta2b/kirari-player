// The last lines of the log, kept in memory for the player's console (ui/log_console.h): what kirari.log
// receives, read back without opening the file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

#include <spdlog/common.h>

namespace kirari {

struct LogLine {
  std::string time;  // "18:42:10", local
  std::string module;
  std::string text;  // several lines for a report
  spdlog::level::level_enum level = spdlog::level::info;
};

// Usable from any thread: the log's writes, the interface reads.
class LogHistory {
 public:
  static constexpr std::size_t kKept = 2000;

  void add(LogLine line);
  // The number of lines ever received: it changes when there is something new to read.
  std::uint64_t received() const;
  // The kept lines from the from-th received on (0: all of them), the oldest first; from moves past the last
  // one.
  std::vector<LogLine> read_from(std::uint64_t& from) const;

 private:
  mutable std::mutex mutex_;
  std::deque<LogLine> lines_;   // under mutex_
  std::uint64_t received_ = 0;  // under mutex_
};

// The player's own, which main feeds from the log.
LogHistory& log_history();

// A sink that adds each line to history, which outlives it. Given to redacting_sink, like the file's: these
// lines are copied into public messages.
spdlog::sink_ptr log_history_sink(LogHistory& history);

}  // namespace kirari
