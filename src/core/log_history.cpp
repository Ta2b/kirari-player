// The log's last lines in memory (log_history.h).
#include "core/log_history.h"

#include <algorithm>
#include <ctime>
#include <format>
#include <memory>
#include <utility>

#include <spdlog/details/log_msg.h>
#include <spdlog/details/os.h>
#include <spdlog/sinks/base_sink.h>

namespace kirari {
namespace {

class HistorySink final : public spdlog::sinks::base_sink<std::mutex> {
 public:
  explicit HistorySink(LogHistory& history) : history_(history) {}

 protected:
  void sink_it_(const spdlog::details::log_msg& msg) override {
    const std::tm at = spdlog::details::os::localtime(spdlog::log_clock::to_time_t(msg.time));
    history_.add({.time = std::format("{:02}:{:02}:{:02}", at.tm_hour, at.tm_min, at.tm_sec),
                  .module = std::string(msg.logger_name.data(), msg.logger_name.size()),
                  .text = std::string(msg.payload.data(), msg.payload.size()),
                  .level = msg.level});
  }
  void flush_() override {}

 private:
  LogHistory& history_;
};

}  // namespace

void LogHistory::add(LogLine line) {
  const std::scoped_lock lock(mutex_);
  if (lines_.size() == kKept) lines_.pop_front();
  lines_.push_back(std::move(line));
  ++received_;
}

std::uint64_t LogHistory::received() const {
  const std::scoped_lock lock(mutex_);
  return received_;
}

std::vector<LogLine> LogHistory::read_from(std::uint64_t& from) const {
  const std::scoped_lock lock(mutex_);
  const std::uint64_t oldest = received_ - lines_.size();
  const std::uint64_t skipped = std::clamp(from, oldest, received_) - oldest;
  from = received_;
  return {lines_.begin() + static_cast<std::ptrdiff_t>(skipped), lines_.end()};
}

LogHistory& log_history() {
  static LogHistory history;
  return history;
}

spdlog::sink_ptr log_history_sink(LogHistory& history) {
  return std::make_shared<HistorySink>(history);
}

}  // namespace kirari
