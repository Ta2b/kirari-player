// The log of the player's channels, read back by a test.
#pragma once

#include <algorithm>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <spdlog/sinks/callback_sink.h>
#include <spdlog/sinks/null_sink.h>

#include "core/log.h"

namespace kirari::app::play::test {

// Keeps the lines logged while it lives.
class CapturedLog {
 public:
  CapturedLog() {
    install_log_sinks(
        {std::make_shared<spdlog::sinks::callback_sink_mt>([this](const spdlog::details::log_msg& msg) {
          lines.emplace_back(msg.payload.begin(), msg.payload.end());
        })},
        spdlog::level::info);
  }
  CapturedLog(const CapturedLog&) = delete;
  CapturedLog& operator=(const CapturedLog&) = delete;
  CapturedLog(CapturedLog&&) = delete;
  CapturedLog& operator=(CapturedLog&&) = delete;
  ~CapturedLog() {
    install_log_sinks({std::make_shared<spdlog::sinks::null_sink_mt>()}, spdlog::level::info);
  }
  // The first line that starts with prefix; empty without one.
  std::string line(std::string_view prefix) const {
    const auto found =
        std::ranges::find_if(lines, [&](const std::string& l) { return l.starts_with(prefix); });
    return found != lines.end() ? *found : std::string{};
  }
  std::vector<std::string> lines;
};

}  // namespace kirari::app::play::test
