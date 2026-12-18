// The channels of a backend library (core/log.h) to the player's BackendInit::log callback, for each backend
// loaded at run time (Vulkan, CUDA). With several backends created, the last callback receives everything.
#pragma once

#include <memory>
#include <string>
#include <string_view>

#include <spdlog/sinks/callback_sink.h>

#include "core/log.h"
#include "gpu/backend.h"

namespace kirari::gpu {

inline BackendLogLevel level_of(spdlog::level::level_enum level) {
  switch (level) {
    case spdlog::level::trace:
    case spdlog::level::debug:
      return BackendLogLevel::Debug;
    case spdlog::level::info:
      return BackendLogLevel::Info;
    case spdlog::level::warn:
      return BackendLogLevel::Warn;
    default:
      return BackendLogLevel::Error;
  }
}

// Through the library's dispatcher and not through the default logger: under Windows, spdlog.dll is shared
// with the player, whose callback writes into that logger; it would call itself there ("resource deadlock
// would occur").
inline void route_module_logs(const BackendLog& log) {
  if (!log) return;
  // The channel name at the head ("[onnx] …"): the player's callback writes everything under its "backend"
  // channel, and otherwise the log that is sent does not say which module each line comes from.
  auto sink = std::make_shared<spdlog::sinks::callback_sink_mt>([log](const spdlog::details::log_msg& msg) {
    const std::string_view payload(msg.payload.data(), msg.payload.size());
    const std::string_view channel(msg.logger_name.data(), msg.logger_name.size());
    if (channel.empty()) {
      log(level_of(msg.level), payload);
      return;
    }
    std::string line;
    line.reserve(channel.size() + 3 + payload.size());
    line.append("[").append(channel).append("] ").append(payload);
    log(level_of(msg.level), line);
  });
  install_module_log_sinks({sink}, spdlog::level::debug);
}

}  // namespace kirari::gpu
