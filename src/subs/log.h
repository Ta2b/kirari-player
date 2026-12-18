// Log channel of the subs module: the convention is core/log.h's. Internal header, included by the module's
// .cpp files only.
#pragma once

#include <memory>

#include "core/log.h"

namespace kirari::subs {

// A new channel, which shares the sinks installed by app; each object keeps its own.
inline std::shared_ptr<spdlog::logger> make_logger() {
  return log_channel("subs");
}

}  // namespace kirari::subs
