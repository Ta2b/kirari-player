// Log channel of the lower module: the convention is that of core/log.h. Internal header, included by the
// module's .cpp files only.
#pragma once

#include <memory>

#include "core/log.h"

namespace kirari::lower {

// The module's channel (cached by log_channel), which shares the sinks installed by app.
inline std::shared_ptr<spdlog::logger> make_logger() {
  return log_channel("lower");
}

}  // namespace kirari::lower
