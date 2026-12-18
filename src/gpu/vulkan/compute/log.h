// Log channel of the vk_compute module. Internal header, included by the .cpp files only.
#pragma once

#include <memory>

#include <spdlog/logger.h>

namespace kirari::gpu::vk {

// The "vk_compute" channel (core/log.h): in a backend, it logs through the player's callback. Each object of
// the module that logs keeps its own.
std::shared_ptr<spdlog::logger> make_logger();

}  // namespace kirari::gpu::vk
