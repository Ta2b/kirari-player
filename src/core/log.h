// Player log: spdlog, one named channel per module, sinks installed by app.
//
// Convention, the same for all modules:
// - a module logs through log_channel("<module>"), never through the default logger nor through spdlog's
//   global registry; its log.h header only names the channel;
// - app calls install_log_sinks() at startup, from main, before starting the threads; all channels created
//   afterwards share one dispatcher, so that a sink installed later (file, OSD) also receives their messages;
// - the level of a channel is that of the default logger when it is created;
// - a backend loaded at run time logs through the BackendInit::log callback (gpu/backend.h), which app links
//   to a channel: its own channels go there through install_module_log_sinks(), without touching the default
//   logger. With a shared spdlog (vcpkg's spdlog.dll on Windows), the registry and the default logger are the
//   player's; setting the callback there would make it call itself, under the dispatcher's lock.
// Target kirari::core_log: depends on spdlog only, as a private dependency of the modules.
#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <string_view>
#include <vector>

#include <spdlog/common.h>
#include <spdlog/logger.h>

namespace kirari {

// The module's channel: the sinks of the default logger at the time of the call, shared and not copied, its
// level and its flush level; or, after install_module_log_sinks in this binary, the binary's dispatcher at
// its level. The channel does not enter spdlog's registry.
std::shared_ptr<spdlog::logger> log_channel(std::string_view module);

// Replaces the sinks of all channels with sinks, at level level. The first call, or the first one after
// close_log, sets a single dispatcher in the default logger; the following ones only change its contents.
// asynchronous (read by a call that sets the dispatcher): lines go through a bounded queue (kLogQueue, the
// oldest lost if it overflows) and a spdlog thread writes the sinks; the logging thread does not wait for the
// disk.
inline constexpr std::size_t kLogQueue = 8192;
void install_log_sinks(std::vector<spdlog::sink_ptr> sinks, spdlog::level::level_enum level,
                       bool asynchronous = false);

// For a library loaded at run time (a backend): the channels this binary creates afterwards write to sinks,
// at level level, through a dispatcher private to the binary (core_log is static: each one has its own). The
// default logger and spdlog's registry stay as they are. The first call sets the dispatcher; the following
// ones only change its contents, which the channels already created follow.
void install_module_log_sinks(std::vector<spdlog::sink_ptr> sinks, spdlog::level::level_enum level);

// Runs body and returns its code; an exception that escapes it is logged (channel "app", critical level) and
// counts as code 1. The log is not closed: the caller ends with close_log().
int run_logged(const std::function<int()>& body);

// Flushes and closes the log (spdlog::shutdown): the asynchronous queue is written up to its last line.
// Nothing logs afterwards, unless install_log_sinks starts a new log.
void close_log();

// Writes every line logged so far and flushes the sinks, waiting for the asynchronous queue at most limit;
// the log stays open. For an exit that skips close_log (std::_Exit after a stuck closing) or a reader of the
// file (the problem report). False if the queue was not written in time.
bool flush_log(std::chrono::milliseconds limit);

// std::set_terminate: the cause (the current exception, if any) is logged, the log closed by close_log(),
// then std::abort(). A std::terminate does not lose the last lines.
void install_terminate_flush();

}  // namespace kirari
