// The file of a chain that reopens may be away for a moment: on waking from sleep, the network share or the
// USB disk comes back some seconds after the window. The retries of a failing read (av/read_retry.h) only
// start once the file is open, so its opening waits here. The first opening of a video refuses at once,
// unless the player has just relaunched on it.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stop_token>
#include <type_traits>

#include "core/log.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::chrono::milliseconds kSourceReturnPause{250};
// How long the file is waited for, within the bound of its opening (kProbeLimit, 20 s): the last refusal
// still has the time to come back.
inline constexpr std::chrono::seconds kSourceReturnLimit{18};

// The file was playing a moment ago: missing, unreadable or half answered, it may come back. A file without a
// video track, or a closed window, does not change by waiting.
inline bool source_may_return(const Refusal& refusal) {
  return refusal.code == RefusalCode::MediaUnreadable || refusal.code == RefusalCode::IoFailed;
}

// read, called again while its refusal may heal, for at most patience; then its last refusal, which says more
// than a wait that ran out. stop (window closed) ends the wait at once.
template <class Read>
std::invoke_result_t<Read&> read_until_back(std::chrono::milliseconds patience, const std::stop_token& stop,
                                            Read read) {
  const auto until = std::chrono::steady_clock::now() + patience;
  std::mutex mutex;
  std::condition_variable_any stopped;
  for (bool told = false;; told = true) {
    auto result = read();
    if (result || !source_may_return(result.error())) return result;
    const auto left = until - std::chrono::steady_clock::now();
    if (left <= std::chrono::steady_clock::duration::zero() || stop.stop_requested()) return result;
    if (!told)
      log_channel("app")->warn("{}: waiting for the file, {} s at most", result.error().detail,
                               patience.count() / 1000);
    std::unique_lock lock(mutex);
    stopped.wait_for(lock, stop, std::min<std::chrono::steady_clock::duration>(left, kSourceReturnPause),
                     [] { return false; });
    if (stop.stop_requested()) return result;
  }
}

}  // namespace kirari::app::play
