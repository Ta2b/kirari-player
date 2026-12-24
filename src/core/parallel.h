// One computation shared between the calling thread and a few others (start_task, core/thread.h), for what
// the player waits for: the pipelines and the checks of a chain that opens.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <expected>
#include <future>
#include <memory>
#include <string_view>
#include <thread>
#include <vector>

#include "core/thread.h"
#include "core/types.h"

namespace kirari {

// The threads of such a computation, the calling one included: at the most `most`, and one processor left to
// the playback. processors: 0 when the system does not say.
inline unsigned working_threads(unsigned most, unsigned processors = std::thread::hardware_concurrency()) {
  return std::clamp(processors, 2U, most + 1) - 1;
}

// Runs part(k) for each k under count on at the most `threads` threads, the calling one included: each takes
// the next k when it is free. A thread that the system refuses only makes it longer. As from a loop, the
// first exception of a part leaves here, once the parts under way are over; those that nobody had taken are
// not run.
template <class Part>
void in_parallel(std::string_view name, std::size_t count, unsigned threads, const Part& part) {
  std::atomic<std::size_t> next{0};
  std::atomic<bool> stopped{false};
  std::exception_ptr failure;
  const auto work = [&]() noexcept {
    try {
      for (std::size_t k = next++; k < count; k = next++) part(k);
    } catch (...) {
      next = count;
      if (!stopped.exchange(true)) failure = std::current_exception();
    }
    return true;
  };
  std::vector<std::shared_ptr<std::future<std::expected<bool, Refusal>>>> others;
  for (std::size_t k = 1; k < std::min<std::size_t>(threads, count); ++k)
    others.push_back(start_task<bool>(name, work));
  work();
  others.clear();  // waits for them (start_task)
  if (failure) std::rethrow_exception(failure);
}

}  // namespace kirari
