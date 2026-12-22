// The last host waits of a readback, for the final profile of the gpu stage: memory stays bounded.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace kirari::app::play {

class HostWaits {
 public:
  void keep(std::int64_t waited_us) {
    if (us_.size() < kKept) {
      us_.push_back(waited_us);
    } else {
      us_[next_++ % kKept] = waited_us;
    }
  }
  // "host profile · wait …: median, p95 (count)" in the final log, if the wait was timed.
  void log(std::string_view what);

 private:
  static constexpr std::size_t kKept = 4096;
  std::vector<std::int64_t> us_;
  std::size_t next_ = 0;  // slot rewritten when the buffer is full
};

}  // namespace kirari::app::play
