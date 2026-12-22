#include "chain/run/host_waits.h"

#include <algorithm>

#include "core/log.h"

namespace kirari::app::play {

void HostWaits::log(std::string_view what) {
  if (us_.empty()) return;
  std::ranges::sort(us_);
  log_channel("gpu")->info("host profile · wait {}: median {:.2f} ms, p95 {:.2f} ms ({})", what,
                           static_cast<double>(us_[us_.size() / 2]) / 1000.0,
                           static_cast<double>(us_[us_.size() * 95 / 100]) / 1000.0, us_.size());
}

}  // namespace kirari::app::play
