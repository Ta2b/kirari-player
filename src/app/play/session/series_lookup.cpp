// The series of the current video, in the background (series_lookup.h).
#include "app/play/session/series_lookup.h"

#include <algorithm>
#include <utility>

#include "app/play/system/background_thread.h"
#include "core/log.h"

namespace kirari::app::play {

std::chrono::seconds series_retry_delay(int failures) {
  constexpr std::chrono::seconds kFirst{30};
  constexpr std::chrono::seconds kLongest{300};
  const int doubled = std::clamp(failures - 1, 0, 4);
  return std::min(kLongest, kFirst * (1 << doubled));
}

SeriesLookup::SeriesLookup(std::filesystem::path file)
    : file_(std::move(file)), name_(file_episode_name(file_)) {
  if (!name_) {
    settled_ = true;
    return;
  }
  thread_ = background_thread("serie", [this](const std::stop_token& stop) { run(stop); });
}

SeriesLookup::~SeriesLookup() {
  thread_.request_stop();
}

std::optional<AniListSeries> SeriesLookup::series() const {
  const std::scoped_lock lock(mutex_);
  return series_;
}

std::optional<AniListSeries> SeriesLookup::wait(const std::stop_token& stop) {
  std::unique_lock lock(mutex_);
  changed_.wait(lock, stop, [this] { return settled_; });
  return series_;
}

std::optional<AniListSeries> SeriesLookup::wait_for(const std::stop_token& stop,
                                                    std::chrono::milliseconds patience) {
  std::unique_lock lock(mutex_);
  changed_.wait_for(lock, stop, patience, [this] { return settled_; });
  return series_;
}

void SeriesLookup::run(const std::stop_token& stop) {
  if (!name_) return;
  const std::string search = series_search(*name_);
  for (int failures = 0; !stop.stop_requested();) {
    auto asked = ask_series(search, stop);
    if (asked) {
      if (*asked)
        log_channel("app")->info("AniList : « {} » est « {} »", search, (*asked)->title);
      else
        log_channel("app")->info("AniList : « {} » inconnu", search);
      const std::scoped_lock lock(mutex_);
      series_ = std::move(*asked);
      settled_ = true;
      changed_.notify_all();
      return;
    }
    if (asked.error().code == RefusalCode::Cancelled) return;
    const std::chrono::seconds delay = series_retry_delay(++failures);
    log_channel("app")->info("AniList : {} ; nouvel essai dans {} s", asked.error().detail, delay.count());
    std::unique_lock lock(mutex_);
    changed_.wait_for(lock, stop, delay, [] { return false; });
  }
}

}  // namespace kirari::app::play
