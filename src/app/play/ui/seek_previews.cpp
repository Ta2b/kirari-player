// Thumbnails when hovering over the bar (seek_previews.h).
#include "app/play/ui/seek_previews.h"

#include <algorithm>
#include <utility>

#include "app/play/system/background_thread.h"
#include "core/log.h"

namespace kirari::app::play {

SeekPreviews::SeekPreviews() : texture_(kWidth) {}

SeekPreviews::~SeekPreviews() {
  if (thread_.joinable()) {
    thread_.request_stop();
    wake_.notify_all();
    thread_.join();
  }
}

void SeekPreviews::set_file(std::filesystem::path file) {
  const std::scoped_lock lock(mutex_);
  if (file == file_) return;
  file_ = std::move(file);
  ++generation_;
  cache_.clear();
  wanted_.reset();
  failed_ = false;
  fresh_ = false;
}

bool SeekPreviews::take_fresh() {
  const std::scoped_lock lock(mutex_);
  return std::exchange(fresh_, false);
}

bool SeekPreviews::usable() const {
  const std::scoped_lock lock(mutex_);
  return !failed_ && !file_.empty();
}

// --- Background thread ---

void SeekPreviews::run(const std::stop_token& stop) {
  std::optional<media::KeyframePreview> reader;
  std::uint64_t opened = 0;
  while (true) {
    std::unique_lock lock(mutex_);
    wake_.wait(lock, stop, [&] { return wanted_.has_value() && !failed_; });
    if (stop.stop_requested() || !wanted_) return;
    const std::int64_t slice = *wanted_;
    const std::uint64_t generation = generation_;
    const std::filesystem::path file = file_;
    lock.unlock();

    if (!reader || opened != generation) {
      reader.reset();
      auto made = media::KeyframePreview::open(file, kWidth, stop);
      if (stop.stop_requested()) return;
      if (!made) {
        log_channel("app")->info("vignettes de la barre : {}", made.error().detail);
        const std::scoped_lock failed(mutex_);
        if (generation_ == generation) failed_ = true;
        continue;
      }
      reader = std::move(*made);
      opened = generation;
    }
    // The middle of the slice: the keyframe that precedes it most often falls inside it.
    auto image = reader->at(slice * kSliceUs + kSliceUs / 2);
    if (stop.stop_requested()) return;
    const std::scoped_lock done(mutex_);
    if (generation_ != generation) continue;
    if (wanted_ == slice) wanted_.reset();
    if (cache_.size() >= kCached) {  // the one furthest from the requested slice goes
      const auto far = std::ranges::max_element(
          cache_, {}, [&](const auto& entry) { return std::abs(entry.first - slice); });
      cache_.erase(far);
    }
    // An unreadable frame stays noted (null): it is not requested again at each interface frame.
    cache_[slice] = image ? std::make_shared<const media::PreviewImage>(std::move(*image)) : nullptr;
    fresh_ = image.has_value();
  }
}

// --- Interface side ---

std::optional<PreviewTile> SeekPreviews::tile(std::int64_t at_us) {
  const std::int64_t slice = std::max<std::int64_t>(at_us, 0) / kSliceUs;
  std::shared_ptr<const media::PreviewImage> found;
  {
    const std::scoped_lock lock(mutex_);
    if (failed_ || file_.empty()) return std::nullopt;
    if (const auto it = cache_.find(slice); it != cache_.end() && it->second) {
      found = it->second;
    } else {
      if (it == cache_.end()) wanted_ = slice;
      // Meanwhile: the closest one already read.
      std::int64_t best = -1;
      for (const auto& [at, image] : cache_)
        if (image && (best < 0 || std::abs(at - slice) < best)) {
          best = std::abs(at - slice);
          found = image;
        }
    }
  }
  if (!thread_.joinable())
    thread_ = background_thread("vignettes", [this](const std::stop_token& stop) { run(stop); });
  wake_.notify_one();
  if (!found) return std::nullopt;
  return texture_.show(found);
}

void SeekPreviews::release_texture() {
  texture_.release();
}

}  // namespace kirari::app::play
