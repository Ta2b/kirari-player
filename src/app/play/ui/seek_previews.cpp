// Thumbnails when hovering over the bar (seek_previews.h).
#include "app/play/ui/seek_previews.h"

#include <algorithm>
#include <utility>

#include "app/play/system/background_thread.h"
#include "core/log.h"

namespace kirari::app::play {

SeekPreviews::SeekPreviews() : texture_(kWidth) {}

SeekPreviews::~SeekPreviews() {
  stop_reading();
}

// The stop wakes the thread's wait (condition_variable_any with its stop_token).
void SeekPreviews::stop_reading() {
  stop_or_abandon("thumbnails", std::move(thread_), exited_.finished(), shared_);
}

void SeekPreviews::set_file(std::filesystem::path file) {
  {
    const std::scoped_lock lock(shared_->mutex);
    if (file == shared_->file) return;
    shared_->file = std::move(file);
    ++shared_->generation;
    shared_->cache.clear();
    shared_->wanted.reset();
    shared_->failed = false;
    shared_->fresh = false;
  }
  // A thread still reading the previous file (stuck on a share) does not serve the new one: the next hover
  // starts another.
  stop_reading();
}

bool SeekPreviews::take_fresh() {
  const std::scoped_lock lock(shared_->mutex);
  return std::exchange(shared_->fresh, false);
}

bool SeekPreviews::usable() const {
  const std::scoped_lock lock(shared_->mutex);
  return !shared_->failed && !shared_->file.empty();
}

// --- Background thread ---

void SeekPreviews::run(const std::stop_token& stop, Shared& shared) {
  std::optional<media::KeyframePreview> reader;
  std::uint64_t opened = 0;
  while (true) {
    std::unique_lock lock(shared.mutex);
    shared.wake.wait(lock, stop, [&] { return shared.wanted.has_value() && !shared.failed; });
    if (stop.stop_requested() || !shared.wanted) return;
    const std::int64_t slice = *shared.wanted;
    const std::uint64_t generation = shared.generation;
    const std::filesystem::path file = shared.file;
    lock.unlock();

    if (!reader || opened != generation) {
      reader.reset();
      auto made = media::KeyframePreview::open(file, kWidth, stop);
      if (stop.stop_requested()) return;
      if (!made) {
        log_channel("app")->info("seek bar thumbnails: {}", made.error().detail);
        const std::scoped_lock failed(shared.mutex);
        if (shared.generation == generation) shared.failed = true;
        continue;
      }
      reader = std::move(*made);
      opened = generation;
    }
    // The middle of the slice: the keyframe that precedes it most often falls inside it.
    auto image = reader->at(slice * kSliceUs + kSliceUs / 2);
    if (stop.stop_requested()) return;
    const std::scoped_lock done(shared.mutex);
    if (shared.generation != generation) continue;
    if (shared.wanted == slice) shared.wanted.reset();
    if (shared.cache.size() >= kCached) {  // the one furthest from the requested slice goes
      const auto far = std::ranges::max_element(
          shared.cache, {}, [&](const auto& entry) { return std::abs(entry.first - slice); });
      shared.cache.erase(far);
    }
    // An unreadable frame stays noted (null): it is not requested again at each interface frame.
    shared.cache[slice] = image ? std::make_shared<const media::PreviewImage>(std::move(*image)) : nullptr;
    shared.fresh = image.has_value();
  }
}

// --- Interface side ---

std::optional<PreviewTile> SeekPreviews::tile(std::int64_t at_us) {
  const std::int64_t slice = std::max<std::int64_t>(at_us, 0) / kSliceUs;
  std::shared_ptr<const media::PreviewImage> found;
  {
    const std::scoped_lock lock(shared_->mutex);
    if (shared_->failed || shared_->file.empty()) return std::nullopt;
    if (const auto it = shared_->cache.find(slice); it != shared_->cache.end() && it->second) {
      found = it->second;
    } else {
      if (it == shared_->cache.end()) shared_->wanted = slice;
      // Meanwhile: the closest one already read.
      std::int64_t best = -1;
      for (const auto& [at, image] : shared_->cache)
        if (image && (best < 0 || std::abs(at - slice) < best)) {
          best = std::abs(at - slice);
          found = image;
        }
    }
  }
  if (!thread_.joinable()) {
    exited_ = ExitFlag{};
    thread_ =
        background_thread("thumbnails", [shared = shared_, exited = exited_](const std::stop_token& stop) {
          const ExitFlag::Mark mark = exited.mark();
          run(stop, *shared);
        });
  }
  shared_->wake.notify_one();
  if (!found) return std::nullopt;
  return texture_.show(found);
}

void SeekPreviews::release_texture() {
  texture_.release();
}

}  // namespace kirari::app::play
