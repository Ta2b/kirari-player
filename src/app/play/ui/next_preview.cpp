// The image of the "Next episode" card (next_preview.h).
#include "app/play/ui/next_preview.h"

#include <utility>

#include "app/play/session/theme_cache.h"
#include "app/play/system/background_thread.h"
#include "core/log.h"

namespace kirari::app::play {

NextPreview::~NextPreview() {
  stop_reading();
}

void NextPreview::stop_reading() {
  stop_or_abandon("next preview", std::move(thread_), exited_.finished(), shared_);
}

void NextPreview::set(std::optional<std::filesystem::path> next, std::filesystem::path store) {
  {
    const std::scoped_lock lock(shared_->mutex);
    if (next == shared_->next) return;
    shared_->next = next;
    shared_->image.reset();
    shared_->fresh = false;
  }
  stop_reading();
  if (!next) return;
  exited_ = ExitFlag{};
  thread_ = background_thread("next preview", [shared = shared_, exited = exited_, file = std::move(*next),
                                               store = std::move(store)](const std::stop_token& stop) {
    const ExitFlag::Mark mark = exited.mark();
    run(stop, *shared, file, store);
  });
}

bool NextPreview::take_fresh() {
  const std::scoped_lock lock(shared_->mutex);
  return std::exchange(shared_->fresh, false);
}

std::optional<PreviewTile> NextPreview::tile() {
  std::shared_ptr<const media::PreviewImage> image;
  {
    const std::scoped_lock lock(shared_->mutex);
    image = shared_->image;
  }
  if (!image) return std::nullopt;
  return texture_.show(image);
}

void NextPreview::run(const std::stop_token& stop, Shared& shared, const std::filesystem::path& next,
                      const std::filesystem::path& store) {
  auto reader = media::KeyframePreview::open(next, kWidth, stop);
  if (stop.stop_requested()) return;
  if (!reader) {
    log_channel("app")->info("next episode preview: {}", reader.error().detail);
    return;
  }
  std::int64_t target =
      static_cast<std::int64_t>(static_cast<double>(reader->duration_us()) * kFallbackShare);
  if (const auto themes = cached_themes(store, next); themes && themes->opening)
    target = themes->opening->end_us + kAfterOpeningUs;
  if (stop.stop_requested()) return;
  auto image = reader->at(target);
  if (stop.stop_requested()) return;
  if (!image) {
    log_channel("app")->info("next episode preview: {}", image.error().detail);
    return;
  }
  const std::scoped_lock lock(shared.mutex);
  if (shared.next != next) return;
  shared.image = std::make_shared<const media::PreviewImage>(std::move(*image));
  shared.fresh = true;
}

}  // namespace kirari::app::play
