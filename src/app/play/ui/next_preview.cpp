// L'image de la carte « Épisode suivant » (next_preview.h).
#include "app/play/ui/next_preview.h"

#include <utility>

#include "app/play/session/theme_cache.h"
#include "app/play/system/background_thread.h"
#include "core/log.h"

namespace kirari::app::play {

NextPreview::~NextPreview() {
  thread_ = {};  // arrêté et rejoint avant que l'image ne parte
}

void NextPreview::set(std::optional<std::filesystem::path> next, std::filesystem::path store) {
  {
    const std::scoped_lock lock(mutex_);
    if (next == next_) return;
    next_ = next;
    image_.reset();
    fresh_ = false;
  }
  thread_ = {};
  if (!next) return;
  thread_ = background_thread("apercu suivant", [this, file = std::move(*next), store = std::move(store)](
                                                    const std::stop_token& stop) { run(stop, file, store); });
}

bool NextPreview::take_fresh() {
  const std::scoped_lock lock(mutex_);
  return std::exchange(fresh_, false);
}

std::optional<PreviewTile> NextPreview::tile() {
  std::shared_ptr<const media::PreviewImage> image;
  {
    const std::scoped_lock lock(mutex_);
    image = image_;
  }
  if (!image) return std::nullopt;
  return texture_.show(image);
}

void NextPreview::run(const std::stop_token& stop, const std::filesystem::path& next,
                      const std::filesystem::path& store) {
  auto reader = media::KeyframePreview::open(next, kWidth, stop);
  if (stop.stop_requested()) return;
  if (!reader) {
    log_channel("app")->info("aperçu de l'épisode suivant : {}", reader.error().detail);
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
    log_channel("app")->info("aperçu de l'épisode suivant : {}", image.error().detail);
    return;
  }
  const std::scoped_lock lock(mutex_);
  if (next_ != next) return;
  image_ = std::make_shared<const media::PreviewImage>(std::move(*image));
  fresh_ = true;
}

}  // namespace kirari::app::play
