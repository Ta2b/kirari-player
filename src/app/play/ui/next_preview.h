// The image of the "Next episode" card: a keyframe of the next episode, taken just after its opening so as to
// spoil nothing (its end known through theme_cache.h, the episode comparison having kept it for both),
// otherwise at kFallbackShare of its duration. Read in the background as soon as the next episode is known,
// by a single-threaded software decoder (media/keyframe_preview.h): a single frame, a few ms.
#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "app/play/ui/controls_draw.h"
#include "app/play/ui/preview_texture.h"
#include "media/keyframe_preview.h"

namespace kirari::app::play {

class NextPreview {
 public:
  static constexpr int kWidth = 320;
  static constexpr double kFallbackShare = 0.1;
  static constexpr std::int64_t kAfterOpeningUs = 3'000'000;

  NextPreview() : texture_(kWidth) {}
  ~NextPreview();
  NextPreview(const NextPreview&) = delete;
  NextPreview& operator=(const NextPreview&) = delete;

  // The next episode (nothing: no preview); store: themes.tsv. The same file keeps its image.
  void set(std::optional<std::filesystem::path> next, std::filesystem::path store);
  // The image has arrived since the last call: the interface is recomposed to show it.
  bool take_fresh();
  // The image, if it is ready. Interface thread.
  std::optional<PreviewTile> tile();
  void release_texture() { texture_.release(); }

 private:
  void run(const std::stop_token& stop, const std::filesystem::path& next,
           const std::filesystem::path& store);

  std::mutex mutex_;
  std::optional<std::filesystem::path> next_;
  std::shared_ptr<const media::PreviewImage> image_;
  bool fresh_ = false;
  std::jthread thread_;
  PreviewTexture texture_;
};

}  // namespace kirari::app::play
