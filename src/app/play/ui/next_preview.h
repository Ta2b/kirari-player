// The image of the "Next episode" card: a keyframe of the next episode, taken just after its opening so as to
// spoil nothing (its end known through theme_cache.h, the episode comparison having kept it for both),
// otherwise at kFallbackShare of its duration. Read in the background as soon as the next episode is known,
// by a single-threaded software decoder (media/keyframe_preview.h): a single frame, a few ms. The reading
// thread only touches a state it shares: a read stuck on a silent share is left to its fate
// (stop_or_abandon) instead of freezing the window at the next episode or at closing.
#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "app/play/player/pumped_task.h"
#include "app/play/ui/controls_draw.h"
#include "app/play/ui/preview_texture.h"
#include "media/keyframe_preview.h"

namespace kirari::app::play {

class NextPreview {
 public:
  static constexpr double kFallbackShare = 0.1;
  static constexpr std::int64_t kAfterOpeningUs = 3'000'000;

  NextPreview() : texture_(preview_pixels(kNextImageWidth, kPreviewMaxScale)) {}
  ~NextPreview();
  NextPreview(const NextPreview&) = delete;
  NextPreview& operator=(const NextPreview&) = delete;

  // The interface's scale: the image is read again at the size it is drawn.
  void set_scale(float scale);
  // The next episode (nothing: no preview); store: themes.tsv. The same file keeps its image.
  void set(std::optional<std::filesystem::path> next, std::filesystem::path store);
  // The image has arrived since the last call: the interface is recomposed to show it.
  bool take_fresh();
  // The image, if it is ready. Interface thread.
  std::optional<PreviewTile> tile();
  void release_texture() { texture_.release(); }

 private:
  struct Shared {
    std::mutex mutex;
    std::optional<std::filesystem::path> next;
    std::shared_ptr<const media::PreviewImage> image;
    bool fresh = false;
  };
  static void run(const std::stop_token& stop, Shared& shared, const std::filesystem::path& next,
                  const std::filesystem::path& store, int width);
  void start_reading(std::filesystem::path next);
  void stop_reading();

  std::filesystem::path store_;
  int width_ = preview_pixels(kNextImageWidth, 1.0F);
  std::shared_ptr<Shared> shared_ = std::make_shared<Shared>();
  std::jthread thread_;
  ExitFlag exited_;
  PreviewTexture texture_;
};

}  // namespace kirari::app::play
