// The thumbnails when hovering over the playback bar ("Previews on the progress bar" setting, off by
// default): a background thread reads the keyframe of the hovered instant (media/keyframe_preview.h) while
// playback continues, and keeps them in 2 s slices; the interface shows the closest one already ready, like
// YouTube, without ever waiting for decoding. Nothing runs as long as the bar is not hovered.
//
// Cost: one more demuxer and single-threaded software decoder, one frame per thumbnail (a few ms in 1080p
// H.264 on one core), at most kCached thumbnails at the size they are drawn, in RGBA (13 MB in 16:9 at 100 %,
// 30 MB at 150 %), kCachedBytes in all. The thread only touches a state it shares: a read stuck on a silent
// share is left to its fate (stop_or_abandon) instead of freezing the window at the next video or at closing.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "app/play/player/pumped_task.h"
#include "app/play/ui/controls_draw.h"
#include "app/play/ui/preview_texture.h"
#include "media/keyframe_preview.h"

namespace kirari::app::play {

class SeekPreviews final : public BarPreviews {
 public:
  static constexpr std::int64_t kSliceUs = 2'000'000;
  static constexpr std::size_t kCached = 160;
  static constexpr std::size_t kCachedBytes = std::size_t{40} << 20U;

  SeekPreviews();
  ~SeekPreviews() override;
  SeekPreviews(const SeekPreviews&) = delete;
  SeekPreviews& operator=(const SeekPreviews&) = delete;

  // The interface's scale: thumbnails read at another size are forgotten.
  void set_scale(float scale);
  // The current video; the previous thumbnails are forgotten. The file only opens at the first hover.
  void set_file(std::filesystem::path file);
  // A thumbnail has arrived since the last call: the interface is recomposed to show it.
  bool take_fresh();
  // The setting off or the video without thumbnails (HDR, unreadable): null for UiLook::previews.
  bool usable() const;

  std::optional<PreviewTile> tile(std::int64_t at_us) override;

  // The texture registered with the current ImGui context; to be released before it.
  void release_texture();

 private:
  struct Shared {
    mutable std::mutex mutex;
    std::condition_variable_any wake;
    std::filesystem::path file;
    int width = 0;                       // pixels of a thumbnail
    std::uint64_t generation = 0;        // changes with the file or the width: a previous thumbnail is thrown
                                         // away
    std::optional<std::int64_t> wanted;  // slice requested, not ready yet
    std::map<std::int64_t, std::shared_ptr<const media::PreviewImage>> cache;  // per slice
    bool failed = false;                                                       // the video gives no thumbnail
    bool fresh = false;
  };
  static void run(const std::stop_token& stop, Shared& shared);
  // The mutex held: the cache of the last file or width is thrown away.
  static void forget(Shared& shared);
  void stop_reading();

  std::shared_ptr<Shared> shared_ = std::make_shared<Shared>();
  std::jthread thread_;  // started at the first hover
  ExitFlag exited_;

  PreviewTexture texture_;  // interface thread only
};

}  // namespace kirari::app::play
