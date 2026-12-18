// The thumbnails when hovering over the playback bar ("Previews on the progress bar" setting, off by
// default): a background thread reads the keyframe of the hovered instant (media/keyframe_preview.h) while
// playback continues, and keeps them in 2 s slices; the interface shows the closest one already ready, like
// YouTube, without ever waiting for decoding. Nothing runs as long as the bar is not hovered.
//
// Cost: one more demuxer and single-threaded software decoder, one frame per thumbnail (a few ms in 1080p
// H.264 on one core), at most kCached thumbnails of 224 px (less than 10 MB).
#pragma once

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "app/play/ui/controls_draw.h"
#include "app/play/ui/preview_texture.h"
#include "media/keyframe_preview.h"

namespace kirari::app::play {

class SeekPreviews final : public BarPreviews {
 public:
  static constexpr int kWidth = 224;  // pixels of a thumbnail; the texture is square, of this side
  static constexpr std::int64_t kSliceUs = 2'000'000;
  static constexpr std::size_t kCached = 160;

  SeekPreviews();
  ~SeekPreviews() override;
  SeekPreviews(const SeekPreviews&) = delete;
  SeekPreviews& operator=(const SeekPreviews&) = delete;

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
  void run(const std::stop_token& stop);

  mutable std::mutex mutex_;
  std::condition_variable_any wake_;
  std::filesystem::path file_;
  std::uint64_t generation_ = 0;        // changes with the file: a previous thumbnail is thrown away
  std::optional<std::int64_t> wanted_;  // slice requested, not ready yet
  std::map<std::int64_t, std::shared_ptr<const media::PreviewImage>> cache_;  // per slice
  bool failed_ = false;                                                       // the video gives no thumbnail
  bool fresh_ = false;
  std::jthread thread_;  // started at the first hover

  PreviewTexture texture_;  // interface thread only
};

}  // namespace kirari::app::play
