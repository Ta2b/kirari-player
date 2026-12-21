// Playback scenes from the analysis of images at ingestion (gpu/kernel_ops.h, frame_stats_start): the second
// producer of the v2 analysis, for the first playback of a video and after a jump, as long as the shot
// pre-analysis (media/shot_probe.h) is not there. A hard cut (frame_distance above kLiveCut) opens a scene;
// its values are the average of its images seen so far. The GPU thread writes, the main thread reads: under
// lock.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>

#include "kernels/spec/frame_stats.h"
#include "media/flash_dimmer.h"
#include "media/flash_guard.h"
#include "media/shot_cutter.h"

namespace kirari::media {

inline constexpr float kLiveCut = 0.35F;
inline constexpr std::size_t kLiveKept = 64;  // images kept, about 2.5 s at 24 fps
// A scene's average slides beyond this number of images: 120, five seconds at 24 fps.
inline constexpr std::size_t kLiveWindow = 120;

struct LiveScene {
  ShotStats stats;
  ShotLight light;           // average of the scene's images
  std::uint64_t serial = 0;  // changes at each cut or jump
  bool flashing = false;     // dangerous flashes around this image (flash_guard.h)
};

class LiveScenes {
 public:
  // The analysis of a source image. A pts that goes back by more than kFlashJumpUs (a jump) opens a scene;
  // a repeated or slightly late one is skipped.
  void push(std::int64_t pts_us, const kernels::FrameStats& stats,
            kernels::FrameTransfer transfer = kernels::FrameTransfer::Sdr);
  // The scene of the image at pts_us: the last one analyzed at or before it, within max_gap_us.
  std::optional<LiveScene> at(std::int64_t pts_us, std::int64_t max_gap_us = 500'000) const;
  // The dimming gains of the image shown at pts_us (media/flash_dimmer.h), without lookahead: dimming starts
  // at detection.
  std::optional<FlashDim> dim_at(std::int64_t pts_us) const;
  // A source image whose analysis was lost (late GPU readback, refused analysis): the limiter takes it into
  // account, and its gains are those of the sequence around it.
  void missed(std::int64_t pts_us);

 private:
  // The dimming of the image at pts_us, from the last cells measured.
  void dim(std::int64_t pts_us, bool flashing);

  struct Entry {
    std::int64_t pts_us = 0;
    LiveScene scene;
  };
  mutable std::mutex mutex_;
  std::deque<Entry> kept_;
  std::optional<ShotFrame> previous_;
  std::array<float, kShotBins> histogram_{};
  ShotLight light_{};
  float mean_ = 0.0F, blue_ = 0.0F, chroma_ = 0.0F;
  std::size_t frames_ = 0;
  std::uint64_t serial_ = 0;
  FlashCells cells_;  // those of the last image analyzed
  FlashGuard flashes_;
  FlashDimmer dimmer_{0};
  std::deque<FlashDim> dims_;  // the last gains, sorted by pts
};

}  // namespace kirari::media
