// A video's shot timeline: what the pre-analysis found (media/shot_probe.h), read by the grade at the image's
// timestamp. Written by the analysis thread, read by the main thread: all methods are thread-safe.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "media/flash_dimmer.h"
#include "media/shot_cutter.h"

namespace kirari::media {

// An image's shot: its rank in the timeline (it changes at each cut) and its values at that instant (those of
// a fade, interpolated between its start and its end).
struct ShotAt {
  std::int64_t start_us = 0;
  std::int64_t end_us = 0;
  std::uint64_t serial = 0;  // specific to the shot: two images of the same shot have the same
  ShotStats stats;
  bool fade = false;
  bool cut_before = true;
};

class ShotTimeline {
 public:
  void add(const Shot& found);
  // A pass that ended at end_us saw a cut at cut_us, too late to know the shot after it: the one already
  // known that starts between the two opens there, on a real cut.
  void open_on_cut(std::int64_t cut_us, std::int64_t end_us);
  // A sequence of dangerous flashes (media/flash_guard.h), merged with those it touches.
  void add_flash(FlashSpan span);
  // pts_us is in a known sequence of dangerous flashes.
  bool flashing(std::int64_t pts_us) const;
  std::vector<FlashSpan> flashes() const;
  // The dimming gains of the images of these sequences (media/flash_dimmer.h); an already known image is
  // replaced.
  void add_dims(std::span<const FlashDim> dims);
  // The gains of the image shown at pts_us (dim_in, media/flash_dimmer.h).
  std::optional<FlashDim> dim_at(std::int64_t pts_us) const;
  std::vector<FlashDim> dims() const;
  // The pre-analysis returns its gains kDimDelayUs after reading an image (media/flash_dimmer.h), while a
  // shot is known as soon as it is closed: from pending_us on, the gains are still to come. Nothing when all
  // is returned.
  void set_dims_pending(std::optional<std::int64_t> pending_us);
  // The gains of pts_us are all returned: those of dim_at are final.
  bool dims_settled(std::int64_t pts_us) const;
  // Changes at each addition that modifies the timeline: a shot replaced at an equal count shows.
  std::uint64_t version() const;
  // Changes only when the shots change, not the flashes: a flash sequence whose end slides at each image does
  // not make those who only read the shots copy the timeline.
  std::uint64_t shots_version() const;
  // The shots, shared as long as they do not change: one copy per version, not one per reader.
  std::shared_ptr<const std::vector<Shot>> shots_snapshot() const;
  // The shot that contains pts_us, if it is already analyzed.
  std::optional<ShotAt> at(std::int64_t pts_us) const;
  // The instant up to which the analysis goes without a gap from pts_us (pts_us itself if nothing is there).
  std::int64_t analyzed_until(std::int64_t pts_us) const;
  // The first gap from the start of the video (shots follow each other within 0.1 s); the end of the last
  // shot if there is none, 0 without a shot. The start is the origin (set_origin_us), 0 as long as it is not
  // known.
  std::int64_t first_gap_us() const;
  // The instant of the video's first image, as seen by an analysis started from the beginning: a video stream
  // that starts after the container (TS, MKV whose audio starts earlier) does not leave a gap at the head
  // that never fills.
  void set_origin_us(std::int64_t pts_us);
  // The end of the last shot, 0 without a shot.
  std::int64_t end_us() const;
  std::size_t size() const;
  // All shots, in order (the cache, media/shot_cache.h).
  std::vector<Shot> shots() const;

 private:
  std::pair<std::size_t, std::size_t> window(std::int64_t from_us, std::int64_t to_us) const;

  mutable std::mutex mutex_;
  std::vector<Shot> shots_;  // sorted by start, without overlap
  std::vector<std::uint64_t> serials_;
  std::vector<FlashSpan> flashes_;  // sorted, without overlap
  std::vector<FlashDim> dims_;      // sorted by pts
  std::optional<std::int64_t> dims_pending_;
  std::int64_t origin_us_ = 0;
  std::uint64_t next_serial_ = 1;
  std::uint64_t version_ = 0;
  std::uint64_t shots_version_ = 0;
  mutable std::shared_ptr<const std::vector<Shot>> snapshot_;
  mutable std::uint64_t snapshot_version_ = 0;
};

}  // namespace kirari::media
