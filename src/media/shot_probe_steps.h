// The decisions of the shot pre-analysis (media/shot_probe.h), without file or thread: where to start again
// after a playback jump, and at what pace to decode once the lead is taken. Exposed for the tests.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

#include "media/shot_timeline.h"

namespace kirari::media {

// A playback jump toward `to`: the instant the analysis must start again from, nothing if it continues where
// it is. Already analyzed far enough: nothing. Known up to the end of the file (the last seconds): nothing; a
// known target ahead of the analysis makes it start from the end of the known zone, without redecoding the
// zone. Likewise when the analysis is further, at the end of another known zone: the gap between the two,
// which playback will cross, would never be analyzed. A target inside the running pass (from `pass_start` to
// `frontier`) is already measured, its shot only not closed yet: restarting there would cut that shot. A pass
// starts at the keyframe before pass_start, its frontier behind until it gets there: playback, which waits
// there or goes on, must not send it back to that keyframe over and over.
inline std::optional<std::int64_t> restart_for_seek(const ShotTimeline& timeline, std::int64_t to,
                                                    std::int64_t pass_start, std::int64_t frontier,
                                                    std::int64_t file_end_us, std::int64_t skip_known_us) {
  constexpr std::int64_t kEndSlackUs = 500'000;
  // Beyond this, another jump, which the images on the way do not serve.
  constexpr std::int64_t kOnTheWayUs = 30'000'000;
  if (to >= pass_start && to <= (frontier < pass_start ? pass_start + kOnTheWayUs : frontier))
    return std::nullopt;
  const std::int64_t known = timeline.analyzed_until(to);
  if (file_end_us > 0 && known >= file_end_us - kEndSlackUs) return std::nullopt;
  if (known - to < skip_known_us) return to;
  if (to > frontier) return known;
  const auto shots = timeline.shots_snapshot();
  const bool gap_behind =
      std::ranges::any_of(*shots, [&](const Shot& s) { return s.start_us > known && s.start_us < frontier; });
  if (gap_behind) return known;
  return std::nullopt;
}

// The already known zones a pass runs into (after going back): it skips the long ones, once the jump that
// waits at their entrance is judged, three images later at most. A zone opens on a cut, or on a flash the
// encoder put a keyframe on.
class KnownZones {
 public:
  explicit KnownZones(std::int64_t skip_known_us) : skip_known_us_(skip_known_us) {}
  // The end of the zone to skip after the image at last_us; jump_us: the jump that waits (ShotCutter).
  std::optional<std::int64_t> skip_to(const ShotTimeline& timeline, std::int64_t last_us,
                                      std::optional<std::int64_t> jump_us) {
    const std::int64_t known = timeline.analyzed_until(last_us + 1);
    if (known - last_us <= skip_known_us_ || known <= skipped_to_) {
      entered_us_.reset();
      return std::nullopt;
    }
    if (!entered_us_) entered_us_ = last_us;
    if (jump_us && *jump_us <= *entered_us_) return std::nullopt;
    entered_us_.reset();
    skipped_to_ = known;
    return known;
  }
  // A start elsewhere, not at the end of a skipped zone: a second pass skips the same zones again.
  void reset() { *this = KnownZones(skip_known_us_); }

 private:
  std::int64_t skip_known_us_;
  // The start falls back on the keyframe before the end of the zone: this guard keeps it from repeating.
  std::int64_t skipped_to_ = -1;
  std::optional<std::int64_t> entered_us_;  // the first image read in the zone
};

// The analysis's pace: at full speed as long as its lead over playback is short, then at `factor` times real
// time; at the same pace when it fills a gap behind playback (the beginning left by a resume, for the cache),
// which does not serve the current image. Software decoding of a Hi10P, which NVDEC does not take, would
// otherwise occupy two to four cores up to 180 s ahead, at normal priority under Windows (FFmpeg's threads do
// not inherit the background mode), while playback of the same Hi10P also decodes in software.
class ProbePace {
 public:
  ProbePace(double factor, std::int64_t free_lead_us) : factor_(factor), free_lead_us_(free_lead_us) {}
  // The wait, in µs, before decoding further than media_us (the last measured image), lead `lead_us` over
  // playback (negative: behind it), at instant wall_us of a monotonic clock. 0: continue.
  std::int64_t delay_us(std::int64_t media_us, std::int64_t lead_us, std::int64_t wall_us) {
    constexpr std::int64_t kBehindUs = 2'000'000;  // playback got a little ahead: still useful
    const bool urgent = lead_us >= -kBehindUs && lead_us < free_lead_us_;
    if (!(factor_ > 0.0) || urgent || !anchored_ || media_us < anchor_media_) {
      anchored_ = true;
      anchor_media_ = media_us;  // full speed, or a jump: the pace starts again from this image
      anchor_wall_ = wall_us;
      return 0;
    }
    const auto due =
        anchor_wall_ + static_cast<std::int64_t>(static_cast<double>(media_us - anchor_media_) / factor_);
    // Late on the pace, by a wait at the full lead above all: at most this is caught up at full speed.
    constexpr std::int64_t kOwedUs = 1'000'000;
    if (wall_us - due > kOwedUs) {
      anchor_media_ = media_us;
      anchor_wall_ = wall_us - kOwedUs;
    }
    return std::max<std::int64_t>(due - wall_us, 0);
  }

 private:
  double factor_;
  std::int64_t free_lead_us_;
  bool anchored_ = false;
  std::int64_t anchor_media_ = 0;
  std::int64_t anchor_wall_ = 0;
};

}  // namespace kirari::media
