// Media time of each frame pushed into the device queue.
//
// The indices count the frames pushed since opening: they always increase, even after a flush, so that a
// reading from before a flush falls before the first segment and is recognized as stale.
#pragma once

#include <cstdint>
#include <deque>
#include <optional>

namespace kirari::audio {

class Timeline {
 public:
  explicit Timeline(int sample_rate) : sample_rate_(sample_rate) {}

  // Frames [start, start + frames): audio that starts at pts_us, or, without pts_us, an alignment silence
  // that has no media time.
  void append(std::int64_t start, std::int64_t frames, std::optional<std::int64_t> pts_us);
  // Media time of frame index; absent if index precedes the first known segment or falls in a silence.
  std::optional<std::int64_t> pts_at(std::int64_t index) const;
  // Forgets the segments entirely played before index.
  void forget_before(std::int64_t index);
  void clear() { segments_.clear(); }
  bool empty() const { return segments_.empty(); }

 private:
  struct Segment {
    std::int64_t start = 0;
    std::int64_t frames = 0;
    std::optional<std::int64_t> pts_us;
  };

  int sample_rate_;
  std::deque<Segment> segments_;
};

}  // namespace kirari::audio
