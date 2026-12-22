#include "media/read_extent.h"

#include <algorithm>

#include "media/av_util.h"

namespace kirari::media {
namespace {

// A longer event is a sign or a watermark laid over the video, often over the whole of it: it does not tell
// where the file ends.
constexpr std::int64_t kLongestLineUs = 10'000'000;
// Everything read ends this far before the announced duration: the file is cut. Under it, an end card without
// a duration of its own, or a track nobody reads.
constexpr std::int64_t kMissingTailUs = 10'000'000;

}  // namespace

void ReadExtent::add(TrackKind kind, std::int64_t pts_us, std::int64_t duration_us) {
  if (pts_us == kNoPts) return;
  const bool line = kind == TrackKind::Subtitle;
  duration_us = std::max<std::int64_t>(duration_us, 0);
  const std::int64_t end_us =
      add_saturated(pts_us, line ? std::min(duration_us, kLongestLineUs) : duration_us);
  all_us = std::max(all_us, end_us);
  if (!line) played_us = std::max(played_us, end_us);
}

bool ReadExtent::stops_short_of(std::int64_t duration_us) const {
  return duration_us > 0 && played_us != kNoPts && all_us < duration_us - kMissingTailUs;
}

std::optional<std::int64_t> ReadExtent::cut_short_at(std::int64_t duration_us,
                                                     std::int64_t played_duration_us) const {
  const std::int64_t whole_us =
      played_duration_us > 0 ? std::min(duration_us, played_duration_us) : duration_us;
  return stops_short_of(whole_us) ? std::optional(played_us) : std::nullopt;
}

}  // namespace kirari::media
