#include "media/read_extent.h"

#include <algorithm>

#include "media/av_util.h"

namespace kirari::media {
namespace {

// A longer event is a sign or a watermark laid over the video, often over the whole of it: it does not tell
// where the file ends.
constexpr std::int64_t kLongestLineUs = 10'000'000;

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

}  // namespace kirari::media
