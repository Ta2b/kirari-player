// How far the packets read since the last seek go, on the file's timeline. A file cut before its end stops
// well before the duration its header announces: the end of stream says where.
#pragma once

#include <cstdint>

#include "core/types.h"
#include "media/track.h"

namespace kirari::media {

// kNoPts: no packet with a timestamp.
struct ReadExtent {
  std::int64_t played_us = kNoPts;  // the end of the picture and the sound
  std::int64_t all_us = kNoPts;     // of the subtitles too

  void add(TrackKind kind, std::int64_t pts_us, std::int64_t duration_us);
};

}  // namespace kirari::media
