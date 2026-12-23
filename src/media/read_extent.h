// How far the packets read since the last seek go, on the file's timeline. A file cut before its end stops
// well before the duration its header announces: the end of stream says where.
#pragma once

#include <cstdint>
#include <optional>

#include "core/types.h"
#include "media/track.h"

namespace kirari::media {

// kNoPts: no packet with a timestamp.
struct ReadExtent {
  std::int64_t played_us = kNoPts;  // the end of the picture and the sound
  std::int64_t all_us = kNoPts;     // of the subtitles too
  // The file goes on past this end, but its timestamps start over there, at this one (SourceLinks::restarts);
  // kNoPts: it ends there.
  std::int64_t restarts_us = kNoPts;

  void add(TrackKind kind, std::int64_t pts_us, std::int64_t duration_us);
  // Read to its end, the file stops well before duration_us: an unfinished download, or a damaged end. False
  // when either is unknown.
  bool stops_short_of(std::int64_t duration_us) const;
  // Where it stops then. A file's duration covers a line of subtitles in full, one left open far past the end
  // included: played_duration_us, the length of the picture and the sound, decides when the file gives it (0:
  // unknown).
  std::optional<std::int64_t> cut_short_at(std::int64_t duration_us, std::int64_t played_duration_us) const;
};

}  // namespace kirari::media
