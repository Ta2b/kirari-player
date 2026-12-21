// The bounds of a playable video: the container's announced size (demuxer.cpp) and each decoded picture
// (frame_data.cpp), since a stream can change its size midway (a new SPS) past what the container said.
#pragma once

#include <algorithm>
#include <format>
#include <optional>

#include "core/types.h"

namespace kirari::media {

inline constexpr int kMaxVideoSide = 8192;
inline constexpr int kMaxVideoAspect = 8;

// A picture outside the bounds of a playable source, or nothing.
inline std::optional<Refusal> video_out_of_bounds(int width, int height) {
  const int longest = std::max(width, height);
  const int shortest = std::min(width, height);
  if (longest > kMaxVideoSide || (shortest > 0 && longest > kMaxVideoAspect * shortest))
    return Refusal{RefusalCode::FormatUnsupported,
                   std::format("{}×{} video: beyond {} per side or a 1:{} ratio", width, height,
                               kMaxVideoSide, kMaxVideoAspect)};
  return std::nullopt;
}

}  // namespace kirari::media
