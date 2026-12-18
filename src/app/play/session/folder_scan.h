// The cap on walks of the video's folder (neighbouring episode, external subtitles): a folder of 20,000 files
// on a network share does not delay the first frame.
#pragma once

#include <cstddef>

namespace kirari::app::play {

inline constexpr std::size_t kMaxScannedEntries = 5000;

}  // namespace kirari::app::play
