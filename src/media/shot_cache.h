// The cache of analyzed shots (media/shot_probe.h): a video already analyzed, reopened or watched again, is
// not reanalyzed. One file per video in a player folder, named by a fingerprint of the video (size,
// modification date, first megabyte): a replaced or re-encoded video changes fingerprint.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "media/flash_dimmer.h"
#include "media/shot_cutter.h"

namespace kirari::media {

// The video's fingerprint, in hexadecimal; empty if it cannot be read.
std::string shot_cache_key(const std::filesystem::path& video);

// The kept shots of a video: the whole video (complete), or what the analysis had done before being stopped
// (a video left, skipped parts), which it will resume at the next opening.
struct CachedShots {
  std::vector<Shot> shots;
  std::vector<FlashSpan> flashes;  // the dangerous flash sequences of the analyzed part
  std::vector<FlashDim> dims;      // the dimming gains of their images (media/flash_dimmer.h)
  bool complete = false;
};

// The analysis version: the cutting thresholds, the grid and the flash limiter. It goes up at each change
// that would give other shots; a file of another version is redone, like one from another decoding path
// (`variant`: 0 software, 1 reduced NVDEC, which do not measure the same image; app/play/live/chain_shots.cpp
// adds the flash gain, the face search and the telecine to it). 13: flash variations judged on their darkest
// image, a repeated pts skipped, a longer lookahead for long sequences, red measured in light; 14: the area
// that carries a flash, red cells and the restart after a jump; 15: a red strobe's light, capped above what
// its red image shows; 16: the cuts of an interlaced track, between two images, and a dimming that ends at
// the cut after its last flash; 17: a soft telecine at its even pace, without a lost image; 18: the cut on
// which a stopped analysis ended, and the edges of a dimming in the film of a telecine; 19: the impacts kept
// in a shot, the light of a flash measured on the whole image, no cut on a flash where two passes meet, the
// place of a long fade, the red left by a red strobe, a sequence dimmed by its own images only. Without this
// bump, a cache written before kept its old sequences, and the change did not show on an already watched
// video.
inline constexpr std::uint32_t kShotAnalysis = 19;
inline constexpr std::size_t kShotCacheKeep = 400;  // files kept

// Writes the shots under dir (created if needed), through a renamed temporary file; false if writing fails.
// Beyond keep files, the oldest go. Each variant has its own file.
bool save_shot_cache(const std::filesystem::path& dir, const std::string& key, std::span<const Shot> shots,
                     bool complete, std::size_t keep = kShotCacheKeep,
                     std::span<const FlashSpan> flashes = {}, std::uint32_t variant = 0,
                     std::span<const FlashDim> dims = {});
// The shots kept for this fingerprint; nothing if the file is missing, cannot be read whole, or comes from
// another analysis version or another decoding path. A file read takes today's date: the cache's sorting
// keeps what gets watched, not only what was written last.
std::optional<CachedShots> load_shot_cache(const std::filesystem::path& dir, const std::string& key,
                                           std::uint32_t variant = 0);

}  // namespace kirari::media
