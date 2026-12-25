// The chain's working size: the source, downscaled to the chosen height, and bounded so that SPAN's double
// fits in 4K.
#pragma once

#include "core/profile.h"

namespace kirari::app::play {

// Factor of the AnimeJaNai HD SPAN models: 2 (output 2H × 2W).
inline constexpr int kSpanFactor = 2;

namespace limits {
inline constexpr core::Range<int> kWorkHeight{0, 4320};  // 0: the source as is
}  // namespace limits

// Logical working size: the source as is, or downscaled to work_height lines keeping the aspect ratio (even
// width when downscaling: 1920x1080 with 720 gives 1280x720).
struct WorkSize {
  int width = 0;
  int height = 0;
  friend bool operator==(const WorkSize&, const WorkSize&) = default;
};
constexpr bool even_dimensions(int width, int height) {
  return width > 0 && height > 0 && width % 2 == 0 && height % 2 == 0;
}
WorkSize work_size(int width, int height, int work_height);
// Does SPAN run on this source? Not without "Restore line art" when it would have to be downscaled: below the
// step, or below half of 4K for the "Source" height (0).
bool span_runs(bool upscale, bool restore_lines, int source_height, int work_height);
// The largest output the ×2 upscale gives: 4K UHD. A working image larger than half of it (1920x1080) is
// downscaled before SPAN or Anime4K, never doubled beyond.
inline constexpr int kMaxOutputWidth = 3840;
inline constexpr int kMaxOutputHeight = 2160;
// The working height that keeps the double of a width x height source within 4K (even width included).
int span_height_cap(int width, int height);
// The working size the chain plays, the only one to read: the engines, the ring, the stage and the export
// take it here. When SPAN runs, the working image fits in half of 4K (span_height_cap): a 1440p source with
// "Source, no downscale" is downscaled to 1080p then doubled to 2160p, not 2880p. Without upscaling, it is
// work_size within 4K (the principle "never more than 4K"): nothing brings the picture back up, work_height
// is the one asked for that case (ChainSettings::work_height_off). A source taller than the step without
// "Restore line art" is kept as it is, within 4K too.
WorkSize chain_work_size(bool upscale, bool restore_lines, int width, int height, int work_height);

}  // namespace kirari::app::play
