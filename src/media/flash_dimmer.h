// Dimming of dangerous flashes: during a sequence media/flash_guard.h has marked, the whole image goes down
// by one gain, held until the end of the scene, as Japanese broadcasters lower the light of a whole passage
// rather than image by image. The flash keeps its shape and lines, but no longer its glare. A single gain for
// the screen (docs/flash-limiter.md): a gain per cell made moving blotches.
//
// Principle: the adaptive temporal filtering of ITU-R BT.1702-3 (Annex 4) and Apple's reduction (Video
// Flashing Reduction, 2023), written here without taking their constants. Within the sequence:
// - G, the sequence's gain: the difference between the darkest and the brightest of its images (source
//     average luminance), seen over the pre-analysis lookahead, brought back to kDimStepNits, half of
//     the IRIS threshold; never under kDimSceneFloor. It only goes down until the end of the sequence, in
//     kDimFallUs at the fastest when the drop comes from an image still far ahead;
// - a per-image ceiling under G, for a flash too strong for kDimSceneFloor: the lowest light the sequence
//     shows plus kDimStepNits, and likewise for saturated red (in encoded codes: power 2.4). Each ceiling
//     lowers what the other starts from: they are brought down together;
// - the edges: the sequence starts from the cut that precedes it by less than kDimCutLeadUs, otherwise from a
//     kDimLeadUs ramp; it holds until the cut that follows its last flash, at most kDimSceneUs after its end
//     (flash_guard.h: a second after the last dangerous instant), otherwise it fades out from this end in
//     kDimReleaseUs. Two sequences less than kDimJoinUs apart make one.
//
// The pre-analysis sees the video ahead of playback: it returns each image kDimDelayUs after reading it. The
// analysis at ingestion has no lookahead: its dimming starts at detection and only sees the past, where a cut
// in the middle of the flashes looks like the one that ends them; it always holds to the end of the sequence.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <optional>
#include <vector>

#include "core/frame.h"
#include "media/flash_cells.h"
#include "media/flash_guard.h"

namespace kirari::media {

inline constexpr std::int64_t kDimWindowUs = 500'000;
inline constexpr std::int64_t kDimLeadUs = 150'000;
inline constexpr std::int64_t kDimReleaseUs = 1'000'000;
inline constexpr std::int64_t kDimFallUs = 400'000;  // from 1 to kDimSceneFloor, at the fastest per lookahead
// The image does not come back up between two bursts of the same scene, nor before the cut that ends it.
inline constexpr std::int64_t kDimJoinUs = 3'000'000;
inline constexpr std::int64_t kDimSceneUs = 4'000'000;
inline constexpr std::int64_t kDimCutLeadUs = 1'000'000;
// The slowest rule to conclude, the long sequence: it starts at the first transition of the second that
// opened its five-second window (kFlashLongWindowUs, plus up to one second), and its dimming goes back to the
// cut before it (kDimCutLeadUs, longer than the kDimLeadUs ramp); plus a margin. What the pre-analysis keeps
// in memory, two numbers per image.
inline constexpr std::int64_t kDimDelayUs = kFlashLongWindowUs + 1'000'000 + kDimCutLeadUs + 150'000;
static_assert(kDimCutLeadUs >= kDimLeadUs);
inline constexpr double kDimStepNits = 10.0;
inline constexpr double kDimRedStep = 10.0;
inline constexpr double kDimSceneFloor = 0.2;  // the gain of a whole scene
inline constexpr float kDimFloor = 0.02F;      // that of one image, never quite black
inline constexpr int kDimRounds = 32;          // of the two caps, light and red, one after the other

// The gains of an image: w × h cells, row by row, from kDimFloor to 1; a single cell, the whole screen, since
// the single gain (the screen hook and the cache keep the grid).
struct FlashDim {
  std::int64_t pts_us = 0;
  int w = 0;
  int h = 0;
  std::vector<float> gains;
  friend bool operator==(const FlashDim&, const FlashDim&) = default;
};

// The gains of two neighboring images combined: the lowest of each cell (an intermediate image).
FlashDim darker(const FlashDim& a, const FlashDim& b);
// The lower of two sources of gains for the same image, either possibly absent (the pre-analysis and the
// analysis at ingestion).
std::optional<FlashDim> darkest(const std::optional<FlashDim>& a, const std::optional<FlashDim>& b);

// The gains of the image shown at pts_us, among gains sorted by pts: the source's at that instant, or,
// between two consecutive dimmed source images, the lower of the two, as far apart as interpolation fills
// them: an image left at full light between two dimmed ones would flash. Nothing outside dimming: an image
// between a dimmed source and one that is not is at the edge of a ramp, where the gain is already close to 1.
template <typename Range>
std::optional<FlashDim> dim_in(const Range& dims, std::int64_t pts_us) {
  const auto after = std::ranges::upper_bound(dims, pts_us, {}, &FlashDim::pts_us);
  if (after == std::ranges::begin(dims)) return std::nullopt;
  const FlashDim& before = *std::prev(after);
  if (before.pts_us == pts_us) return before;
  if (after == std::ranges::end(dims) || after->pts_us - before.pts_us > kMaxPairGapUs) return std::nullopt;
  return darker(before, *after);
}

class FlashDimmer {
 public:
  // delay_us: kDimDelayUs for the pre-analysis, 0 for the analysis at ingestion. dropped_us: how long a
  // duplicate that its inverse telecine drops lasts, 0 if it drops none. Playback, which does not drop the
  // same ones, can show it: the gain of the image it repeats holds until the next one.
  explicit FlashDimmer(std::int64_t delay_us = kDimDelayUs, std::int64_t dropped_us = 0)
      : delay_us_(delay_us), dropped_us_(dropped_us) {}

  // The source image at pts_us, and the dangerous sequence the limiter has just marked, if any, with whether
  // the saturated red rule marked it (FlashGuard::danger_red). A repeated or slightly late pts is skipped, a
  // jump returns what is waiting and starts over (pts_step, flash_guard.h).
  void push(std::int64_t pts_us, const FlashCells& cells, std::optional<std::int64_t> danger_from,
            std::int64_t danger_until, bool danger_red);
  // A cut at pts_us (the first image of the next shot): a sequence's edges align on it.
  void cut(std::int64_t pts_us);
  // The images returned since last time, with at least one gain under 1.
  std::vector<FlashDim> take();
  // Returns everything waiting (end of the video, jump).
  void finish();
  void reset();
  // The first image not returned yet: its gains and those after it are still to come. Nothing when all is
  // returned.
  std::optional<std::int64_t> pending_from() const;

 private:
  // An image, by the means its gain reads: luminance, and saturated red if measured.
  struct Frame {
    std::int64_t pts_us = 0;
    int w = 0;
    int h = 0;
    double nits = 0.0;
    std::optional<double> red;
    bool done = false;
  };
  struct Span {
    std::int64_t from_us = 0;
    std::int64_t until_us = 0;
    std::int64_t last_turn_us = 0;  // its last transition, dangerous or not
    bool red = false;  // marked by the red rule: red is capped in it; a luminance strobe leaves red alone
  };

  // Where a sequence dims, its edges aligned on the cuts, or in a ramp without a cut there.
  struct Reach {
    std::int64_t from_us = 0;
    std::int64_t until_us = 0;
    bool cut_from = false;
    bool cut_until = false;
    bool red = false;
    // How much of its gain an image takes: 1 inside, 0 outside.
    double at(std::int64_t pts_us) const;
  };

  Reach reach_of(const Span& span) const;
  // The gain the sequence asks for at this image, seen from its own images kept around it.
  void render(const Frame& frame, const std::vector<Reach>& reaches);
  void settle(std::int64_t newest_us, bool all);
  // The gain of the next image, 1 without dimming.
  void give(std::int64_t pts_us, float gain);
  // The image at next_us comes after the last one given: the gain of that one over the duplicates dropped
  // between the two, if any.
  void hold_until(std::int64_t next_us);

  std::int64_t delay_us_;
  std::int64_t dropped_us_;
  std::optional<FlashDim> last_dim_;   // the last image given, if dimmed (dropped_us_ only)
  std::int64_t last_pts_ = INT64_MIN;  // the last image pushed, with or without cells
  FlashGuard turns_;                   // the transitions of the images pushed (with lookahead only)
  std::deque<Frame> frames_;
  std::vector<Span> spans_;
  std::vector<std::int64_t> cuts_;
  std::vector<FlashDim> out_;
  // The current sequence: its gain and its lows (cd/m², red), which only go down until its end, so that the
  // image does not come back up in the middle of the flashes; nothing outside a sequence.
  struct Scene {
    double gain = 1.0;
    double low = 1e30;
    double red_low = 1e30;
    double shown_low = 1e30;      // the lowest light, once dimmed
    double shown_red_low = 1e30;  // the lowest red, once dimmed; 1e30: red is not capped
    std::int64_t last_us = 0;

    // The gain of an image: the sequence's, or what brings it to a step above the lows shown.
    double gain_of(const Frame& frame) const;
    // Takes the light and the red an image is left with into the lows shown; true if one went down.
    bool show(const Frame& frame);
  };
  std::optional<Scene> scene_;
};

}  // namespace kirari::media
