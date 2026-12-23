// Cutting a video into shots, from the measurements of each image: the grade's pre-analysis
// (media/shot_probe.h). Pure computation, without FFmpeg or threads: measurements enter in presentation
// order, finished shots come out with their fixed values.
//
// Measurements on the gamma scale of kernels/spec/frame_stats.h: BT.709 luminance of the encoded R, G, B
// channels (0 to 1), outside black bars, 64-bin histogram.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

#include "kernels/spec/frame_stats.h"
#include "media/flash_cells.h"
#include "media/shot_rhythm.h"

namespace kirari::media {

inline constexpr int kShotBins = 64;
inline constexpr int kShotGrid = 4;              // kShotGrid × kShotGrid grid of average luminances
inline constexpr std::size_t kShotLumBins = 32;  // histogram of I (ICtCp) per PQ code, for the curve

// The light of an image in cd/m² (kernels/spec/frame_stats.h, linear scale).
struct ShotLight {
  std::array<float, kernels::frame_stats::kPercentiles.size()> maxrgb_nits{};  // percentiles of maxRGB
  float apl_nits = 0.0F;
  float maxrgb_mean_nits = 0.0F;
  float bright = 0.0F;                         // share of bright area
  float highlights = 0.0F;                     // share of isolated highlights
  float skin = 0.0F;                           // share of skin
  std::array<float, kShotLumBins> lum_hist{};  // shares of the image per PQ code of I (sum 1)
  friend bool operator==(const ShotLight&, const ShotLight&) = default;
};

// The measurements of an image.
struct ShotFrame {
  std::int64_t pts_us = 0;
  std::array<float, kShotBins> histogram{};  // shares of the image (sum 1)
  std::array<float, kShotGrid * kShotGrid> grid{};
  float mean = 0.0F;
  float blue = 0.0F;    // average of max(0, B - max(R, G))
  float chroma = 0.0F;  // average of max(R, G, B) - min(R, G, B)
  ShotLight light;
  // The average light of the whole image, black bars included, for the flash limiter (zone_nits_of): a scene
  // whose edges are near the bars' threshold sees them come and go, not its light. SDR: IRIS's sRGB curve.
  float screen_nits = 0.0F;
  // The source's transfer: the grid is the luma of its encoded signal (zone_nits_of).
  kernels::FrameTransfer transfer = kernels::FrameTransfer::Sdr;
  // The pair (previous image of the analysis, this one) for the shot's rhythm (media/shot_rhythm.h); nothing
  // for the first image of an analysis or a jump.
  std::optional<RhythmPair> rhythm;
  // The flash limiter's cells (media/flash_cells.h), measured by the pre-analysis; empty at ingestion, which
  // only has its sixteen zones (zone_nits_of).
  FlashCells flash;
};

// The values of a shot, on SceneStats's scale.
struct ShotStats {
  float mean = 0.0F;
  float p05 = 0.0F;
  float p50 = 0.0F;
  float p95 = 0.0F;
  float p995 = 0.0F;
  float dark = 0.0F;    // share below 10 %
  float bright = 0.0F;  // share above 80%
  float blue = 0.0F;
  float chroma = 0.0F;
  float lit = 0.0F;       // share above 70% of white in light (gamma 2.4): the large bright flat areas
  float apl_nits = 0.0F;  // average luminance, in cd/m² at an SDR white of 203 (kernels/spec/frame_stats.h)
};

// The percentiles and shares of a histogram of kShotBins bins (apl_nits left at 0).
ShotStats stats_of(const std::array<float, kShotBins>& histogram, float mean, float blue, float chroma);

// The light of a shot (ShotMeta): minimum, average and maximum APL, maxSCL (the largest 99.9th
// percentile of maxRGB of its images), and the averages of its images' measurements.
struct ShotMeta {
  float apl_min_nits = 0.0F;
  float apl_mean_nits = 0.0F;
  float apl_max_nits = 0.0F;
  float max_scl_nits = 0.0F;
  ShotLight mean;
  friend bool operator==(const ShotMeta&, const ShotMeta&) = default;
};

// Images that jump out of a shot as far as a cut and are kept in it (ShotCutter::advance): from the first of
// them to the image that comes back.
struct ShotImpact {
  std::int64_t from_us = 0;
  std::int64_t until_us = 0;
  friend bool operator==(const ShotImpact&, const ShotImpact&) = default;
};

// A shot: from start_us (first image) to end_us (first image of the next shot, or end of the video). A shot
// whose light really changes (a fade) keeps its start and end values: the grade follows them image by image;
// the others, a single value (first == last).
struct Shot {
  std::int64_t start_us = 0;
  std::int64_t end_us = 0;
  ShotStats first;
  ShotStats last;
  bool fade = false;
  // A fade: the part of the shot where the light changes. Before ramp_from_us, first; after ramp_to_us, last;
  // linear in between. 0 and 0: the whole shot (a fade that covers it, or whose start or end was not seen).
  std::int64_t ramp_from_us = 0;
  std::int64_t ramp_to_us = 0;
  // True if the shot starts at a real cut; false for the first shot analyzed after a start mid-video (the
  // start of the file, or a jump).
  bool cut_before = true;
  // A real cut was erased inside the shot to keep it at least kMinShotUs long (a burst of effects, a montage
  // of two-image shots). The grade wants one shot there; the interpolation must not take it for "same shot"
  // (chain/plan/cut_book.h): its own measurement decides.
  bool cut_inside = false;
  // The same around these images only: elsewhere in the shot, "same shot" still sets aside the cuts motion
  // makes the interpolation measure (CutBurst, chain/run/rife_plan.h).
  std::vector<ShotImpact> impacts;
  ShotMeta meta;
  ShotRhythm rhythm;  // the shot's rhythm, for shot-by-shot Auto (chain/plan/shot_plan.h)
};

// The measurements of an image at pts_us, taken from the analysis (kernels/spec/frame_stats.h).
ShotFrame shot_frame_of(std::int64_t pts_us, const kernels::FrameStats& stats,
                        kernels::FrameTransfer transfer = kernels::FrameTransfer::Sdr);

// The sixteen zones of an image in cd/m², for the flash limiter (media/flash_guard.h): the average luma of
// each zone turned into light by the source's transfer (ST 2084 in PQ, inverse OETF and OOTF in HLG, without
// which an HDR source would see the differences between zones crushed; IRIS's sRGB curve in SDR), brought to
// the light of the whole image (screen_nits), which corrects what a mean code underestimates (texture,
// saturated colors).
std::array<float, kShotGrid * kShotGrid> zone_nits_of(const ShotFrame& frame);
// The same zones as flash limiter cells, 4 × 4 without red.
FlashCells zone_cells_of(const ShotFrame& frame);

// A sequence of dangerous flashes found by the pre-analysis: the ceiling holds from from_us to until_us.
struct FlashSpan {
  std::int64_t from_us = 0;
  std::int64_t until_us = 0;
  friend bool operator==(const FlashSpan&, const FlashSpan&) = default;
};

// Difference between two images, from 0 (identical) to 1: histogram and grid.
float frame_distance(const ShotFrame& a, const ShotFrame& b);
// True for a black, uniform image (the black of a fade): the first image that follows it without being one
// opens a shot.
bool blank_frame(const ShotFrame& frame);

class ShotCutter {
 public:
  // cut_before of the first shot: false for an analysis that starts in the middle of the video.
  explicit ShotCutter(bool starts_at_cut = true) : starts_at_cut_(starts_at_cut) {}

  // One more image, in presentation order. Returns the shot that just ended, if any. A finished shot waits
  // for the next one to last a quarter of a second: shorter, the latter merges into one of the two. A jump
  // waits up to three images to be judged: a flash of one to three images (held two images in animation on
  // twos) is not a cut.
  std::optional<Shot> push(const ShotFrame& frame);
  // End of the video (or of the analysis) at end_us: returns the shots still kept, in order (two at most).
  std::vector<Shot> finish(std::int64_t end_us);
  // The analysis stops at end_us before the end of the video, in a zone already known or at a playback jump.
  // A cut seen in the last images, or a jump still pending, has its next images elsewhere: the last shot ends
  // there, and these images are left out.
  struct Stopped {
    std::vector<Shot> shots;             // as finish
    std::optional<std::int64_t> cut_us;  // that cut
  };
  Stopped stop(std::int64_t end_us);
  // The first image of the jump that waits to be judged.
  std::optional<std::int64_t> jump_us() const {
    return jumped_.empty() ? std::nullopt : std::optional(jumped_.front().pts_us);
  }

 private:
  // The sums of a shot (or of one of its edges): the current shot does not keep its images, a two-hour stream
  // without a cut would hold 88 MB of them.
  struct Totals {
    std::size_t count = 0;
    std::array<double, kShotBins> histogram{};
    double mean = 0.0, blue = 0.0, chroma = 0.0;
    std::array<double, kernels::frame_stats::kPercentiles.size()> maxrgb{};
    double apl = 0.0, maxrgb_mean = 0.0, bright = 0.0, highlights = 0.0, skin = 0.0;
    std::array<double, kShotLumBins> lum_hist{};
    float apl_min = 0.0F, apl_max = 0.0F, max_scl = 0.0F;
    void add(const ShotFrame& frame);
    ShotStats stats() const;
    ShotMeta meta() const;
  };
  struct Motion {
    std::int64_t pts_us = 0;
    float distance = 0.0F;
    bool cut = false;  // a cut's jump: counted by the median, not by the trend
  };

  std::optional<Shot> advance(const ShotFrame& frame);
  std::optional<Shot> confirm_jump();
  void keep_impact(std::int64_t until_us);
  std::optional<Shot> judge(const ShotFrame& anchor, const ShotFrame& frame);
  std::optional<Shot> cut_at(std::int64_t end_us, float jump);
  void discard_shot();
  void keep(const ShotFrame& frame);
  float limit(std::int64_t pts_us);
  std::optional<Shot> close_shot(std::int64_t end_us);
  void ramp_of(Shot& shot, float begin, float end) const;

  bool starts_at_cut_ = true;
  bool first_shot_ = true;
  // The current shot: its sums, its start, and its first and last images (the edges of a fade).
  Totals totals_;
  RhythmTotals rhythm_;  // the pairs of the current shot, its first image excluded (it straddles the cut)
  std::int64_t start_us_ = 0;
  std::vector<ShotFrame> head_;
  std::deque<ShotFrame> tail_;
  std::optional<ShotFrame> anchor_;  // the last image of the shot that is not a flash
  // The images that jumped far from the anchor and wait to be judged: cut or flash.
  std::vector<ShotFrame> jumped_;
  float jump_ = 0.0F;  // the jump of the first one, and the threshold it exceeded
  float jump_limit_ = 0.0F;
  bool jump_moves_ = false;    // the jump only changes the place of the light: maybe the start of a motion
  std::deque<Motion> recent_;  // the last distances between distinct drawings, for the threshold
  std::optional<Shot> held_;   // the finished shot waiting to know whether the next one merges into it
  float start_jump_ = 0.0F;    // the jump of the cut that opened the current shot
  bool cut_inside_ = false;    // a cut erased inside the current shot (Shot::cut_inside)
  std::vector<ShotImpact> impacts_;  // those of the current shot
};

}  // namespace kirari::media
