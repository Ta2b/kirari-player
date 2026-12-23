// Shot cutting (shot_cutter.h): the distance between two images, a threshold that follows recent motion,
// flashes and too-short shots merged into a neighbor, fades followed image by image.
#include "media/shot_cutter.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include "kernels/ref/transfer.h"

namespace kirari::media {
namespace {

// --- Thresholds ---

// Thresholds measured on the calibration video and anime episodes: a hard cut exceeds 0.35, a fast pan stays
// under 0.2 from one image to the next. The threshold rises with recent motion (2.5 times the median of the
// last distances), without exceeding 0.6.
//
// The median only counts the distances between distinct drawings: in animation held on twos or threes, two
// distances out of three are almost zero: the median of all would be 0 and each drawing of a pan would open a
// shot (24 shots out of 96 images). It also forgets a motion older than a second and a half: a still shot
// does not keep the threshold of the pan before it.
constexpr float kCutBase = 0.28F;
constexpr float kCutCap = 0.6F;
constexpr float kCutMotion = 2.5F;
constexpr std::size_t kRecent = 24;
constexpr std::int64_t kRecentUs = 1'500'000;
// The motion trend (the idea of SVFI's TransitionDetection, taken without its code): a line through the last
// kTrendPairs distances between distinct drawings, extended one step. The median of twenty-four distances
// follows a scene that speeds up badly: it only rises after twelve fast drawings, and each livelier drawing
// of a fight would open a shot in the meantime (Re:Zero S4E18, 17:10). The threshold takes the higher of the
// two; the jumps of cuts do not enter the line, which would otherwise rise right after each cut and hide the
// next one. The trend only counts for kTrendMotion times: at 2.5, like the median, it hides ten clean cuts
// out of twenty-six clips (jump 0.330 under a threshold of 0.446, Chainsaw Man).
constexpr std::size_t kTrendPairs = 8;
constexpr float kTrendMotion = 2.0F;
constexpr std::size_t kTrendMin = 4;
constexpr float kHeldDrawing = 0.02F;  // under this distance, the same drawing held
// A black, uniform image: its sixteen zones within kBlankZones of each other, and 99% of its points under
// kBlankDark. After it, the first image that is no longer one opens a shot as soon as it moves away from it
// by one drawing (SVFI's idea, taken without its code): otherwise a fade to black followed by a fade in would
// stay a single shot, which the grade would stretch from one scene to the other. Uniform white is not one: it
// is the flash of an impact, and the image after, still in the flash, would open a false shot (Re:Zero, 717).
constexpr float kBlankZones = 0.03F;
constexpr float kBlankDark = 0.1F;
// A flash lasts three images at most: held two images in animation on twos, it would otherwise open a shot on
// entry and another on exit.
constexpr std::size_t kFlashFrames = 3;
// A shot lasts at least kMinShotUs (four images at 24 fps): a burst of effects (a flash that opens in white,
// an explosion cut into three drawings) would open a shot at each drawing, one or two images apart (Re:Zero:
// 170 and 172 before the real cut at 173, 718, 720, 722 before the one at 723). Of a shorter shot, only the
// stronger of its two cuts remains; on a tie, the second, which follows the end of the effect.
constexpr std::int64_t kMinShotUs = 160'000;

// The edges of a shot kept to judge a fade: a sixth of the shot, at most two seconds at 24 fps.
constexpr std::size_t kEdgeKept = 48;
// A shot whose average luminance changes by more than 0.08 between its start and its end (over at least one
// second at 24 frames per second) is followed image by image.
constexpr float kFadeDelta = 0.08F;
constexpr std::size_t kFadeFrames = 12;

// 70% of white in light, in gamma 2.4 luma: the threshold of the grade's large bright flat areas.
const float kLitLuma = std::pow(0.7F, 1.0F / 2.4F);

// --- Percentiles, median, trend ---

float percentile(const std::array<float, kShotBins>& histogram, float share) {
  float seen = 0.0F;
  for (int i = 0; i < kShotBins; ++i) {
    const float part = histogram.at(static_cast<std::size_t>(i));
    if (part > 0.0F && seen + part >= share) {
      const float within = (share - seen) / part;
      return (static_cast<float>(i) + std::clamp(within, 0.0F, 1.0F)) / static_cast<float>(kShotBins);
    }
    seen += part;
  }
  return 1.0F;
}

// The share of the histogram below (below) or above (!below) luminance at, split bins included.
float share_beyond(const std::array<float, kShotBins>& histogram, float at, bool below) {
  float sum = 0.0F;
  for (int i = 0; i < kShotBins; ++i) {
    const float lo = static_cast<float>(i) / static_cast<float>(kShotBins);
    const float hi = static_cast<float>(i + 1) / static_cast<float>(kShotBins);
    const float under = std::clamp((at - lo) / (hi - lo), 0.0F, 1.0F);
    sum += histogram.at(static_cast<std::size_t>(i)) * (below ? under : 1.0F - under);
  }
  return sum;
}

float median(std::vector<float> values) {
  if (values.empty()) return 0.0F;
  const auto mid = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
  std::nth_element(values.begin(), mid, values.end());
  return *mid;
}

// The distance the trend of the distances values (in order) predicts at the next step, at least 0. The line
// is Theil-Sen's (median slope of the pairs, median level) and not least squares: a single lively drawing
// after seven calm ones raises the least-squares line to 0.15 and hides the cut that follows it (Re:Zero, 649
// and 652).
float trend(const std::vector<float>& values) {
  std::vector<float> slopes;
  slopes.reserve(values.size() * values.size() / 2);
  for (std::size_t i = 0; i < values.size(); ++i)
    for (std::size_t j = i + 1; j < values.size(); ++j)
      slopes.push_back((values[j] - values[i]) / static_cast<float>(j - i));
  const float slope = median(std::move(slopes));
  std::vector<float> next;
  next.reserve(values.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    next.push_back(values[i] + slope * static_cast<float>(values.size() - i));
  return std::max(0.0F, median(std::move(next)));
}

}  // namespace

// --- Measurements of an image ---

ShotStats stats_of(const std::array<float, kShotBins>& histogram, float mean, float blue, float chroma) {
  return ShotStats{.mean = mean,
                   .p05 = percentile(histogram, 0.05F),
                   .p50 = percentile(histogram, 0.50F),
                   .p95 = percentile(histogram, 0.95F),
                   .p995 = percentile(histogram, 0.995F),
                   .dark = share_beyond(histogram, 0.1F, true),
                   .bright = share_beyond(histogram, 0.8F, false),
                   .blue = blue,
                   .chroma = chroma,
                   .lit = share_beyond(histogram, kLitLuma, false)};
}

namespace {

// ShotFrame::screen_nits, from an analysis that averages the light outside the bars and, in SDR, by the
// measure's 2.4 gamma. IRIS's sRGB curve gives a gray 2.5 times more light at code 0.1, 1.45 times more at
// 0.2: without it, a night flash passed under the threshold on a first viewing (Re:Zero S4E18, 3:38). The
// ratio of the two curves is read on the histogram, its bins shifted to the measured mean (exact on a flat
// image).
float screen_nits_of(const kernels::FrameStats& stats, kernels::FrameTransfer transfer) {
  const float seen = stats.apl_nits * (stats.right - stats.left) * (stats.bottom - stats.top);
  if (transfer != kernels::FrameTransfer::Sdr) return seen;
  const auto luma_at = [](std::size_t bin) { return (static_cast<float>(bin) + 0.5F) / kShotBins; };
  float mean = 0.0F;
  for (std::size_t i = 0; i < stats.luma_hist.size(); ++i) mean += stats.luma_hist.at(i) * luma_at(i);
  float iris = 0.0F, measured = 0.0F;
  for (std::size_t i = 0; i < stats.luma_hist.size(); ++i) {
    const float luma = std::clamp(luma_at(i) + stats.mean - mean, 0.0F, 1.0F);
    iris += stats.luma_hist.at(i) * kernels::ref::srgb_eotf(luma);
    measured += stats.luma_hist.at(i) * std::pow(luma, 2.4F);
  }
  return measured > 0.0F ? seen * iris / measured : seen;
}

}  // namespace

ShotFrame shot_frame_of(std::int64_t pts_us, const kernels::FrameStats& stats,
                        kernels::FrameTransfer transfer) {
  ShotFrame out;
  out.pts_us = pts_us;
  out.transfer = transfer;
  out.histogram = stats.luma_hist;
  out.grid = stats.zones;
  out.mean = stats.mean;
  out.blue = stats.blue;
  out.chroma = stats.chroma;
  out.screen_nits = screen_nits_of(stats, transfer);
  out.light = ShotLight{.maxrgb_nits = stats.maxrgb_nits,
                        .apl_nits = stats.apl_nits,
                        .maxrgb_mean_nits = stats.maxrgb_mean_nits,
                        .bright = stats.bright,
                        .highlights = stats.highlights,
                        .skin = stats.skin};
  // ICtCp's I in kLinearBins bins brought back to kShotLumBins.
  static_assert(kernels::frame_stats::kLinearBins % kShotLumBins == 0);
  constexpr std::size_t kGroup = kernels::frame_stats::kLinearBins / kShotLumBins;
  for (std::size_t i = 0; i < stats.i_hist.size(); ++i)
    out.light.lum_hist.at(i / kGroup) += stats.i_hist.at(i);
  return out;
}

namespace {

// The relative light of an encoded luma: only the shape counts, zone_nits_of brings it to screen_nits.
float zone_light(float luma, kernels::FrameTransfer transfer) {
  switch (transfer) {
    case kernels::FrameTransfer::Pq:
      return kernels::ref::pq_eotf(luma);
    case kernels::FrameTransfer::Hlg:
      return std::pow(kernels::ref::hlg_inverse_oetf(luma), 1.2F);  // OOTF at 1,000 cd/m², gamma 1.2
    case kernels::FrameTransfer::Sdr:
      break;
  }
  return kernels::ref::srgb_eotf(luma);
}

}  // namespace

auto zone_nits_of(const ShotFrame& frame) -> decltype(frame.grid) {
  decltype(frame.grid) light{};
  float sum = 0.0F;
  for (std::size_t i = 0; i < light.size(); ++i) {
    light.at(i) = zone_light(std::max(frame.grid.at(i), 0.0F), frame.transfer);
    sum += light.at(i);
  }
  const float mean = sum / static_cast<float>(light.size());
  for (float& zone : light) zone = mean > 0.0F ? frame.screen_nits * zone / mean : frame.screen_nits;
  return light;
}

FlashCells zone_cells_of(const ShotFrame& frame) {
  const auto zones = zone_nits_of(frame);
  FlashCells cells;
  cells.w = kShotGrid;
  cells.h = kShotGrid;
  cells.nits.assign(zones.begin(), zones.end());
  return cells;
}

// --- Distance between two images ---

namespace {

// What changes between two images: the light (histogram), its place (grid), the color. From 0 to 1.
struct Change {
  float light = 0.0F;
  float place = 0.0F;
  float colour = 0.0F;
  float distance() const { return std::max({light, place, colour}); }
};

Change change_between(const ShotFrame& a, const ShotFrame& b) {
  float histogram = 0.0F;
  for (std::size_t i = 0; i < a.histogram.size(); ++i)
    histogram += std::abs(a.histogram.at(i) - b.histogram.at(i));
  float grid = 0.0F;
  for (std::size_t i = 0; i < a.grid.size(); ++i) grid += std::abs(a.grid.at(i) - b.grid.at(i));
  grid /= static_cast<float>(a.grid.size());
  // The histogram says the light changed; the grid, that it changed place (two shots of the same brightness,
  // framed differently); the color, a shot-reverse-shot of the same brightness.
  const float colour = std::abs(a.blue - b.blue) + std::abs(a.chroma - b.chroma);
  return Change{.light = std::min(0.5F * histogram, 1.0F),
                .place = std::min(2.5F * grid, 1.0F),
                .colour = std::min(3.0F * colour, 1.0F)};
}

}  // namespace

float frame_distance(const ShotFrame& a, const ShotFrame& b) {
  return change_between(a, b).distance();
}

bool blank_frame(const ShotFrame& frame) {
  const auto [low, high] = std::ranges::minmax(frame.grid);
  if (high - low >= kBlankZones) return false;
  return percentile(frame.histogram, 0.995F) < kBlankDark;
}

// --- Sums of a shot ---

void ShotCutter::Totals::add(const ShotFrame& f) {
  const ShotLight& l = f.light;
  apl_min = count == 0 ? l.apl_nits : std::min(apl_min, l.apl_nits);
  apl_max = std::max(apl_max, l.apl_nits);
  max_scl = std::max(max_scl, l.maxrgb_nits.back());
  ++count;
  for (std::size_t i = 0; i < histogram.size(); ++i) histogram.at(i) += f.histogram.at(i);
  mean += f.mean;
  blue += f.blue;
  chroma += f.chroma;
  for (std::size_t i = 0; i < maxrgb.size(); ++i) maxrgb.at(i) += l.maxrgb_nits.at(i);
  apl += l.apl_nits;
  maxrgb_mean += l.maxrgb_mean_nits;
  bright += l.bright;
  highlights += l.highlights;
  skin += l.skin;
  for (std::size_t i = 0; i < lum_hist.size(); ++i) lum_hist.at(i) += l.lum_hist.at(i);
}

ShotStats ShotCutter::Totals::stats() const {
  const auto n = static_cast<double>(std::max<std::size_t>(count, 1));
  std::array<float, kShotBins> parts{};
  for (std::size_t i = 0; i < parts.size(); ++i) parts.at(i) = static_cast<float>(histogram.at(i) / n);
  ShotStats out = stats_of(parts, static_cast<float>(mean / n), static_cast<float>(blue / n),
                           static_cast<float>(chroma / n));
  out.apl_nits = static_cast<float>(apl / n);
  return out;
}

ShotMeta ShotCutter::Totals::meta() const {
  ShotMeta out;
  if (count == 0) return out;
  const auto n = static_cast<double>(count);
  out.apl_min_nits = apl_min;
  out.apl_max_nits = apl_max;
  out.max_scl_nits = max_scl;
  ShotLight& m = out.mean;
  for (std::size_t i = 0; i < maxrgb.size(); ++i) m.maxrgb_nits.at(i) = static_cast<float>(maxrgb.at(i) / n);
  m.apl_nits = static_cast<float>(apl / n);
  m.maxrgb_mean_nits = static_cast<float>(maxrgb_mean / n);
  m.bright = static_cast<float>(bright / n);
  m.highlights = static_cast<float>(highlights / n);
  m.skin = static_cast<float>(skin / n);
  for (std::size_t i = 0; i < lum_hist.size(); ++i) m.lum_hist.at(i) = static_cast<float>(lum_hist.at(i) / n);
  out.apl_mean_nits = m.apl_nits;
  return out;
}

void ShotCutter::keep(const ShotFrame& frame) {
  if (totals_.count == 0) start_us_ = frame.pts_us;
  if (totals_.count > 0 && frame.rhythm) rhythm_.add(*frame.rhythm);
  totals_.add(frame);
  if (head_.size() < kEdgeKept) head_.push_back(frame);
  tail_.push_back(frame);
  if (tail_.size() > kEdgeKept) tail_.pop_front();
}

// --- Cut threshold ---

float ShotCutter::limit(std::int64_t pts_us) {
  while (!recent_.empty() && (recent_.size() > kRecent || recent_.front().pts_us < pts_us - kRecentUs))
    recent_.pop_front();
  // Without the jumps of cuts, the most recent at the end: in still shots, a cut's jump would be the only
  // distance and would bring the threshold to the ceiling, hiding the next cut.
  std::vector<float> drawn;
  drawn.reserve(recent_.size());
  for (const Motion& m : recent_)
    if (!m.cut) drawn.push_back(m.distance);
  const float middle = median(drawn);
  if (drawn.size() > kTrendPairs) drawn.erase(drawn.begin(), drawn.end() - kTrendPairs);
  const float moving =
      std::max(kCutMotion * middle, kTrendMotion * (drawn.size() >= kTrendMin ? trend(drawn) : 0.0F));
  return std::min(std::max(kCutBase, moving), kCutCap);
}

// --- Cutting ---

std::optional<Shot> ShotCutter::push(const ShotFrame& frame) {
  // The previous shot comes out as soon as this one lasts long enough not to merge into it. A pending jump
  // can still end this shot at its first image: the duration counts up to there.
  const std::int64_t until = jumped_.empty() ? frame.pts_us : jumped_.front().pts_us;
  std::optional<Shot> out;
  if (held_ && totals_.count > 0 && until - start_us_ >= kMinShotUs) {
    out = std::exchange(held_, std::nullopt);
    (void)advance(frame);  // held_ empty: a cut at this image would wait there, without returning anything
  } else {
    out = advance(frame);
  }
  return out;
}

std::optional<Shot> ShotCutter::advance(const ShotFrame& frame) {
  if (!anchor_) {
    keep(frame);
    anchor_ = frame;
    return std::nullopt;
  }
  const ShotFrame anchor = *anchor_;  // copy: the anchor changes along the way
  if (jumped_.empty()) return judge(anchor, frame);
  // A jump waits: the image that comes back near the anchor makes it a flash, kept in the shot without
  // serving as reference; after kFlashFrames images without return, it was a cut, at the jump's first image.
  if (frame_distance(anchor, frame) < std::min(0.5F * jump_, jump_limit_)) {
    keep_impact(frame.pts_us);
    return judge(anchor, frame);
  }
  // The start of a fast motion: the light and the color have not changed, only their place, and the next
  // drawing moves away by as much again. The jump then follows the recent-motion rule, judged on the upcoming
  // motion: without this, the first drawing of a pan on threes would open a shot.
  const float step = frame_distance(jumped_.back(), frame);
  jumped_.push_back(frame);
  if (jump_moves_ && step >= kHeldDrawing && jump_ <= kCutMotion * step) {
    recent_.push_back({.pts_us = jumped_.front().pts_us, .distance = jump_});
    recent_.push_back({.pts_us = frame.pts_us, .distance = step});
    for (const ShotFrame& f : jumped_) keep(f);
    jumped_.clear();
    anchor_ = frame;
    return std::nullopt;
  }
  if (step >= kHeldDrawing) jump_moves_ = false;  // another drawing, too close: not that motion
  if (jumped_.size() <= kFlashFrames) return std::nullopt;
  return confirm_jump();
}

// The pending jump stays in the shot, which notes it.
void ShotCutter::keep_impact(std::int64_t until_us) {
  if (jumped_.empty()) return;
  impacts_.push_back({.from_us = jumped_.front().pts_us, .until_us = until_us});
  for (const ShotFrame& f : jumped_) keep(f);
  jumped_.clear();
}

// The pending jump is a cut, at its first image.
std::optional<Shot> ShotCutter::confirm_jump() {
  const std::vector<ShotFrame> after = std::move(jumped_);
  jumped_.clear();
  std::optional<Shot> closed = cut_at(after.front().pts_us, jump_);
  recent_.push_back({.pts_us = after.front().pts_us, .distance = jump_, .cut = true});
  keep(after.front());
  anchor_ = after.front();
  // The images after the cut go through again one by one: none could have opened another shot in so few
  // images without the first cut being a flash itself.
  for (std::size_t i = 1; i < after.size(); ++i) {
    if (auto again = advance(after.at(i)); again && !closed) closed = again;
  }
  return closed;
}

// The image facing the anchor: in the shot, or put on hold if it jumps further than the threshold.
std::optional<Shot> ShotCutter::judge(const ShotFrame& anchor, const ShotFrame& frame) {
  const Change change = change_between(anchor, frame);
  const float jump = change.distance();
  const bool unveils = blank_frame(anchor) && !blank_frame(frame);
  const float threshold = unveils ? kHeldDrawing : limit(frame.pts_us);
  if (jump > threshold) {
    jumped_.push_back(frame);
    jump_ = jump;
    jump_limit_ = threshold;
    jump_moves_ = !unveils && jump <= kCutCap && std::max(change.light, change.colour) < 0.5F * kCutBase;
    return std::nullopt;
  }
  keep(frame);
  anchor_ = frame;
  if (jump >= kHeldDrawing) recent_.push_back({.pts_us = frame.pts_us, .distance = jump});
  return std::nullopt;
}

std::vector<Shot> ShotCutter::finish(std::int64_t end_us) {
  // A jump still pending at the end (three images at most) stays in the last shot.
  keep_impact(end_us);
  std::vector<Shot> out;
  // A last shot too short merges into the previous one.
  if (held_ && totals_.count > 0 && end_us - start_us_ < kMinShotUs) {
    held_->end_us = std::max(end_us, held_->start_us + 1);
    held_->cut_inside = true;
    discard_shot();
  }
  if (held_) {
    out.push_back(*held_);
    held_.reset();
  }
  if (auto closed = close_shot(end_us)) out.push_back(*closed);
  recent_.clear();
  anchor_.reset();
  return out;
}

ShotCutter::Stopped ShotCutter::stop(std::int64_t end_us) {
  std::optional<std::int64_t> cut_us = jump_us();
  // A shot the last judged jump has just opened: its images are those that waited.
  if (!first_shot_ && totals_.count > 0 && totals_.count + jumped_.size() <= kFlashFrames + 1) {
    cut_us = start_us_;
    discard_shot();
  }
  jumped_.clear();
  return {.shots = finish(cut_us.value_or(end_us)), .cut_us = cut_us};
}

// A cut confirmed at end_us, with jump jump. The shot that ends there waits for what follows (held_); if it
// is too short, it merges into the shot that starts (its opening cut was the stronger) or into the previous
// one. The first shot of the file has no previous one and no opening cut to compare: a logo or a title of
// three images stays its own shot rather than being swallowed by the next.
std::optional<Shot> ShotCutter::cut_at(std::int64_t end_us, float jump) {
  const bool file_start = !held_ && first_shot_ && starts_at_cut_;
  if (totals_.count > 0 && end_us - start_us_ < kMinShotUs && !file_start) {
    if (!held_ || jump < start_jump_) {  // the shot continues: this cut is erased
      cut_inside_ = true;
      return std::nullopt;
    }
    held_->end_us = end_us;  // the opening cut is erased: the short shot joins the previous one
    held_->cut_inside = true;
    discard_shot();
    start_jump_ = jump;
    return std::nullopt;
  }
  std::optional<Shot> closed = close_shot(end_us);
  start_jump_ = jump;
  if (!closed) return std::nullopt;
  return std::exchange(held_, closed);
}

void ShotCutter::discard_shot() {
  totals_ = {};
  rhythm_ = {};  // a short shot merged into a neighbor does not leave its pairs to the next shot
  cut_inside_ = false;
  impacts_.clear();
  head_.clear();
  tail_.clear();
}

// --- Closing a shot ---

// The part of the shot where the light really changes. Interpolated over its whole duration, a long shot
// ending in a fade to black would drift toward black from its start. The fade starts after the last image of
// the shot's end (tail_) still at the start's level, and ends at the first image of the shot's start (head_)
// already at the end's level. Not seen in these kept images (a fade longer than them): the whole shot.
void ShotCutter::ramp_of(Shot& shot, float begin, float end) const {
  const float near = 0.5F * kFadeDelta;
  std::int64_t from = shot.start_us;
  std::int64_t to = shot.end_us;
  for (std::size_t i = tail_.size(); i-- > 0;) {
    if (std::abs(tail_.at(i).mean - begin) <= near) {
      if (i + 1 < tail_.size()) from = std::max(from, tail_.at(i).pts_us);
      break;
    }
  }
  for (std::size_t i = 0; i < head_.size(); ++i) {
    if (std::abs(head_.at(i).mean - end) <= near) {
      if (i > 0) to = std::min(to, head_.at(i).pts_us);
      break;
    }
  }
  if (from >= to) return;  // a round trip within the shot: the whole shot
  if (from == shot.start_us && to == shot.end_us) return;
  shot.ramp_from_us = from;
  shot.ramp_to_us = to;
}

std::optional<Shot> ShotCutter::close_shot(std::int64_t end_us) {
  if (totals_.count == 0) return std::nullopt;
  Shot shot;
  shot.start_us = start_us_;
  shot.end_us = std::max(end_us, shot.start_us + 1);
  shot.cut_before = first_shot_ ? starts_at_cut_ : true;
  shot.cut_inside = std::exchange(cut_inside_, false);
  shot.impacts = std::exchange(impacts_, {});
  first_shot_ = false;
  shot.meta = totals_.meta();
  shot.rhythm = rhythm_.rhythm();
  shot.first = totals_.stats();
  shot.last = shot.first;
  if (totals_.count >= 2 * kFadeFrames) {
    const std::size_t edge = std::clamp(totals_.count / 6, std::size_t{4}, kEdgeKept);
    Totals first, last;
    for (std::size_t i = 0; i < edge; ++i) {
      first.add(head_.at(i));
      last.add(tail_.at(tail_.size() - edge + i));
    }
    const ShotStats begin = first.stats();
    const ShotStats end = last.stats();
    if (std::abs(begin.mean - end.mean) > kFadeDelta) {
      shot.first = begin;
      shot.last = end;
      shot.fade = true;
      ramp_of(shot, begin.mean, end.mean);
    }
  }
  discard_shot();
  return shot;
}

}  // namespace kirari::media
