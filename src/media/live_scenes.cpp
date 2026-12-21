// Playback scenes (live_scenes.h): a hard cut opens a scene, whose average slides over kLiveWindow images;
// the flash limiter follows the same images.
#include "media/live_scenes.h"

#include <algorithm>
#include <iterator>

namespace kirari::media {

void LiveScenes::push(std::int64_t pts_us, const kernels::FrameStats& stats,
                      kernels::FrameTransfer transfer) {
  const ShotFrame frame = shot_frame_of(pts_us, stats, transfer);
  const std::scoped_lock lock(mutex_);
  // A repeated or slightly late pts is skipped (pts_step, flash_guard.h). A jump, forward as backward, opens
  // a scene: the history no longer follows the video. A jump back also forgets what lies ahead of it.
  const PtsStep step = previous_ ? pts_step(previous_->pts_us, pts_us) : PtsStep::Next;
  if (step == PtsStep::Stale) return;
  const bool jump = step == PtsStep::Jump && pts_us < previous_->pts_us;
  if (!previous_ || step == PtsStep::Jump || frame_distance(*previous_, frame) > kLiveCut) {
    ++serial_;
    frames_ = 0;
    histogram_ = {};
    light_ = {};
    mean_ = blue_ = chroma_ = 0.0F;
  }
  if (jump) {
    kept_.clear();
    dims_.clear();
  }
  cells_ = zone_cells_of(frame);
  const bool flashing = flashes_.push(pts_us, cells_);
  dim(pts_us, flashing);
  previous_ = frame;
  // Scene average: each image enters it with weight 1 / (images seen), never under 1 / kLiveWindow: beyond
  // five seconds of scene, the average slides and still follows a fade or a drift of the light, instead of
  // staying frozen on its history.
  frames_ = std::min(frames_ + 1, kLiveWindow);
  const float w = 1.0F / static_cast<float>(frames_);
  const auto mix = [w](float& into, float value) { into += w * (value - into); };
  for (std::size_t i = 0; i < histogram_.size(); ++i) mix(histogram_.at(i), frame.histogram.at(i));
  mix(mean_, frame.mean);
  mix(blue_, frame.blue);
  mix(chroma_, frame.chroma);
  for (std::size_t i = 0; i < light_.maxrgb_nits.size(); ++i)
    mix(light_.maxrgb_nits.at(i), frame.light.maxrgb_nits.at(i));
  mix(light_.apl_nits, frame.light.apl_nits);
  mix(light_.maxrgb_mean_nits, frame.light.maxrgb_mean_nits);
  mix(light_.bright, frame.light.bright);
  mix(light_.highlights, frame.light.highlights);
  mix(light_.skin, frame.light.skin);
  for (std::size_t i = 0; i < light_.lum_hist.size(); ++i)
    mix(light_.lum_hist.at(i), frame.light.lum_hist.at(i));
  ShotStats scene = stats_of(histogram_, mean_, blue_, chroma_);
  scene.apl_nits = light_.apl_nits;
  kept_.push_back({.pts_us = pts_us,
                   .scene = {.stats = scene, .light = light_, .serial = serial_, .flashing = flashing}});
  while (kept_.size() > kLiveKept) kept_.pop_front();
}

std::optional<LiveScene> LiveScenes::at(std::int64_t pts_us, std::int64_t max_gap_us) const {
  const std::scoped_lock lock(mutex_);
  const auto after = std::ranges::upper_bound(kept_, pts_us, {}, &Entry::pts_us);
  if (after == kept_.begin()) return std::nullopt;
  const Entry& found = *std::prev(after);
  if (pts_us - found.pts_us > max_gap_us) return std::nullopt;
  return found.scene;
}

std::optional<FlashDim> LiveScenes::dim_at(std::int64_t pts_us) const {
  const std::scoped_lock lock(mutex_);
  return dim_in(dims_, pts_us);
}

void LiveScenes::missed(std::int64_t pts_us) {
  const std::scoped_lock lock(mutex_);
  if (kept_.empty() || pts_step(kept_.back().pts_us, pts_us) != PtsStep::Next) {
    flashes_.missed(pts_us);
    return;
  }
  // The lost image keeps the scene and the light of the one before it: inside a sequence, it is dimmed like
  // its neighbors instead of being shown at full light.
  const bool flashing = flashes_.missed(pts_us);
  dim(pts_us, flashing);
  LiveScene scene = kept_.back().scene;
  scene.flashing = flashing;
  kept_.push_back({.pts_us = pts_us, .scene = scene});
  while (kept_.size() > kLiveKept) kept_.pop_front();
}

void LiveScenes::dim(std::int64_t pts_us, bool flashing) {
  dimmer_.push(pts_us, cells_, flashing ? flashes_.danger_from() : std::nullopt, flashes_.limited_until(),
               flashes_.danger_red());
  for (FlashDim& gains : dimmer_.take()) dims_.push_back(std::move(gains));
  while (dims_.size() > kLiveKept) dims_.pop_front();
}

}  // namespace kirari::media
