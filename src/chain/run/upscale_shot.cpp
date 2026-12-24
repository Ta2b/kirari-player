#include "chain/run/upscale_shot.h"

#include <utility>

#include "core/log.h"

namespace kirari::app::play {

int estimators_of(const UpscaleSetup& setup) {
  const int count = (setup.rife != nullptr ? 1 : 0) + (setup.rife_motion != nullptr ? 1 : 0) +
                    (setup.distil_drba != nullptr ? 1 : 0);
  return setup.drba_by_shot ? count - 1 : count;
}

std::expected<void, Refusal> check_by_shot(const UpscaleSetup& setup) {
  // Both motion variants, with SPAN (the same buffers and the same warp order in both engines), without GMFSS
  // or smoothed drawings, which the switch does not follow.
  if (!setup.drba_by_shot) return {};
  if (setup.distil_drba == nullptr || setup.rife_motion == nullptr || setup.rife != nullptr ||
      !setup.drba_motion || setup.engine == nullptr || setup.gmfss.use != GmfssUse::Off ||
      setup.smooth_drawings || setup.live == nullptr) {
    return refuse(
        RefusalCode::FieldOutOfRange,
        "gpu stage: shot by shot without DistilDRBA and RIFE motion with SPAN, or with GMFSS or the "
        "smoothed drawings");
  }
  return {};
}

namespace {

// Without SPAN, the grade before the warp grades a copy of each source (warps_spanned), which RIFE does not
// read. Neither GMFSS nor Smooth: they make their frames from the working sources (the display grades).
// TemporalFix yes: its output takes the place of the ingested frame (upscale_temporal.cpp), so the copy takes
// it after it, like SPAN, and the grade runs once per source right after TemporalFix.
bool graded_copies(const UpscaleSetup& s) {
  return s.engine == nullptr && s.grader != nullptr && !s.yuv_slots && s.gmfss.use == GmfssUse::Off &&
         !s.smooth_drawings;
}

}  // namespace

ShotEngines::ShotEngines(const UpscaleSetup& setup) : setup_(setup), graded_copies_(graded_copies(setup)) {
  // The display grades each frame of this chain: the log says so, otherwise only the absence of the final
  // line of the grade before the warp shows it.
  if (setup_.grader == nullptr || !interpolates() || warps_spanned()) return;
  log_channel("gpu")->info(
      "grade before the warp: not on this chain (GMFSS, Smooth, RIFE or DistilDRBA as the frame variant, "
      "or warp before SPAN), the screen grades each frame");
}

std::expected<void, Refusal> ShotEngines::follow(const DecodedFrame& frame,
                                                 const std::optional<SourceAt>& previous,
                                                 const std::function<std::expected<void, Refusal>()>& leave) {
  if (!setup_.drba_by_shot || setup_.live == nullptr || frame.pts_us == kNoPts) return {};
  const ShotPlanBook& book = setup_.live->shot_plan();
  const std::int64_t at_us = shot_us(frame);
  const std::optional<ShotChoice> choice = book.at(at_us);
  if (!choice) {  // not analyzed yet: the engine stays
    ++play_.unknown_frames;
  } else if (const bool want = choice->motion == ShotMotion::Drba; want != play_.drba) {
    const bool fresh = !previous || previous->epoch != frame.epoch || previous->pts_us == kNoPts;
    const bool cut = !fresh && book.cut_between(shot_us(*previous), at_us).value_or(false);
    if (fresh || cut) {
      if (auto ok = leave(); !ok) return ok;
      log_channel("gpu")->info("shot by shot: {} at {:.1f} s, {}", want ? "DistilDRBA" : "RIFE",
                               static_cast<double>(frame.pts_us) / 1e6, book.describe(at_us));
      play_.drba = want;
      ++(want ? play_.to_drba : play_.to_rife);
    } else {
      ++play_.held_back;  // never in the middle of a shot
    }
  }
  ++(play_.drba ? play_.drba_frames : play_.rife_frames);
  return {};
}

bool ShotEngines::temporal_wanted(const DecodedFrame& frame) {
  if (!setup_.temporal_by_shot || setup_.live == nullptr) return true;
  // A shot not analyzed yet keeps TemporalFix: flicker costs more than one pass too many.
  const std::optional<ShotChoice> choice = setup_.live->shot_plan().at(shot_us(frame));
  const bool wanted = !choice || choice->temporal;
  ++(wanted ? play_.temporal_frames : play_.temporal_skipped);
  return wanted;
}

void ShotEngines::log() const {
  if (setup_.drba_by_shot) {
    log_channel("gpu")->info(
        "shot by shot: {} frames under DistilDRBA, {} under RIFE ({} before their shot's analysis); {} "
        "switches to DistilDRBA, {} to RIFE, {} kept for lack of a known cut",
        play_.drba_frames, play_.rife_frames, play_.unknown_frames, play_.to_drba, play_.to_rife,
        play_.held_back);
  }
  if (setup_.temporal_by_shot) {
    log_channel("gpu")->info("shot by shot: TemporalFix on {} ingestions, skipped on {}",
                             play_.temporal_frames, play_.temporal_skipped);
  }
}

}  // namespace kirari::app::play
