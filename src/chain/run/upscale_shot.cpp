// Per-shot Auto in the gpu stage (shot_plan.h): DistilDRBA and RIFE motion loaded together, one or the other
// depending on the shot of the arriving frame, and TemporalFix only on the shots that ask for it.
//
// The engine only changes at a known shot cut (or at the start of an epoch): the pair that spans the cut is
// not interpolated, and neither engine reads the frames of the other shot. What the engine being left had
// launched ahead for the arriving frame (DistilDRBA: the next frame ingested and measured in drba_.after;
// RIFE: ahead_ and the motion measurement) is read back and forgotten; the frame is ingested again.
#include "chain/run/upscale_shot.h"

#include <utility>

#include "chain/run/upscale_stage.h"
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

std::expected<void, Refusal> UpscaleStage::follow_shot(const DecodedFrame& frame) {
  if (!setup_.drba_by_shot || setup_.live == nullptr || frame.pts_us == kNoPts) return {};
  const ShotPlanBook& book = setup_.live->shot_plan();
  const std::optional<ShotChoice> choice = book.at(frame.pts_us);
  if (!choice) {  // not analyzed yet: the engine stays
    ++shot_.unknown_frames;
  } else if (const bool want = choice->motion == ShotMotion::Drba; want != shot_.drba) {
    const bool fresh =
        !frames_.previous || frames_.previous->epoch != frame.epoch || frames_.previous->pts_us == kNoPts;
    const bool cut = !fresh && book.cut_between(frames_.previous->pts_us, frame.pts_us).value_or(false);
    if (fresh || cut) {
      gpu::KernelOps& ops = *setup_.backend->kernels();
      if (shot_.drba) {  // DistilDRBA → RIFE: the next frame read ahead by DistilDRBA is no longer used
        for (auto* ticket : {&drba_.after_ticket, &drba_.bridge_ticket}) {
          if (const auto pending = std::exchange(*ticket, std::nullopt)) {
            if (auto taken = ops.scores_take(*pending); !taken)
              return std::unexpected(std::move(taken.error()));
          }
        }
        drba_.after_scores.reset();
        drba_.after_id.reset();
        drba_.bridge = false;
        drba_.continuous = false;
        drba_.small_taken = false;
      } else {  // RIFE → DistilDRBA: neither is RIFE's next frame and its motion measurement
        if (const std::uint64_t pending = std::exchange(ahead_.ticket, 0); pending != 0) {
          if (auto taken = ops.scores_take(pending); !taken) return std::unexpected(std::move(taken.error()));
        }
        ahead_.id.reset();
        if (auto ok = settle_motion(); !ok) return ok;
      }
      forget_motion();
      log_channel("gpu")->info("shot by shot: {} at {:.1f} s, {}", want ? "DistilDRBA" : "RIFE",
                               static_cast<double>(frame.pts_us) / 1e6, book.describe(frame.pts_us));
      shot_.drba = want;
      ++(want ? shot_.to_drba : shot_.to_rife);
    } else {
      ++shot_.held_back;  // never in the middle of a shot
    }
  }
  ++(shot_.drba ? shot_.drba_frames : shot_.rife_frames);
  return {};
}

bool UpscaleStage::temporal_wanted(const DecodedFrame& frame) {
  if (!setup_.temporal_by_shot || setup_.live == nullptr) return true;
  // A shot not analyzed yet keeps TemporalFix: flicker costs more than one pass too many.
  const std::optional<ShotChoice> choice = setup_.live->shot_plan().at(frame.pts_us);
  const bool wanted = !choice || choice->temporal;
  ++(wanted ? shot_.temporal_frames : shot_.temporal_skipped);
  return wanted;
}

void UpscaleStage::log_shots() const {
  if (setup_.drba_by_shot) {
    log_channel("gpu")->info(
        "shot by shot: {} frames under DistilDRBA, {} under RIFE ({} before their shot's analysis); {} "
        "switches to DistilDRBA, {} to RIFE, {} kept for lack of a known cut",
        shot_.drba_frames, shot_.rife_frames, shot_.unknown_frames, shot_.to_drba, shot_.to_rife,
        shot_.held_back);
  }
  if (setup_.temporal_by_shot) {
    log_channel("gpu")->info("shot by shot: TemporalFix on {} ingestions, skipped on {}",
                             shot_.temporal_frames, shot_.temporal_skipped);
  }
}

}  // namespace kirari::app::play
