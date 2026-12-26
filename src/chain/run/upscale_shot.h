// Which engines of the gpu stage (upscale_stage.h) serve the current frame: those of the setup, or, under
// per-shot Auto (shot_plan.h), DistilDRBA and RIFE motion loaded together, one or the other depending on the
// shot of the arriving frame, and TemporalFix only on the shots that ask for it.
//
// The engine only changes at a known shot cut (or at the start of an epoch): the pair that spans the cut is
// not interpolated, and neither engine reads the frames of the other shot.
#pragma once

#include <expected>
#include <functional>
#include <optional>

#include "chain/plan/free_engines.h"
#include "chain/plan/shot_plan.h"
#include "chain/run/source_frames.h"
#include "chain/run/upscale_setup.h"
#include "core/frame.h"
#include "core/types.h"

namespace kirari::app::play {

// The interpolation engines of a setup counted (per shot: DistilDRBA and RIFE for one), and the refusal of a
// chain shape that the switch does not follow.
int estimators_of(const UpscaleSetup& setup);
std::expected<void, Refusal> check_by_shot(const UpscaleSetup& setup);

class ShotEngines {
 public:
  explicit ShotEngines(const UpscaleSetup& setup);

  bool interpolates() const {
    return setup_.rife != nullptr || setup_.rife_motion != nullptr || drba() || gmfss_only();
  }
  bool drba() const { return setup_.distil_drba != nullptr && (!setup_.drba_by_shot || play_.drba); }
  bool drba_motion() const { return drba() && setup_.drba_motion; }
  bool gmfss_only() const { return setup_.gmfss.use == GmfssUse::Only; }
  // Motion is estimated then deformed at the warp (motion variant), rather than RIFE's image
  // itself.
  bool by_motion() const { return setup_.rife_motion != nullptr && !(setup_.drba_by_shot && play_.drba); }
  // The warp reads SPAN's outputs: sources upscaled by SPAN, or without SPAN their graded copies.
  bool warps_spanned() const {
    const bool spanned = setup_.engine != nullptr ? setup_.warp_after_span : graded_copies_;
    return spanned && (by_motion() || drba_motion());
  }
  // SPAN without interpolation: the pair for reuse or tiles is measured ahead, as under RIFE.
  bool span_alone() const {
    return setup_.engine != nullptr && !interpolates() && setup_.distil_drba == nullptr;
  }
  // Held drawings may blend into one motion (upscale_smooth.h).
  bool smooths() const { return setup_.smooth_drawings && (by_motion() || gmfss_only()); }
  // The next frame is ingested and measured before the work of the current pair (upscale_ahead.h). Not with
  // DistilDRBA, which already reads the next frame.
  bool looks_ahead() const { return (interpolates() || span_alone()) && !drba(); }
  MotionEngine kind() const { return drba() ? MotionEngine::DistilDrba : MotionEngine::Rife; }

  // The engine of the arriving frame's shot, changed at a cut only. leave: what the engine being left had
  // launched ahead for this frame, to read back and forget before the change.
  std::expected<void, Refusal> follow(const DecodedFrame& frame, const std::optional<SourceAt>& previous,
                                      const std::function<std::expected<void, Refusal>()>& leave);
  // TemporalFix on this ingestion.
  bool temporal_wanted(const DecodedFrame& frame);
  void log() const;

 private:
  const UpscaleSetup& setup_;
  ShotPlay play_;
  bool graded_copies_;
};

}  // namespace kirari::app::play
