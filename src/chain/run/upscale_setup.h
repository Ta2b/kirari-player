// What the gpu stage (upscale_stage.h) is started with: its engines, its sizes, its modes and render's ring.
// Read only once the stage runs; each object of the chain reads its own part of it.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "chain/run/live_settings.h"
#include "chain/run/source_grade.h"
#include "chain/run/upscale_reuse.h"
#include "chain/run/upscale_slots.h"
#include "core/clock.h"
#include "core/ring.h"
#include "gpu/backend.h"
#include "gpu/lanes.h"
#include "kernels/spec/warp.h"

namespace kirari::app::play {

// The stage's choice (UpscaleSetup::gmfss): nothing or GMFSS alone, one fusion at each instant.
enum class GmfssUse : std::uint8_t { Off, Only };

struct GmfssSetup {
  GmfssUse use = GmfssUse::Off;
  gpu::Engine* pair = nullptr;
  gpu::Engine* fusion = nullptr;
  bool direct_splats = false;
};

// The backend lane (gpu/lanes.h) of the work named lane: its own, or the upscaling one in a chain that keeps
// a single lane (UpscaleSetup::one_lane). An engine must load on the lane where it plays: its activations are
// placed in that lane's area, which stays allocated when the engine moves to another.
constexpr gpu::Lane played_lane(gpu::Lane lane, bool one_lane) {
  return one_lane ? gpu::Lane::Upscale : lane;
}

struct UpscaleSetup {
  gpu::Backend* backend = nullptr;  // outlives the stage
  gpu::Engine* engine = nullptr;    // SPAN at the working shapes; nullptr: no upscale
  // Temporal stabilization (upscale_temporal.cpp): seven frames and their features (temporal_features
  // channels, encoded once per frame by temporal_encoder); nullptr: off. Reads kTemporalFixRadius more.
  gpu::Engine* temporal_fix = nullptr;
  gpu::Engine* temporal_encoder = nullptr;
  int temporal_features = 0;
  // Playback (clock present): an instant identical to the displayed frame is neither computed nor written.
  bool skip_held = false;
  SpanReuseSetup span_reuse;    // SPAN taken over from the anchor, or by tiles (upscale_reuse.h,
                                // upscale_tiles.h)
  gpu::Engine* rife = nullptr;  // RIFE at rife_geometry(working); nullptr: no interpolation
  // Motion variant of RIFE (motion_model.h): flow and mask, warp at the output. Replaces rife; one pass at
  // the middle of the pair serves all of it when motion is low.
  gpu::Engine* rife_motion = nullptr;
  int rife_planes = 11;  // input planes of rife and rife_motion: 11 (v1) or 7 (v2)
  // DistilDRBA instead of RIFE, at the padded planes of rife_geometry(working).
  gpu::Engine* distil_drba = nullptr;
  // distil_drba returns the flow (1 × 4) and the mask (1 × 1) of the final warp instead of the image
  // ("motion" variant, drba_model.h, or the fused one with two outputs): the warp and the blend are done
  // here, after SPAN when warp_after_span (one SPAN per source instead of one per created frame).
  bool drba_motion = false;
  // Per-shot Auto (shot_plan.h, upscale_shot.cpp): distil_drba and rife_motion, both loaded in their motion
  // variant, serve one or the other depending on the frame's shot (LiveSettings::shot_plan), switching at
  // cuts only; temporal_by_shot: temporal_fix only on the shots that ask for it.
  bool drba_by_shot = false;
  bool temporal_by_shot = false;
  bool drba_fused = false;  // the engine only reads the time in pair01
  Factor rife_factor{.num = 1,
                     .den = 1};  // ×num/den when interpolation runs (at most ×10, limits::kRifeFactor)
  // --one-lane: everything on the Upscale lane, without overlap. Slower, but each engine's GPU time becomes
  // its own cost again instead of including that of the other lanes.
  bool one_lane = false;
  // In playback (clock present): b's SPAN at the arrival of the pair, before what the next frame queues.
  bool span_early = false;
  // Settings changed during playback (RIFE factor, downscale, deband) and RIFE counters; nullptr: rife_factor
  // and Area for the whole playback.
  std::shared_ptr<LiveSettings> live;
  // Master clock: intermediate instants past before they are ready are skipped, the whole pair if none
  // remains (the chain catches up instead of falling behind the audio). nullptr: never.
  const MasterClock* clock = nullptr;
  int source_width = 0;  // decoded frames
  int source_height = 0;
  int work_width = 0;  // engine input, at most the source; 0: the source
  int work_height = 0;
  // Motion variant of RIFE (or of DistilDRBA) with SPAN: SPAN once per source frame, the warp at the output
  // size on the upscaled frames (kernels/spec/warp.h: a, b and the output at one size, the motion scaled). No
  // effect for other estimators or without SPAN.
  bool warp_after_span = false;
  // Fast mode: each instant is compared with the predicted clock just before its computation; past, it is
  // neither computed nor written (Fate::Late). A source is still written when nothing else of its pair is on
  // screen, or when its SPAN is done anyway for the next pair (UpscaleStage::left_late). Without a copy of b
  // (poses kept); DistilDRBA included.
  bool late_fate = false;
  // "Smooth held drawings" (play.toml interpolation.smooth_held_drawings, --smooth-drawings): a drawing held
  // over two to kSmoothMaxHold sources, followed by a new drawing already read, blends into a single motion
  // (rife_plan.h, smooth_hold_u) instead of staying frozen and then jumping. RIFE motion only, without kept
  // poses; the stage then reads up to kSmoothMaxHold - 1 frames ahead (frames_ahead). A longer hold, or a cut
  // one, keeps the source pace.
  bool smooth_drawings = false;
  GmfssSetup gmfss;  // GMFSS Fortuna Union (upscale_gmfss.cpp)
  // The filter that reads the frames at the warp of RIFE's motion variant (PlaySettings::cubic_warp).
  kernels::RifeWarp warp = kernels::RifeWarp::Bilinear;
  bool pan_lock = false;            // global motion at the same warp (spec/warp_pan.h), always in playback
  std::vector<RingSlotDesc> slots;  // render's ring, at SPAN's output size
  // The grade before the warp (source_grade.h): each source graded once, at its SPAN output when the warp
  // follows it, or on its copy without SPAN (warps_spanned); nullptr: the display grades each displayed
  // frame.
  std::shared_ptr<SourceGrader> grader;
  // Export through a CUDA sink: the encoder's frames behind the slots, through write_yuv; nullptr: the ring.
  std::shared_ptr<const YuvSlots> yuv_slots;
};

}  // namespace kirari::app::play
