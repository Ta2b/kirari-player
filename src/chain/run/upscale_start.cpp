// The gpu stage (upscale_stage.h): its construction, its buffers and its summary in the log.
#include <format>
#include <string>
#include <utility>

#include "chain/plan/chain_shape.h"
#include "chain/plan/factor.h"
#include "chain/run/rife_plan.h"
#include "chain/run/upscale_stage.h"
#include "core/log.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {

// --- Construction ---

UpscaleStage::UpscaleStage(VideoStageInit init, UpscaleSetup setup)
    : RingStage(
          std::move(init), static_cast<std::uint32_t>(setup.slots.size()), setup.slots.front().generation,
          smooth_extra_frames(setup.smooth_drawings) + temporal_extra_frames(setup.temporal_fix != nullptr)),
      shared_(std::move(setup), [this](std::size_t k) { return next(k); }) {
  frames_ahead_ = temporal_frames_ahead(shared_, setup_.drba_by_shot || engines_.drba() ? 1
                                                 : engines_.smooths()                   ? kSmoothMaxHold - 1
                                                                                        : 0);
}

// --- Summary in the log ---

UpscaleStage::~UpscaleStage() {
  stop();
  temporal_.log();
  engines_.log();
  writer_.close();
  motion_.log();
  gmfss_.log();
  span_.log();
  // A frame's work is only queued with a free slot: these waits are time when the stage was not feeding the
  // GPU because the display had not returned a slot yet.
  if (const SlotWaits& waits = slot_waits(); waits.count > 0)
    log_channel("gpu")->info("ring: {} waits for a free slot, {:.1f} ms in all, the longest {:.1f} ms",
                             waits.count, static_cast<double>(waits.total_us) / 1000.0,
                             static_cast<double>(waits.longest_us) / 1000.0);
  motion_.log_early();
  span_.log_early();
  passes_.log();
  drba_.log();
  smooth_.log();
  if (setup_.late_fate) {
    log_channel("gpu")->info(
        "Interpolation: {} instants left late without computation, {} computed after their instant",
        late_dropped_, late_computed_);
  }
  const char* motion = engines_.gmfss_only()                                   ? "GMFSS union"
                       : setup_.distil_drba != nullptr && !setup_.drba_by_shot ? "DistilDRBA"
                                                                               : "RIFE";
  grid_.log_late(motion);
  if (skipped_ > 0) {
    log_channel("gpu")->info(
        "{} source frames skipped before computation, already past: the chain is slower "
        "than the video",
        skipped_);
  }
  if (engines_.interpolates()) {
    const std::string cadence =
        setup_.live && setup_.live->free_active()
            ? "Auto"
            : factor_log(setup_.live ? setup_.live->factor_now() : setup_.rife_factor);
    log_channel("gpu")->info("{} {}: {} pairs, {} interpolated, {} scene cuts, {} held drawings", motion,
                             cadence, pairs_.pairs(), grid_.interpolated(), pairs_.cuts(), pairs_.held());
  }
  pairs_.log();
  scores_waits_.log("from the pair's measurements");
  motion_.log_waits();
}

// --- Startup and buffers ---

std::expected<std::unique_ptr<VideoStage>, Refusal> UpscaleStage::start(VideoStageInit init,
                                                                        UpscaleSetup setup) {
  if (setup.backend == nullptr || setup.backend->kernels() == nullptr) {
    return refuse(RefusalCode::FieldMissing, "gpu stage: backend without kernels");
  }
  if (setup.work_width == 0 && setup.work_height == 0) {
    setup.work_width = setup.source_width;
    setup.work_height = setup.source_height;
  }
  if (setup.work_width < 1 || setup.work_height < 1 || setup.work_width > setup.source_width ||
      setup.work_height > setup.source_height) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("gpu stage: work size {}x{} outside the source {}x{}", setup.work_width,
                              setup.work_height, setup.source_width, setup.source_height));
  }
  if (auto ok = check_by_shot(setup); !ok) return std::unexpected(std::move(ok.error()));
  const int estimators = estimators_of(setup);  // per shot: DistilDRBA and RIFE count as one
  if (estimators > 1) {
    return refuse(RefusalCode::FieldOutOfRange,
                  "gpu stage: RIFE frame, RIFE motion or DistilDRBA, only one of the three");
  }
  if ((setup.rife != nullptr || setup.rife_motion != nullptr) &&
      !kernels::is_rife_input_planes(setup.rife_planes))
    return refuse(RefusalCode::InputMismatch,
                  std::format("gpu stage: RIFE with {} input planes", setup.rife_planes));
  if (estimators == 1 && setup.live == nullptr &&
      (setup.rife_factor.num <= setup.rife_factor.den || !valid_factor(setup.rife_factor))) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("gpu stage: RIFE {} outside ]1, {}]",
                                                            factor_log(setup.rife_factor), kMaxRifeFactor));
  }
  if (setup.rife_width == 0 && setup.rife_height == 0) {
    setup.rife_width = setup.work_width;
    setup.rife_height = setup.work_height;
  }
  if (setup.rife_width < 1 || setup.rife_height < 1 || setup.rife_width > setup.work_width ||
      setup.rife_height > setup.work_height) {
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("gpu stage: RIFE at {}x{} outside the work size {}x{}", setup.rife_width,
                              setup.rife_height, setup.work_width, setup.work_height));
  }
  if ((setup.rife != nullptr || (setup.distil_drba != nullptr && !setup.drba_motion)) &&
      (setup.rife_width != setup.work_width || setup.rife_height != setup.work_height)) {
    return refuse(RefusalCode::ShapeInvalid,
                  "gpu stage: RIFE frame and DistilDRBA frame at the work size only");
  }
  if (setup.slots.empty() || setup.slots.size() > kMaxRingSlots) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("gpu stage: 1 to {} slots", kMaxRingSlots));
  }
  const int factor = setup.engine != nullptr ? kSpanFactor : 1;
  for (const RingSlotDesc& slot : setup.slots) {
    if (slot.width != setup.work_width * factor || slot.height != setup.work_height * factor) {
      return refuse(RefusalCode::ShapeInvalid,
                    std::format("slot {}: {}x{} instead of the output {}x{}", slot.index, slot.width,
                                slot.height, setup.work_width * factor, setup.work_height * factor));
    }
  }
  std::unique_ptr<UpscaleStage> stage(new UpscaleStage(std::move(init), std::move(setup)));
  if (auto ok = stage->allocate(); !ok) return std::unexpected(std::move(ok.error()));
  if (auto started = stage->RingStage::start("gpu"); !started)
    return std::unexpected(std::move(started.error()));
  return stage;
}

std::expected<void, Refusal> UpscaleStage::allocate_middles(int factor) {
  if (writer_.direct()) return {};
  for (std::uint32_t i = 0; i < copies_; ++i) {
    if (auto ok = alloc_planes(*setup_.backend, middles_[i], 3, setup_.work_width * factor,
                               setup_.work_height * factor);
        !ok)
      return ok;
  }
  return {};
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<void, Refusal> UpscaleStage::allocate() {
  gpu::Backend& backend = *setup_.backend;
  copies_ = backend.capabilities().lanes > 1 && !setup_.one_lane ? 2U : 1U;
  const bool spanned = engines_.warps_spanned();
  if (auto ok = writer_.open(spanned || (engines_.by_motion() && setup_.engine == nullptr)); !ok) return ok;
  for (WorkFrame& frame : frames_.both()) {
    if (auto ok = alloc_planes(backend, frame.rgb, 3, setup_.work_width, setup_.work_height); !ok) return ok;
  }
  if (auto ok = span_.allocate(); !ok) return ok;
  if (spanned) {
    if (auto ok = allocate_middles(setup_.engine != nullptr ? kSpanFactor : 1); !ok) return ok;
  }
  if (engines_.interpolates() &&
      (setup_.rife_width != setup_.work_width || setup_.rife_height != setup_.work_height)) {
    for (WorkFrame& frame : frames_.both()) {
      if (auto ok = alloc_planes(backend, frame.reduced, 3, setup_.rife_width, setup_.rife_height); !ok)
        return ok;
    }
  }
  if (engines_.interpolates() && !spanned) {
    if (auto ok = allocate_middles(1); !ok) return ok;
  }
  if (auto ok = temporal_.allocate(frames_ahead_); !ok) return ok;
  if (engines_.looks_ahead()) {
    if (auto ok = ahead_.allocate(); !ok) return ok;
    // Shot by shot: the stage starts under RIFE (drba() false), DistilDRBA's buffers are added here.
    if (setup_.drba_by_shot) {
      if (auto ok = drba_.allocate(); !ok) return ok;
    }
    if (engines_.smooths()) {
      if (auto ok = smooth_.allocate(); !ok) return ok;
    }
  }
  if (engines_.drba()) return drba_.allocate();
  if (engines_.interpolates() && !engines_.gmfss_only()) {
    if (auto ok = passes_.allocate(copies_); !ok) return ok;
    if (auto ok = motion_.allocate(); !ok) return ok;
  }
  return gmfss_.allocate();
}

}  // namespace kirari::app::play
