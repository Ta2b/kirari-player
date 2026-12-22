// The gpu stage (upscale_stage.h): its construction, its buffers and its summary in the log.
#include <algorithm>
#include <array>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "chain/plan/chain_shape.h"
#include "chain/plan/factor.h"
#include "chain/plan/work_size.h"
#include "chain/run/rife_plan.h"
#include "chain/run/upscale_stage.h"
#include "core/log.h"
#include "kernels/spec/rife.h"

namespace kirari::app::play {

// --- Host waits ---

// "host profile · wait …: median, p95 (count)" in the final log, if the wait was timed.
void UpscaleStage::HostWaits::log(std::string_view what) {
  if (us.empty()) return;
  std::ranges::sort(us);
  log_channel("gpu")->info("host profile · wait {}: median {:.2f} ms, p95 {:.2f} ms ({})", what,
                           static_cast<double>(us[us.size() / 2]) / 1000.0,
                           static_cast<double>(us[us.size() * 95 / 100]) / 1000.0, us.size());
}

// --- Construction ---

namespace {

gpu::Shape planes(int channels, int width, int height) {
  return gpu::Shape{.dims = {1, channels, height, width}};
}

// The stage's output: SPAN's, or without it the working size (graded copies, warps_spanned).
gpu::Shape output_shape(const UpscaleSetup& s) {
  const int factor = s.engine != nullptr ? kSpanFactor : 1;
  return planes(3, s.work_width * factor, s.work_height * factor);
}

// Without SPAN, the grade before the warp grades a copy of each source (warps_spanned), which RIFE does not
// read. Neither GMFSS nor Smooth: they make their frames from the working sources (the display grades).
// TemporalFix yes: its output takes the place of the ingested frame (upscale_temporal.cpp), so the copy takes
// it after it, like SPAN, and the grade runs once per source right after TemporalFix.
bool graded_copies(const UpscaleSetup& s) {
  return s.engine == nullptr && s.grader != nullptr && !s.yuv_slots && s.gmfss.use == GmfssUse::Off &&
         !s.smooth_drawings;
}

// The display grades each frame of this chain: the log says so, otherwise only the absence of the final line
// of the grade before the warp shows it.
void note_screen_grade(const UpscaleSetup& s, bool interpolates, bool spanned) {
  if (s.grader == nullptr || !interpolates || spanned) return;
  log_channel("gpu")->info(
      "grade before the warp: not on this chain (GMFSS, Smooth, RIFE or DistilDRBA as the frame variant, "
      "or warp before SPAN), the screen grades each frame");
}

}  // namespace

UpscaleStage::UpscaleStage(VideoStageInit init, UpscaleSetup setup)
    : RingStage(
          std::move(init), static_cast<std::uint32_t>(setup.slots.size()), setup.slots.front().generation,
          smooth_extra_frames(setup.smooth_drawings) + temporal_extra_frames(setup.temporal_fix != nullptr)),
      setup_(std::move(setup)) {
  graded_copies_ = graded_copies(setup_);
  note_screen_grade(setup_, interpolates(), warps_spanned());
  reuse_.check = setup_.span_reuse.check;
  reuse_.tiles.enabled = setup_.span_reuse.tiles;
  if (setup_.engine != nullptr) reuse_.tiles.set_grid(setup_.engine->span_tile_grid());
  // SPAN alone: the pair for reuse or tiles is measured ahead (look_ahead), as under RIFE.
  reuse_.alone = setup_.engine != nullptr && !interpolates() && setup_.distil_drba == nullptr;
  // What the tiles will do, said at startup: their grid, or why this SPAN does not compute any.
  if (setup_.engine != nullptr) {
    const kernels::SpanTileGrid& grid = reuse_.tiles.grid();
    if (reuse_.tiles.active())
      log_channel("gpu")->info("tiled SPAN: grid of {} × {} tiles of {} × {} work pixels", grid.cols,
                               grid.rows, grid.tile_w, grid.tile_h);
    else if (!reuse_.tiles.enabled)
      log_channel("gpu")->info("tiled SPAN: off (only an identical frame is taken over, whole)");
    else
      log_channel("gpu")->info(
          "tiled SPAN: this engine only computes the whole frame (only the native SPAN computes them)");
  }
}

// --- Summary in the log ---

UpscaleStage::~UpscaleStage() {
  stop();
  log_temporal();
  log_shots();
  if (fences_mapped_) setup_.backend->kernels()->unmap_fences(setup_.yuv_slots->fence_block());
  log_interpolation();
  const char* motion = gmfss_only()                                            ? "GMFSS union"
                       : setup_.distil_drba != nullptr && !setup_.drba_by_shot ? "DistilDRBA"
                                                                               : "RIFE";
  if (setup_.late_fate) {
    log_channel("gpu")->info(
        "Interpolation: {} instants left late without computation, {} computed after their instant",
        late_dropped_, late_computed_);
  }
  if (late_pairs_ > 0) {
    log_channel("gpu")->info("{}: {} pairs late on the clock, {} instants skipped to catch up", motion,
                             late_pairs_, late_instants_);
  }
  if (skipped_ > 0) {
    log_channel("gpu")->info(
        "{} source frames skipped before computation, already past: the chain is slower "
        "than the video",
        skipped_);
  }
  if (interpolates()) {
    const std::string cadence =
        setup_.live && setup_.live->free_active()
            ? "Auto"
            : factor_log(setup_.live ? setup_.live->factor_now() : setup_.rife_factor);
    log_channel("gpu")->info("{} {}: {} pairs, {} interpolated, {} scene cuts, {} held drawings", motion,
                             cadence, pairs_, interpolated_, cuts_, held_);
  }
  if (setup_.live && setup_.live->cuts().active())
    log_channel("gpu")->info(
        "cuts: {} disagreements between RIFE and the pre-analysis shots, {} RIFE cuts in a burst "
        "set aside",
        cut_disagreements_, burst_cuts_);
  scores_waits_.log("from the pair's measurements");
  motion_waits_.log("from motion");
}

void UpscaleStage::log_interpolation() const {
  if (setup_.rife_motion != nullptr) {
    log_channel("gpu")->info(
        "RIFE motion: {} passes; {} pairs with one pass, {} with several (of which {} without a middle pass)",
        rife_runs_, single_pairs_, multi_pairs_, direct_pairs_);
  }
  if (strong_derived_ != 0)
    log_channel("gpu")->info("strong pairs: {} instants deduced from the middle (fewer RIFE passes)",
                             strong_derived_);
  if (setup_.gmfss.use != GmfssUse::Off) {
    log_channel("gpu")->info(
        "GMFSS union: {} pairs, {} fusions ({} on arrival), {} pairs ahead of which {} reused and {} without "
        "fusion",
        gmfss_.pairs + gmfss_.ahead_pairs, gmfss_.fusions, gmfss_.early_fusions, gmfss_.ahead_pairs,
        gmfss_.ahead_used, gmfss_.ahead_wasted);
    log_channel("gpu")->info(
        "GMFSS alone: {} advances reused without an instant in time, {} advances avoided (deadline passed)",
        gmfss_.ahead_adopted_all_late, gmfss_.ahead_declined_expired);
  }
  if (moving_.pairs > 0) {
    const auto pairs = static_cast<double>(moving_.pairs);
    log_channel("gpu")->info(
        "Moving area over {} pairs: changed blocks {:.0f} %, box {:.0f} %, box under half {} times",
        moving_.pairs, 100.0 * moving_.block_sum / pairs, 100.0 * moving_.box_sum / pairs,
        moving_.small_boxes);
  }
  if (const std::string reuse = reuse_.summary(); !reuse.empty()) log_channel("gpu")->info("{}", reuse);
  if (const std::string tiles = reuse_.tiles.summary(); !tiles.empty()) log_channel("gpu")->info("{}", tiles);
  // A frame's work is only queued with a free slot: these waits are time when the stage was not feeding the
  // GPU because the display had not returned a slot yet.
  if (const SlotWaits& waits = slot_waits(); waits.count > 0)
    log_channel("gpu")->info("ring: {} waits for a free slot, {:.1f} ms in all, the longest {:.1f} ms",
                             waits.count, static_cast<double>(waits.total_us) / 1000.0,
                             static_cast<double>(waits.longest_us) / 1000.0);
  if (early_.passes > 0)
    log_channel("gpu")->info(
        "RIFE: {} passes queued on the arrival of {} pairs, without waiting for their slot", early_.passes,
        early_.pairs);
  if (setup_.span_early)
    log_channel("gpu")->info(
        "SPAN B: {} launched on the pair's arrival, {} reached a write submission, "
        "{:.1f} ms of host lead accumulated up to that submission",
        span_body_ahead_, span_body_seen_, static_cast<double>(span_body_headroom_us_) / 1000.0);
  if (encodes_kept_ + encodes_followed_ + encodes_after_gap_ + encodes_cold_ > 0)
    log_channel("gpu")->info(
        "RIFE: encoding reused on {} passes, B alone on {}, A and B on {} after a pair without a pass and "
        "{} "
        "cold",
        encodes_kept_, encodes_followed_, encodes_after_gap_, encodes_cold_);
  if (setup_.distil_drba != nullptr) {
    log_channel("gpu")->info(
        "DistilDRBA: {} passes, of which {} without the frame on one side (start, cut); {} instants without "
        "a pass "
        "(held side)",
        drba_.runs, drba_.edges, drba_.held);
  }
  if (setup_.smooth_drawings) {
    const auto& h = smoothed_holds_;
    log_channel("gpu")->info(
        "Smooth: {} holds blended into one motion (over 2 sources: {}, 3: {}, 4: {}, 5: {}, 6: {})",
        h[2] + h[3] + h[4] + h[5] + h[6], h[2], h[3], h[4], h[5], h[6]);
  }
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

void UpscaleStage::map_yuv_fences() {
  log_channel("gpu")->info("frames written in YUV into the encoder's frames");
  const std::span<std::byte> block = setup_.yuv_slots->fence_block();
  fences_mapped_ = !block.empty() && setup_.backend->kernels()->map_fences(block);
  if (fences_mapped_) log_channel("gpu")->info("export signals written by the GPU, without a host callback");
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<void, Refusal> UpscaleStage::allocate() {
  gpu::Backend& backend = *setup_.backend;
  const gpu::BackendCaps caps = backend.capabilities();
  copies_ = caps.lanes > 1 && !setup_.one_lane ? 2U : 1U;
  if (setup_.yuv_slots && !caps.yuv_targets) {
    return refuse(RefusalCode::FormatUnsupported,
                  std::format("gpu stage: backend {} does not write YUV for the encoder", caps.name));
  }
  ring_direct_ = caps.ring_targets && !setup_.yuv_slots &&
                 (warps_spanned() || (by_motion() && setup_.engine == nullptr));
  if (ring_direct_) log_channel("gpu")->info("intermediate frames written directly into the ring slot");
  if (setup_.yuv_slots) map_yuv_fences();
  const int w = setup_.work_width;
  const int h = setup_.work_height;
  const auto alloc = [&](std::unique_ptr<gpu::TensorBuffer>& into, const gpu::Shape& shape) {
    auto tensor = backend.alloc_tensor(gpu::TensorType::F16, shape);
    if (tensor) into = std::move(*tensor);
    return tensor ? std::expected<void, Refusal>{} : std::unexpected(std::move(tensor.error()));
  };
  for (auto& rgb : rgb_) {
    if (auto ok = alloc(rgb, planes(3, w, h)); !ok) return ok;
  }
  const gpu::Shape out_shape = output_shape(setup_);
  if (warps_spanned()) {
    for (auto& spanned : spanned_) {
      if (auto ok = alloc(spanned, out_shape); !ok) return ok;
    }
    for (std::uint32_t i = 0; i < copies_ && !ring_direct_; ++i) {
      if (auto ok = alloc(middle_outs_[i], out_shape); !ok) return ok;
    }
  } else if (setup_.engine != nullptr) {
    if (auto ok = alloc(output_, out_shape); !ok) return ok;
  }
  if (interpolates() && (setup_.rife_width != w || setup_.rife_height != h)) {
    for (auto& buffer : small_) {
      if (auto ok = alloc(buffer, planes(3, setup_.rife_width, setup_.rife_height)); !ok) return ok;
    }
  }
  if (interpolates() && !warps_spanned() && !ring_direct_) {
    for (std::uint32_t i = 0; i < copies_; ++i) {
      if (auto ok = alloc(middles_[i], planes(3, w, h)); !ok) return ok;
    }
  }
  if (auto ok = allocate_temporal(); !ok) return ok;
  if (looks_ahead()) {  // per shot too: RIFE first, DistilDRBA with it (allocate_ahead)
    if (auto ok = allocate_ahead(); !ok) return ok;
  }
  if (drba()) return allocate_drba();
  if (rife_buffers()) {
    const kernels::RifeGeometry g = kernels::rife_geometry(setup_.rife_width, setup_.rife_height);
    for (std::uint32_t i = 0; i < copies_; ++i) {
      if (auto ok = alloc(rife_ins_[i], planes(setup_.rife_planes, g.padded_width, g.padded_height)); !ok)
        return ok;
    }
    if (setup_.rife != nullptr) {
      if (auto ok = alloc(rife_out_, planes(3, g.padded_width, g.padded_height)); !ok) return ok;
    } else {
      for (MotionBuffers& mid : mids_) {
        if (auto ok = alloc(mid.flow, planes(4, g.padded_width, g.padded_height)); !ok) return ok;
        if (auto ok = alloc(mid.mask, planes(1, g.padded_width, g.padded_height)); !ok) return ok;
      }
      if (auto ok = alloc(flow_, planes(4, g.padded_width, g.padded_height)); !ok) return ok;
      if (auto ok = alloc(mask_, planes(1, g.padded_width, g.padded_height)); !ok) return ok;
    }
  }
  return allocate_gmfss();
}

}  // namespace kirari::app::play
