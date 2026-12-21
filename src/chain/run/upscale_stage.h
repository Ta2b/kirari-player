// The gpu stage of the vertical slice on a loaded backend (gpu/backend.h). Each decoded frame is ingested as
// RGB FP16 at the working size (downscaled by the menu's filter, LiveSettings::reduction, if it is smaller
// than the source). With RIFE, the pair (previous frame, frame) gives the instants of its output grid
// (core/cadence.h: t = k/N for ×N; ×1.5 alternates t = 2/3, then t = 1/3 and the frame), the frame itself
// when it is on the grid (rife_plan.h decides whether RIFE runs). Each output is upscaled by SPAN (×2) and
// written into a ring slot that render presents. Without a SPAN engine, the output passes through at the
// working size.
//
// DistilDRBA (kernels/spec/distil_drba.h) too, at the working size: one pass of its graph per intermediate
// frame, on three frames; it reads the frame after the pair, one frame of latency.
//
// Chain order: RIFE estimates motion at the working size. The warp and the blend are done before SPAN (SPAN
// then cleans up their small defects), or after it (warp_after_span: one SPAN per source instead of one per
// created frame); the Auto order puts the warp after SPAN above a 1080-line output or from ×3 (settings.h,
// warp_after_span).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chain/plan/free_engines.h"
#include "chain/plan/shot_plan.h"
#include "chain/run/live_settings.h"
#include "chain/run/rife_plan.h"
#include "chain/run/ring_stage.h"
#include "chain/run/source_grade.h"
#include "chain/run/temporal_window.h"
#include "chain/run/upscale_drba.h"
#include "chain/run/upscale_gmfss.h"
#include "chain/run/upscale_reuse.h"
#include "chain/run/upscale_slots.h"
#include "chain/run/video_stage.h"
#include "core/cadence.h"
#include "core/free_grid.h"
#include "core/moving_area.h"
#include "core/ring.h"
#include "gpu/backend.h"
#include "gpu/kernel_ops.h"
#include "kernels/spec/distil_drba.h"
#include "kernels/spec/frame_stats.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"

namespace kirari::app::play {

// --- Stage settings ---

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
  // Scale per pair (upscale_half.cpp): rife_motion at pair_scale_side of rife_width × rife_height, for the
  // passes of pairs with strong motion; nullptr: rife_motion everywhere.
  gpu::Engine* rife_motion_half = nullptr;
  int rife_planes = 11;  // input planes of rife and rife_motion: 11 (v1) or 7 (v2)
  // DistilDRBA instead of RIFE, at the padded planes of rife_geometry(working).
  gpu::Engine* distil_drba = nullptr;
  int drba_align = 64;  // multiple of DistilDRBA's padded planes: 128 at half flow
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
  // Size at which RIFE (motion variant only) estimates motion, at most the working size; 0: the working size.
  // Smaller (720p for a 4K output), a second ingestion gives it, and the warp deforms the working frames with
  // this scaled motion.
  int rife_width = 0;
  int rife_height = 0;
  // Motion variant of RIFE (or of DistilDRBA) with SPAN: SPAN once per source frame, the warp at the output
  // size on the upscaled frames (kernels/spec/warp.h: a, b and the output at one size, the motion scaled). No
  // effect for other estimators or without SPAN.
  bool warp_after_span = false;
  // Fast mode at constant step: each instant is compared with the predicted clock just before its
  // computation; past, it is neither computed nor written (Fate::Late). A late source keeps its SPAN when the
  // next pair reads it. Without a copy of b (poses kept); DistilDRBA included.
  bool late_fate = false;
  // "Smooth held drawings" (play.toml smooth_drawings, --smooth-drawings): a drawing held over two to
  // kSmoothMaxHold sources, followed by a new drawing already read, blends into a single motion (rife_plan.h,
  // smooth_hold_u) instead of staying frozen and then jumping. RIFE motion only, without kept poses; the
  // stage then reads up to kSmoothMaxHold - 1 frames ahead (frames_ahead). A longer hold, or a cut one, keeps
  // the source pace.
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

// The gpu stage under shot-by-shot Auto (upscale_shot.cpp, shot_plan.h): its interpolation engines counted
// (DistilDRBA and RIFE for one), and the refusal of a chain shape that the switch does not follow.
int estimators_of(const UpscaleSetup& setup);
std::expected<void, Refusal> check_by_shot(const UpscaleSetup& setup);

// --- The stage ---

class UpscaleStage final : public RingStage {
 public:
  // Refusal: backend without kernels, slots missing or of a size that is not the engine's output
  // (ShapeInvalid), RIFE factor out of range, tensors refused by the backend, thread refused.
  static std::expected<std::unique_ptr<VideoStage>, Refusal> start(VideoStageInit init, UpscaleSetup setup);
  ~UpscaleStage() override;

 private:
  UpscaleStage(VideoStageInit init, UpscaleSetup setup);
  std::expected<void, Refusal> allocate();
  void map_yuv_fences();  // the export: the signals of its YUV frames written by the GPU, if it can
  struct GridChoice {
    bool free_mode = false;
    bool on_grid = false;
    std::uint32_t wanted = 1;
    std::size_t late = 0;
    std::optional<core::CadenceStep> step;
  };
  std::expected<std::uint32_t, Refusal> outputs(const DecodedFrame& frame) override;
  std::expected<void, Refusal> ingest_arrival(const DecodedFrame& frame, const gpu::IngestSpec& spec);
  std::expected<std::optional<core::CadenceStep>, Refusal> advance_cadence(const DecodedFrame& frame,
                                                                           Factor factor, bool free_mode);
  std::expected<GridChoice, Refusal> plan_grid(const DecodedFrame& frame);
  std::size_t count_late_instants(const DecodedFrame& frame, Factor factor, const core::CadenceStep& step,
                                  bool free_mode, std::uint32_t& wanted);
  std::expected<std::int64_t, Refusal> measure_pair(const DecodedFrame& frame, PairFacts& facts);
  void fill_instants(const DecodedFrame& frame, const core::CadenceStep* step, bool runs, std::size_t late);
  std::expected<void, Refusal> settle_span(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                           const PairFacts& facts);
  void record_pair_flags(const DecodedFrame& frame, const PairFacts& facts, bool free_mode, bool runs,
                         std::int64_t lead_us);
  std::expected<std::uint32_t, Refusal> finish_pair_setup(const DecodedFrame& frame,
                                                          const gpu::IngestSpec& spec, const PairFacts& facts,
                                                          bool free_mode, bool runs, std::int64_t lead_us);
  std::expected<void, Refusal> health() override { return setup_.backend->kernels()->health(); }
  bool passed(const DecodedFrame& frame, const DecodedFrame& next) override;
  Fate fate(const DecodedFrame& frame, std::uint32_t output) override;
  std::int64_t planned_gap_us(std::uint32_t output) const override;
  void skip(const DecodedFrame& frame, std::uint32_t output) override;
  std::expected<void, Refusal> late(const DecodedFrame& frame, std::uint32_t output) override;
  Fate drba_fate(std::uint32_t output);
  // DistilDRBA, instant written for held b: the source frame itself (left == right), on screen afterwards.
  Output held_b(Output made, const DecodedFrame& frame, std::uint32_t output);
  std::expected<Output, Refusal> produce(const DecodedFrame& frame, std::uint32_t output, std::uint32_t slot,
                                         std::uint64_t wait_value, std::uint64_t signal_value) override;
  std::expected<Output, Refusal> produce_source(const DecodedFrame& frame, std::int64_t pts_us,
                                                std::uint32_t slot, const gpu::RingWrite& sync);
  std::expected<Output, Refusal> produce_spanned_middle(const DecodedFrame& frame, std::uint32_t output,
                                                        std::uint32_t slot, const gpu::RingWrite& sync,
                                                        Output made);
  std::expected<Output, Refusal> produce_direct_middle(const DecodedFrame& frame, std::uint32_t output,
                                                       std::uint32_t slot, const gpu::RingWrite& sync,
                                                       Output made);
  std::expected<void, Refusal> interpolate_unspanned(std::uint32_t output, float t);
  // Where an intermediate frame goes: a tensor, or directly the ring slot (ring_direct_).
  struct Target {
    const gpu::Tensor* tensor = nullptr;
    const gpu::RingTarget* ring = nullptr;
  };
  // Intermediate frame output + 1 of outputs_ by rife_motion's motion, from a and b into out (all three at
  // one size: the working size, or the output size after SPAN).
  std::expected<void, Refusal> interpolate_by_motion(std::uint32_t output, const gpu::Tensor& a,
                                                     const gpu::Tensor& b, const Target& out);
  // A pair taken from the start at every instant (direct_run_): RIFE at t, its measurement of the first
  // instant read back at the next pair, then the warp.
  std::expected<void, Refusal> interpolate_direct(std::uint32_t output, float t, const gpu::Motion& other,
                                                  const gpu::Tensor& a, const gpu::Tensor& b,
                                                  const Target& out);
  // warp_blend and warp_blend_poses into out (KernelOps, or their _ring variants).
  std::expected<void, Refusal> blend(const gpu::Tensor& a, const gpu::Tensor& b, const gpu::Motion& motion,
                                     float t, const Target& out) const;
  std::expected<void, Refusal> blend_poses(const gpu::Tensor& a, const gpu::Tensor& b,
                                           const gpu::Motion& motion, const gpu::Motion* previous, float t,
                                           const Target& out) const;
  // The warp and the composition write the intermediate frame directly into the slot
  // (BackendCaps::ring_targets): after SPAN, or without SPAN through the motion variant. middle_outs_ and
  // middles_ are then not allocated.
  bool ring_direct_ = false;
  // RIFE's image at instant t, cropped into middle().
  std::expected<void, Refusal> interpolate_image(float t);
  // RIFE's motion variant at instant t, into flow and mask.
  std::expected<void, Refusal> run_motion(float t, const gpu::Tensor& flow, const gpu::Tensor& mask);
  bool interpolates() const {
    return setup_.rife != nullptr || setup_.rife_motion != nullptr || drba() || gmfss_only();
  }
  bool drba() const { return setup_.distil_drba != nullptr && (!setup_.drba_by_shot || shot_.drba); }
  bool drba_motion() const { return drba() && setup_.drba_motion; }
  // DistilDRBA (upscale_drba.cpp): its tensors; the arrival of frame b instead of its ingestion
  // (rgb_[current_] receives b, the frame before the pair moves into drba_.before); the pair measurements
  // (taken over from the previous arrival if it took them for its next frame); the next frame ingested into
  // drba_.after and measured against b; then the intermediate frame output + 1 of outputs_ into middle().
  std::expected<void, Refusal> allocate_drba();
  std::expected<void, Refusal> drba_arrive(const DecodedFrame& frame, const gpu::IngestSpec& spec);
  // The skipped frame, kept as the frame before.
  void keep_skipped(const DecodedFrame& frame);
  // The pre-analysis shots and the pair's burst of cuts (previous_, frame), measured.
  void judge_cuts(const DecodedFrame& frame, PairFacts& facts);
  // The measured pair enters the counters (pairs, cuts, held drawings); a cut forgets the motion.
  void count_measured(const PairFacts& facts);
  // A Fast mode pair of `written` frames: FreeRate's cadence, and the count of "Turn off interpolation if the
  // card cannot keep up" (motion_cut.h). `source_only`: Fast mode reduced it to its source for lack of time.
  void count_free(const PairFacts& facts, int written, bool source_only);
  // Pair debugging (pair_marks.h): (previous_, frame) held or cut, in the log (Stats)
  void mark_pair(const DecodedFrame& frame, const PairFacts& facts);
  kernels::RifeGeometry drba_geometry() const;  // where DistilDRBA estimates: RIFE's size
  std::expected<gpu::PairScores, Refusal> drba_scores(const DecodedFrame& frame);
  std::expected<void, Refusal> drba_next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                         bool measure);
  // Before the next frame: b's SPAN ahead (span_b_early), then drba_next under DistilDRBA.
  std::expected<void, Refusal> before_next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                           const PairFacts& facts);
  // timed: the host wait of the readback goes to the final profile (keep_scores_wait).
  std::expected<void, Refusal> settle_after_scores(bool timed = true);
  void keep_scores_wait(std::int64_t waited_us);
  // pts(b) − pts(a), or 0 if either frame has no timestamp.
  static constexpr std::int64_t pts_gap_us(std::int64_t a_us, std::int64_t b_us) {
    return a_us != kNoPts && b_us != kNoPts ? b_us - a_us : 0;
  }
  std::expected<void, Refusal> interpolate_drba(std::uint32_t output);
  // Motion variant: the pass returns flow and mask, then the warp of a and b (upscaled if spanned, working
  // otherwise) into out.
  std::expected<void, Refusal> interpolate_drba_motion(std::uint32_t output, bool spanned, const Target& out);
  // The pass inputs for this call (rife_input, or rife_time when the frames are already there), then the
  // pass.
  std::expected<void, Refusal> run_drba(const kernels::DrbaCall& call, std::span<gpu::Tensor> results);
  // Copy of a frame of out's size (held side): the ring write, or a tensor copy.
  std::expected<void, Refusal> copy_out(const gpu::Tensor& image, const Target& out) const;
  // The instant is returned without a pass: the side of the pair it looks at is a held drawing.
  bool drba_side_held(const kernels::DrbaCall& call) const;
  // A cut between two frames measured outside the current pair (b and after, the bridge, Smooth's lead):
  // pair_cut's judgment, pre-analysis shots and score relative to the area outside black bars.
  bool cut_measured(const gpu::PairScores& scores, std::int64_t left_pts_us, std::int64_t right_pts_us) const;
  // Measurements ahead (upscale_ahead.cpp): when the next frame is already waiting behind this one, it is
  // ingested and measured against it before the work of the current pair. At its arrival, the frame then only
  // waits for that measurement, long finished, and not for the whole GPU queue: the host queues the next pair
  // while the GPU finishes this one. Not with DistilDRBA, which already reads the next frame (drba_next).
  struct Ahead {
    std::unique_ptr<gpu::TensorBuffer> rgb;      // at the working size
    std::unique_ptr<gpu::TensorBuffer> at_rife;  // at RIFE's size, if small_ (not "small": a Windows macro)
    std::optional<SourceId> id;                  // the ingested frame, if it is
    std::uint32_t epoch = 0;
    gpu::Reduction reduce;
    std::uint64_t ticket = 0;  // measurements (left, id) launched; 0: none
    SourceId left;
    bool debanded = false;  // the frame ingested ahead, debanded
  };
  Ahead ahead_;
  bool ahead_scores_ = true;  // false if the backend has no scores_start
  // The analysis of the source frames for the grade (frame_stats_start), read back without waiting into
  // LiveSettings::scenes; false if the backend cannot do it.
  bool frame_stats_ = true;
  double useful_area_ = 1.0;  // the share outside black bars of the last analyzed frame
  struct PendingStats {
    std::uint64_t ticket = 0;
    std::int64_t pts_us = 0;
    kernels::FrameTransfer transfer = kernels::FrameTransfer::Sdr;  // the flash limiter
  };
  std::vector<PendingStats> stats_pending_;
  std::uint64_t stats_dropped_ = 0;  // abandoned readbacks, logged once
  void analyze_source(const DecodedFrame& frame);
  bool looks_ahead() const { return (interpolates() || reuse_.alone) && !drba(); }
  // Measured latency of the output frames (FrameLatency); 0 without a measurement.
  std::int64_t latency_us() const { return setup_.live ? setup_.live->latency().us() : 0; }
  std::expected<void, Refusal> allocate_ahead();
  // The frame already ingested ahead moves into rgb_[current_] (and small_); false otherwise.
  bool take_ahead(const DecodedFrame& frame, const gpu::IngestSpec& spec);
  // The pair measurements (previous frame, current frame): launched ahead if they were.
  std::expected<gpu::PairScores, Refusal> pair_scores();
  // frame's next frame, if it is waiting, ingested and measured against frame. The pair measurement is only
  // launched if it can be used (next_pair_measured, or always_scores for smoothed drawings); pair_scores does
  // it on demand otherwise.
  std::expected<void, Refusal> look_ahead(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                          bool always_scores = false);
  // Idle interpolation (×1 without Fast mode, hidden window) does not read the next pair's measurement.
  bool next_pair_measured() const;
  // RIFE motion goes straight to instant t, without a middle pass: without "keep the poses", when the
  // previous pair moved a lot (several instants), or when the pair has only one instant, outside the middle.
  // The same rule prepares RIFE's input (prepare_rife_input) and decides the pair.
  bool motion_direct(float t) const;
  // rife_in() at instant t for the current pair: its frames are written there once per pair
  // (prepare_rife_input), only the instant afterwards (rife_time), when the backend can; nothing if the
  // instant is already there.
  std::expected<void, Refusal> fill_rife_input(float t);
  // The pair's frames into RIFE's other input, on the measurement lane, before the pair's work: they are
  // written while RIFE is still reading the previous pair's input.
  std::expected<void, Refusal> prepare_rife_input();
  // The current pair's frames and instant t into rife_in(): without rewriting the grid if it is already there
  // (rife_pair), otherwise everything (rife_input).
  std::expected<void, Refusal> write_rife_pair(float t);
  // RIFE's pass on engine from rife_in(), after telling the engine what its previous pass already encoded
  // (the fused RIFE keeps it): the same frames in the same buffer, at another instant (next_times_only), or
  // the following pair, A being the B of its previous pass (next_pair_follows).
  std::expected<void, Refusal> enqueue_rife(gpu::Engine& engine, std::span<gpu::Tensor> results);
  struct RifeEncoded;
  // enqueue_rife from input, whose rife_pair_ buffer holds frames; last: the previous pass of this input set,
  // updated.
  std::expected<void, Refusal> enqueue_on(gpu::Engine& engine, const gpu::Tensor& input,
                                          const std::array<std::uint64_t, 2>& images, RifeEncoded& last,
                                          std::span<gpu::Tensor> results);
  // Number of the frame ingested into rgb_[i] and small_[i], new at each ingestion.
  std::array<std::uint64_t, 2> source_serial_{};
  // The other buffer of rgb_ and small_ becomes current_, for a new frame: its number too.
  void next_source() {
    current_ ^= 1U;
    source_serial_[current_] = ++serials_;
    gmfss_.pair_ready = false;  // GMFSS: the pair must be redone
  }
  std::uint64_t serials_ = 0;
  // The frames of each rife_ins_ buffer by their number, A then B; 0 for a frame that is not a source as
  // ingested (smoothed B) or a failed write.
  std::array<std::array<std::uint64_t, 2>, 2> rife_in_images_{};
  struct RifeEncoded {
    const gpu::Engine* engine = nullptr;  // null: nothing certain (start, cut, jump, failed pass)
    std::uint32_t buffer = 0;
    std::array<std::uint64_t, 2> images{};
  };
  RifeEncoded rife_encoded_;             // the last RIFE pass carried through
  std::uint64_t encodes_kept_ = 0;       // passes announced without an encoder (same pair)
  std::uint64_t encodes_followed_ = 0;   // passes announced with only B to encode
  std::uint64_t encodes_after_gap_ = 0;  // A and B encoded: the previous pair had no pass
  std::uint64_t encodes_cold_ = 0;       // A and B encoded: start, cut, jump, another engine, smoothed B
  bool rife_in_pair_ = false;            // rife_in() holds the current pair's frames
  float rife_in_t_ = 0.0F;               // and this instant
  bool rife_time_ = true;                // false if the backend has no rife_time
  bool rife_pair_op_ = true;             // false if the backend has no rife_pair
  std::array<bool, 2> rife_mesh_{};      // rife_ins_[i] holds the grid, written by a rife_input
  // Motion is estimated at RIFE's size then deformed at the warp (motion variant), rather than RIFE's image
  // itself.
  bool by_motion() const { return setup_.rife_motion != nullptr && !(setup_.drba_by_shot && shot_.drba); }
  // The frame RIFE and the pair measurements work on: the downscaled one if there is one.
  const gpu::Tensor& rife_source(std::uint32_t index) const {
    return small_[index] ? small_[index]->tensor() : rgb_[index]->tensor();
  }
  // What the pair decisions (held drawing, SPAN taken over) measure: the raw frame before temporal
  // stabilization when t is one of its outputs still kept, otherwise t itself.
  const gpu::Tensor& decision_source(const gpu::Tensor& t) const {
    if (setup_.temporal_fix == nullptr) return t;
    const auto raw = temporal_.origin_of(t);
    return raw ? temporal_.rgb[*raw]->tensor() : t;
  }
  // The warp reads spanned_: sources upscaled by SPAN, or without SPAN their graded copies (graded_copies_).
  bool warps_spanned() const {
    const bool spanned = setup_.engine != nullptr ? setup_.warp_after_span : graded_copies_;
    return spanned && (by_motion() || drba_motion());
  }
  bool graded_copies_ = false;  // set at construction
  // SPAN of the current frame into its spanned_ buffer, once (no pass on a held drawing: the previous
  // frame's).
  std::expected<void, Refusal> span_current();
  // b's SPAN before its first use (UpscaleSetup::span_early): the grade stays at that first use.
  bool span_b_may_lead() const;
  std::expected<void, Refusal> span_b_early();
  // Queues SPAN on the Upscale lane; the grade stays at the source's first use.
  std::expected<void, Refusal> span_body();
  // The SPAN buffer of the arrived frame, as soon as its pair is measured (reuse_span_ known), and not at its
  // first SPAN: the pair's warp takes spanned(current_) before span_current queues SPAN.
  void pick_span_buffer();
  // The frame takes over the anchor's SPAN (upscale_reuse.h): held drawing, or copy of a blended hold.
  std::expected<bool, Refusal> reuses_span(const DecodedFrame& frame, const PairFacts& facts, bool held,
                                           const gpu::Reduction& reduce);
  const gpu::Tensor& spanned(std::uint32_t index) const { return spanned_[span_of_[index]]->tensor(); }
  bool spanned_now_ = false;
  bool span_body_queued_ = false;
  std::int64_t span_body_enqueued_us_ = 0;
  std::uint64_t span_body_ahead_ = 0;
  std::uint64_t span_body_seen_ = 0;
  std::int64_t span_body_headroom_us_ = 0;
  std::array<std::uint32_t, 2> span_of_{0, 1};  // spanned_ buffer of each rgb_ frame
  // Held drawing: the anchor's SPAN output is used (output_ if output_has_source_, or its spanned_ buffer).
  SpanReuse reuse_;
  bool reuse_span_ = false;
  bool copy_pair_ = false;  // RIFE with poses after a held drawing: no pass, only b is written
  bool b_shown_ = false;    // DistilDRBA: b is written in this pair (held b side)
  // The output that writes b (b_shown_, copy_written_): fate() is asked again when the output waits for a
  // slot, and must then return Write again, not Same.
  std::uint32_t b_output_ = 0;
  bool held_same_ = false;          // source of a held drawing, already on screen: Same
  bool shown_source_ = false;       // the last frame written is a source
  bool copy_written_ = false;       // b is written in this pair
  bool output_has_source_ = false;  // output_ holds the previous frame's SPAN
  // SPAN (if present) then the write into the slot.
  std::expected<void, Refusal> finish(const gpu::Tensor& rgb, std::uint32_t slot, const gpu::RingWrite& sync);
  // The write of a frame at the ring's size.
  std::expected<void, Refusal> write_slot(const gpu::Tensor& image, std::uint32_t slot,
                                          const gpu::RingWrite& sync);

  UpscaleSetup setup_;
  // Backend lane (gpu/lanes.h) of the following work: ingestion and measurements on Measure, SPAN and ring
  // writes on Upscale (ring writes signal in order on a single queue), RIFE, DistilDRBA and warp on
  // Interpolate. The backend orders the lanes from the tensors read and written.
  void use_lane(gpu::Lane lane) {
    lane_ = setup_.one_lane ? gpu::Lane::Upscale : lane;
    setup_.backend->use_lane(lane_);
  }
  gpu::Lane lane_ = gpu::Lane::Upscale;
  // Two RGB working frames, in turn: current_ has just been ingested, the other is the previous one (valid if
  // previous_ is set).
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> rgb_;
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> small_;  // at RIFE's size, if smaller
  std::uint32_t current_ = 0;
  struct Previous {
    std::int64_t pts_us = 0;
    SourceId id;
    std::uint32_t epoch = 0;
  };
  std::optional<Previous> previous_;
  // The outputs of the current frame, in order: grid instants, t = 1 for the frame.
  struct Instant {
    float t = 1.0F;
    std::int64_t pts_us = 0;
    std::int64_t gap_us = 0;  // free Fast mode: the planned gap since the previous instant (RingFrame)
  };
  // Free Fast mode: the pts of the last planned instant, written, skipped for being late or held; kNoPts
  // outside the mode, at the start of an epoch.
  std::int64_t planned_pts_ = kNoPts;
  // A pair without a pass: the grids restart from its right source.
  void resync_grids(bool unrun, bool free_mode);
  // The planned gap of each output of the pair (instants_), instants skipped for being late included; `step`:
  // the pair's grid when it is interpolated, nullptr for the source alone. `on`: free Fast mode in the same
  // epoch, otherwise nothing is planned.
  void plan_gaps(const DecodedFrame& frame, const core::CadenceStep* step, std::size_t late, bool on);
  std::array<Instant, core::kMaxInstantsPerPair> instants_{};
  std::uint32_t outputs_ = 1;
  std::uint32_t intermediates_ = 0;  // those that are interpolated
  bool uninterpolated_ = false;      // the current pair, deliberately left without interpolation
  // Deband before SPAN (KernelOps::deband): wanted when the grade runs, with SPAN, DistilDRBA included;
  // deband_op_ falls if the backend does not have it, and the display then keeps its own.
  bool deband_op_ = true;
  bool debanded_ = false;  // the current frame was debanded
  bool wants_deband() const {
    return deband_op_ && setup_.engine != nullptr && setup_.live && setup_.live->deband_source();
  }
  // Debands the frame ingested into rgb if wants_deband(); true if it is.
  std::expected<bool, Refusal> deband_source(const gpu::Tensor& rgb);
  // ingest() of the source into rgb then its deband (fused if the backend can), stabilized if asked
  // (upscale_temporal.cpp; ingest_plain without it); true if debanded.
  std::expected<bool, Refusal> ingest_source(const DecodedFrame& frame, gpu::IngestSpec spec,
                                             const gpu::Tensor& rgb);
  std::expected<bool, Refusal> ingest_plain(const DecodedFrame& frame, gpu::IngestSpec spec,
                                            const gpu::Tensor& rgb);
  TemporalBuffers temporal_;
  // TemporalFix's pass waits for the SPAN reuse decision (temporal_settle): nothing reads the stabilized
  // frame before it. Except DistilDRBA, Smooth and GMFSS, which read frames ahead.
  bool temporal_defers() const {
    return setup_.temporal_fix != nullptr && setup_.engine != nullptr && !drba() && !setup_.drba_by_shot &&
           !setup_.smooth_drawings && setup_.gmfss.use == GmfssUse::Off;
  }
  // The deferred pass of the current frame into rgb_[current_], or, for a held drawing whose SPAN is taken
  // over (skip), the copy of the previous one: its stabilized frame is not shown.
  std::expected<void, Refusal> temporal_settle(const DecodedFrame& frame, bool skip);
  std::expected<void, Refusal> allocate_temporal();
  void log_temporal() const;
  void log_interpolation() const;
  // Per-shot Auto (upscale_shot.cpp): the engine of the arriving frame's shot, changed at a cut only;
  // TemporalFix wanted for this frame; the summary in the final log.
  ShotPlay shot_;
  std::expected<void, Refusal> follow_shot(const DecodedFrame& frame);
  bool temporal_wanted(const DecodedFrame& frame);
  void log_shots() const;
  std::size_t temporal_ahead(std::size_t base) const;  // frames_ahead: base, the chain without stabilization
  std::optional<core::CadenceAccumulator> cadence_;
  core::FreeGrid free_grid_;  // Fast mode: the instants grid instead of cadence_
  core::FreeInputs free_inputs(const DecodedFrame& frame) const;
  MotionEngine engine_kind() const { return drba() ? MotionEngine::DistilDrba : MotionEngine::Rife; }
  Factor cadence_factor_;
  // Buffers passed from one lane to another (RIFE input, intermediate frame): two when the backend has
  // several lanes, one is written while the other is still read; one otherwise.
  std::uint32_t copies_ = 1;
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> rife_ins_;  // 1 × rife_planes × ph × pw
  std::uint32_t rife_pair_ = 0;                                 // that of the current pair
  const gpu::Tensor& rife_in() const { return rife_ins_[rife_pair_]->tensor(); }
  std::unique_ptr<gpu::TensorBuffer> rife_out_;  // 1 × 3 × ph × pw
  // 1 × 3 × h × w: cropped intermediate frame, one per instant in turn (next_middle).
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> middles_;
  std::uint32_t middle_at_ = 0;
  const gpu::Tensor& middle() const { return middles_[middle_at_]->tensor(); }
  void next_middle() { middle_at_ = (middle_at_ + 1) % copies_; }
  // Motion at the middle of the pair (RIFE's motion variant): two, in turn, the previous pair's serving to
  // keep the poses.
  struct MotionBuffers {
    std::unique_ptr<gpu::TensorBuffer> flow;  // 1 × 4 × ph × pw
    std::unique_ptr<gpu::TensorBuffer> mask;  // 1 × 1, same size
  };
  std::array<MotionBuffers, 2> mids_;
  std::uint32_t mid_ = 0;  // that of the current pair
  gpu::Motion mid_motion(std::uint32_t index) const;
  // Scale per pair (upscale_half.cpp, PlaySettings::pair_scale): the second RIFE's buffers, at
  // pair_scale_side of RIFE's size. The downscaled a and b follow the rgb_ buffers by their number
  // (source_serial_), the input follows rife_pair_ like rife_ins_.
  struct HalfRife {
    std::array<std::unique_ptr<gpu::TensorBuffer>, 2> sources;
    std::array<std::uint64_t, 2> serials{};     // the downscaled source in each buffer; 0: none
    std::unique_ptr<gpu::TensorBuffer> smooth;  // smoothed B, downscaled at each pass
    std::array<std::unique_ptr<gpu::TensorBuffer>, 2> ins;
    std::array<std::array<std::uint64_t, 2>, 2> in_images{};
    std::unique_ptr<gpu::TensorBuffer> flow;
    std::unique_ptr<gpu::TensorBuffer> mask;
    bool in_pair = false;  // ins[rife_pair_] holds the current pair
    float in_t = 0.0F;     // at this instant
    RifeEncoded encoded;   // the second RIFE's last pass carried through
    std::uint64_t runs = 0;
  };
  HalfRife half_;
  bool halves() const { return setup_.rife_motion_half != nullptr && by_motion(); }
  std::expected<void, Refusal> allocate_half();
  // GMFSS (upscale_gmfss.cpp): its tensors, one fusion at each instant into middle().
  GmfssBuffers gmfss_;
  bool gmfss_only() const { return setup_.gmfss.use == GmfssUse::Only; }
  // RIFE's inputs and outputs (rife_ins_, rife_out_, flows and masks): GMFSS alone reads none of them.
  bool rife_buffers() const { return interpolates() && !gmfss_only(); }
  std::expected<void, Refusal> allocate_gmfss();
  std::expected<void, Refusal> run_gmfss(float t, const gpu::Tensor& into);
  std::expected<void, Refusal> fuse_gmfss(float t,
                                          const gpu::Tensor& padded);  // the fusion, without cropping
  std::expected<void, Refusal> run_gmfss_pair();   // the "pair" graph, on its lane, in the other set
  std::expected<void, Refusal> run_gmfss_early();  // at arrival: the fusions
  std::expected<void, Refusal> run_gmfss_ahead();  // the next pair ahead, in the other set
  bool gmfss_ahead_expired() const;
  void adopt_gmfss_ahead(const DecodedFrame& frame, bool taken);  // at the arrival of the frame after
  gpu::Motion half_motion() const;
  // The source of buffer index of rgb_ (or smoothed B, smooth) downscaled for the second RIFE.
  std::expected<const gpu::Tensor*, Refusal> half_source(std::uint32_t index, bool smooth);
  // The second RIFE's input at instant t for the current pair, like fill_rife_input.
  std::expected<void, Refusal> fill_half_input(float t);
  // A RIFE motion pass at instant t outside the measured middle: on the second RIFE when half and halves(),
  // otherwise into flow_ and mask_ (full). The returned motion, and the factor that puts its maximum motion
  // in RIFE pixels (flow_max).
  struct StrongRun {
    gpu::Motion motion;
    float scale = 1.0F;
  };
  // half_into: the buffers the second RIFE writes into (half_.flow and half_.mask if null).
  std::expected<StrongRun, Refusal> run_strong(float t, const gpu::Motion& full, bool half,
                                               const gpu::Motion* half_into = nullptr);
  // Motion variant, strong motion: that of an instant other than the middle.
  std::unique_ptr<gpu::TensorBuffer> flow_;
  std::unique_ptr<gpu::TensorBuffer> mask_;
  // Passes at arrival (upscale_early.cpp): the pair's RIFE passes, queued from outputs() into one buffer per
  // output, and not one at each slot returned by the display; only the warps wait for a slot.
  struct EarlyRuns {
    std::array<MotionBuffers, core::kMaxInstantsPerPair> full;  // allocated at the first pair that wants them
    std::array<MotionBuffers, core::kMaxInstantsPerPair> half;
    std::array<std::optional<StrongRun>, core::kMaxInstantsPerPair> runs;  // per output of the pair
    bool ready = false;    // the pair is decided (begin_motion_pair) at its arrival
    bool refused = false;  // an allocation refused: the passes come back to the slot
    std::uint64_t pairs = 0;
    std::uint64_t passes = 0;
  };
  EarlyRuns early_;
  // At the end of outputs(): the pair decided and its passes queued, when it allows it.
  std::expected<void, Refusal> run_early();
  std::expected<void, Refusal> run_early_passes();
  bool early_possible() const;  // what the passes at arrival need, RIFE as well as GMFSS
  // The buffers of the pass of output output (second RIFE if half); nullopt: allocation refused.
  std::optional<gpu::Motion> early_motion(std::uint32_t output, bool half);
  // What the pair decides (direct_run_, single_run_, poses_, strong motion, and the middle pass): at its
  // first intermediate frame, or at its arrival.
  std::expected<void, Refusal> begin_motion_pair(float t);
  // The RIFE pass of instant t itself, once the pair is decided: nullopt without a pass (middle, poses),
  // otherwise whether it goes to the second RIFE (scale per pair).
  std::optional<bool> strong_half(float t) const;
  // The pass of output output: the one queued at arrival, or run_strong now.
  std::expected<StrongRun, Refusal> strong_for(std::uint32_t output, float t, const gpu::Motion& full,
                                               bool half);
  DrbaBuffers drba_;
  // Keep the poses (kernels/spec/poses.h): how much the previous pair moved, and the current pair. Unknown
  // after a cut, a jump, a non-interpolated pair: the warp is then the simple one.
  enum class PairMotion : std::uint8_t { Unknown, Still, Moving };
  PairMotion before_ = PairMotion::Unknown;
  PairMotion now_ = PairMotion::Unknown;
  bool poses_ = false;       // keep the poses for the current pair (setting read at its start)
  bool single_run_ = false;  // the current pair has only one RIFE pass, at the middle
  // Strong motion (upscale_motion.cpp): the previous pair had it, the current pair runs RIFE at every instant
  // without a middle pass (direct_run_), and the measurement of its first instant, launched without waiting,
  // decides the next one. Forgotten at a cut or a jump (forget_motion).
  bool strong_motion_ = false;
  // The maximum motion (RIFE pixels) that decided strong_motion_: middle_reaches (rife_plan.h) derives from
  // it the instants of a strong pair that the middle still serves (PlaySettings::strong_middle).
  float pair_motion_ = 0.0F;
  // Fast mode: the prepared pair is announced with strong motion (strong_motion_ read back before its grid),
  // its gap is planned on the heavy service time (core/free_rate.h).
  bool heavy_pair_ = false;
  bool direct_run_ = false;
  bool flow_max_async_ = true;  // false if the backend has no flow_max_start
  struct PendingMotion {
    std::uint64_t ticket = 0;  // 0: none
    float scale = 1.0F;        // into the maximum motion at the middle
    bool known = false;        // false after a cut or a jump: read back, but ignored
  };
  PendingMotion motion_;
  // The current pair is decided on the previous one's measurement (no host wait); false at the start of a
  // shot, after a cut or a jump: the middle measurement is then awaited.
  bool motion_measured_ = false;
  std::expected<float, Refusal> read_motion(std::uint64_t ticket, const gpu::Motion& middle);
  void forget_motion();
  // The measurement in flight read back (without waiting: a pair has passed), strong_motion_ and
  // motion_measured_ updated.
  std::expected<void, Refusal> settle_motion();
  // With the poses, the first pair of a shot waits for its middle measurement for strong_motion_. True if the
  // result is already available, also for the next pair.
  std::expected<bool, Refusal> measure_first_pair(const gpu::Motion& middle, float t);
  std::uint64_t single_pairs_ = 0;
  std::uint64_t multi_pairs_ = 0;
  std::uint64_t direct_pairs_ = 0;    // of which without a middle pass
  std::uint64_t strong_derived_ = 0;  // instants of strong pairs derived from the middle (strong_middle)
  std::uint64_t rife_runs_ = 0;
  core::MovingTally moving_;  // the moving area of the measured pairs
  // Held drawing (neither cut nor missing measurement); otherwise the pair's moving area enters the total.
  bool held_pair(const PairFacts& facts) {
    if (!facts.scores || pair_cut(facts)) return false;
    if (kernels::is_held(facts.scores->worst_block)) return true;
    moving_.add(facts.scores->moving);
    return false;
  }
  std::uint64_t skipped_ = 0;     // source frames skipped before computation (passed)
  bool fences_mapped_ = false;    // the export's signals written by the GPU (KernelOps::map_fences)
  std::uint64_t late_pairs_ = 0;  // pairs whose instants are skipped to catch up with the clock
  std::uint64_t late_instants_ = 0;
  // Fate::Late (UpscaleSetup::late_fate): true for the current pair; the instants left, and those computed
  // anyway after their instant (target: 0).
  bool late_fate_now_ = false;
  std::uint64_t late_dropped_ = 0;
  std::uint64_t late_computed_ = 0;
  // The pair's intermediate frames already computed, and the rank of the current one: the first prepares the
  // pair (motion), even when leading instants are left for being late.
  std::uint32_t middles_done_ = 0;
  std::uint32_t middle_rank_ = 0;
  bool first_middle() const { return middle_rank_ == 0; }
  // Smooth (upscale_smooth.cpp): a hold of smooth_hold_ sources (rife_plan.h, smooth_hold_u) blended into a
  // motion toward b (smooth_b_). Leading pairs (smooth_first_): the pair goes from the held copy toward b,
  // read ahead (ahead_ for a hold of two sources, smooth_far_ beyond); last pair (smooth_second_): the pair
  // itself, its instants taken at rank smooth_rank_.
  bool smooth_possible() const { return setup_.smooth_drawings && by_motion() && !drba() && interpolates(); }
  std::size_t frames_ahead() const override {
    // drba_by_shot first: drba() would read shot_.drba, which gpu changes while session calls idle().
    return temporal_ahead(setup_.drba_by_shot || drba() ? 1 : smooth_possible() ? kSmoothMaxHold - 1 : 0);
  }
  std::expected<void, Refusal> allocate_smooth();
  // The current hold moves to the next pair, or stops (epoch, cut, grid); before smooth_decide.
  void smooth_advance(const DecodedFrame& frame, PairFacts& facts, bool on_grid);
  std::expected<void, Refusal> smooth_decide(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                             const PairFacts& facts, bool on_grid);
  // The hold lasts more than two sources: b is searched behind the next frame, each frame measured against
  // the current copy; its length (3 to kSmoothMaxHold), or 0: cut, missing frame, longer hold.
  std::expected<std::uint32_t, Refusal> smooth_find_b(const DecodedFrame& frame, const gpu::IngestSpec& spec);
  void smooth_stop();
  // Warp after SPAN: SPAN of b (the frame ahead) into the free buffer, once per blended hold.
  std::expected<void, Refusal> span_smooth_b();
  // The grade before the warp of spanned_'s buf buffer, right after its SPAN: span_graded_ records it. A
  // refusal of the grade stops it for the playback (the display takes over), without stopping the video.
  std::expected<void, Refusal> grade_spanned(std::uint32_t buf, const Previous& source, bool debanded);
  std::array<std::uint32_t, 2> span_graded_{};  // the grade's output (RingFrame::graded), 0: not graded
  // The source shown graded (warps_spanned only); the intermediate frame if both its sources are, a pair
  // straddling a grade change staying on screen. Graded for two outputs (an HDR/SDR switch between them), it
  // is tagged with the second one's.
  std::uint32_t source_graded() const;
  std::uint32_t pair_graded() const;
  // The output of a source frame shown as is.
  Output source_output(std::int64_t pts_us, SourceId id) const;
  const gpu::Tensor& smooth_b_rgb() const {
    return smooth_far_ ? smooth_far_rgb_->tensor() : ahead_.rgb->tensor();
  }
  const gpu::Tensor& smooth_b_rife() const {
    if (smooth_far_) return smooth_far_small_ ? smooth_far_small_->tensor() : smooth_far_rgb_->tensor();
    return ahead_.at_rife ? ahead_.at_rife->tensor() : ahead_.rgb->tensor();
  }
  bool smooth_first_ = false;
  bool smooth_second_ = false;
  std::uint32_t smooth_rank_ = 0;                      // the current pair in the hold: 0 to smooth_hold_ - 1
  std::uint32_t smooth_hold_ = 0;                      // the sources of the blended hold; 0: none
  bool smooth_far_ = false;                            // b in smooth_far_rgb_ (hold of three sources or more)
  std::unique_ptr<gpu::TensorBuffer> smooth_far_rgb_;  // b of a long hold, at the working size
  std::unique_ptr<gpu::TensorBuffer> smooth_far_small_;  // and at RIFE's size, if small_
  Previous smooth_b_;
  bool smooth_far_debanded_ = false;
  SourceId frame_id_;  // the frame at the head (outputs)
  Previous head_;      // the same, with its pts and its epoch (GradedSource of the grade before the warp)
  std::optional<std::pair<SourceId, gpu::PairScores>> ahead_taken_;  // (left, measurements of the next one)
  std::optional<SourceId> span_ahead_;  // SPAN of this frame already done (span_smooth_b), in span_ahead_buf_
  std::uint32_t span_ahead_buf_ = 0;
  bool smooth_spanned_ = false;                                     // span_smooth_b done for the current hold
  std::array<std::uint64_t, kSmoothMaxHold + 1> smoothed_holds_{};  // blended holds, by length
  // The output's instant would be past when a frame submitted now appears. margin_us: the real time one more
  // job would add before the frame (the cost of GMFSS).
  bool instant_late(const DecodedFrame& frame, std::uint32_t output, std::int64_t margin_us = 0) const;
  // Announces the current pair to the count of auto mode or of Fast mode (`free`), with what it is worth if
  // it has only one frame (LonePair). `runs`: interpolation runs on this pair.
  void expect_pair(std::uint32_t id, int written, std::int64_t lead_us, bool free, bool runs);
  std::unique_ptr<gpu::TensorBuffer> output_;  // 1 × 3 × 2h × 2w; absent without SPAN
  // Warp after SPAN (or graded copies): two source frames (span_of_), and the intermediate frame (one per
  // instant in turn, like middles_).
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> spanned_;
  std::array<std::unique_ptr<gpu::TensorBuffer>, 2> middle_outs_;
  const gpu::Tensor& middle_out() const { return middle_outs_[middle_at_]->tensor(); }
  // For the final log: pairs seen, interpolated, cuts, held drawings.
  std::uint64_t pairs_ = 0;
  std::uint64_t interpolated_ = 0;
  std::uint64_t cuts_ = 0;
  std::uint64_t cut_disagreements_ = 0;
  std::uint64_t burst_cuts_ = 0;  // RIFE cuts in bursts discarded, the shots saying "same shot"
  CutBurst cut_burst_;            // the last cut measured in the epoch (rife_plan.h)
  std::uint64_t held_ = 0;
  bool drba_held_ = false;  // the instant in production copies a held side (Output::repeated)
  // The last host waits of a readback, for the final profile: memory stays bounded.
  struct HostWaits {
    static constexpr std::size_t kKept = 4096;
    std::vector<std::int64_t> us;
    std::size_t next = 0;  // slot rewritten when the buffer is full
    void keep(std::int64_t waited_us) {
      if (us.size() < kKept) {
        us.push_back(waited_us);
      } else {
        us[next++ % kKept] = waited_us;
      }
    }
    void log(std::string_view what);  // in the final log (upscale_start.cpp)
  };
  HostWaits scores_waits_;  // readback of the pair measurements (scores_now, scores_take)
  HostWaits motion_waits_;  // readback of the maximum motion at the middle (flow_max_take, flow_max_now)
};

}  // namespace kirari::app::play
