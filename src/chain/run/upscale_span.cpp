#include "chain/run/upscale_span.h"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "chain/plan/chain_shape.h"
#include "chain/run/stage_blame.h"
#include "core/clock.h"
#include "core/fnv1a.h"
#include "core/log.h"
#include "core/trace.h"
#include "kernels/ref/deband.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/resample.h"

namespace kirari::app::play {

// --- Startup and buffers ---

SpanStage::SpanStage(StageShared& shared, const SlotWriter& writer, const TemporalIngest& ingest,
                     const SmoothHold& smooth, HostWaits& waits)
    : shared_(shared),
      writer_(writer),
      ingest_(ingest),
      smooth_(smooth),
      waits_(waits),
      grader_(std::exchange(shared.setup.grader, nullptr)) {
  reuse_.check = setup_.span_reuse.check;
  reuse_.tiles.enabled = setup_.span_reuse.tiles;
  reuse_.alone = engines_.span_alone();
  if (setup_.engine == nullptr) return;
  reuse_.tiles.set_grid(setup_.engine->span_tile_grid());
  // What the tiles will do, said at startup: their grid, or why this SPAN does not compute any.
  const kernels::SpanTileGrid& grid = reuse_.tiles.grid();
  if (reuse_.tiles.active())
    log_channel("gpu")->info("tiled SPAN: grid of {} × {} tiles of {} × {} work pixels", grid.cols, grid.rows,
                             grid.tile_w, grid.tile_h);
  else if (!reuse_.tiles.enabled)
    log_channel("gpu")->info("tiled SPAN: off (only an identical frame is taken over, whole)");
  else
    log_channel("gpu")->info(
        "tiled SPAN: this engine only computes the whole frame (only the native SPAN computes them)");
}

std::expected<void, Refusal> SpanStage::allocate() {
  gpu::Backend& backend = *setup_.backend;
  // SPAN's output, or without it the working size (graded copies).
  const int factor = setup_.engine != nullptr ? kSpanFactor : 1;
  const int width = setup_.work_width * factor;
  const int height = setup_.work_height * factor;
  if (engines_.warps_spanned()) {
    for (auto& spanned : spanned_) {
      if (auto ok = alloc_planes(backend, spanned, 3, width, height); !ok) return ok;
    }
    return {};
  }
  return setup_.engine != nullptr ? alloc_planes(backend, output_, 3, width, height)
                                  : std::expected<void, Refusal>{};
}

// --- Moving tiles ---

namespace {

// The frame's tile plan (SpanReuse::tile_plan), given to the engine just before its SPAN, then forgotten.
// False: the frame is computed whole (no plan, or the engine refused it). previous null: the output already
// holds the previous one (output_, in place).
bool send_tiles(SpanReuse& reuse, gpu::Engine& engine, const gpu::Tensor* previous) {
  const TilePlan plan = std::exchange(reuse.tile_plan, TilePlan{});
  if (!plan.tiled) return false;
  if (engine.next_span_tiles(plan.core, plan.shift_x, plan.shift_y, previous)) return true;
  reuse.tiles.refused();
  return false;
}

// The frame's plan cannot be used (its previous output is no longer there): the frame is whole, counted as a
// refusal.
void drop_plan(SpanReuse& reuse) {
  if (std::exchange(reuse.tile_plan, TilePlan{}).tiled) reuse.tiles.refused();
}

// --span-tiles-check: the frame just computed by tiles (tiled) is also computed whole, and the gap between
// the two goes to the tiles summary. A refusal of space or of measurement turns the check off, not playback.
std::expected<void, Refusal> check_tiles(SpanReuse& reuse, gpu::Backend& backend, gpu::Engine& engine,
                                         std::span<const gpu::Tensor> inputs, const gpu::Tensor& tiled) {
  if (!reuse.check || !reuse.tiles.check_due()) return {};
  const auto stop = [&reuse](const Refusal& why) {
    log_channel("gpu")->info("tiled SPAN: check stopped ({})", why.detail);
    reuse.check = false;
  };
  if (!reuse.check_output) {
    auto made = backend.alloc_tensor(tiled.type, tiled.shape);
    if (!made) {
      stop(made.error());
      return {};
    }
    reuse.check_output = std::move(*made);
  }
  std::array outputs{reuse.check_output->tensor()};
  if (auto ok = backend.enqueue(engine, inputs, outputs); !ok) return ok;
  auto scores = backend.kernels()->scores_now(tiled, reuse.check_output->tensor());
  if (!scores) {
    stop(scores.error());
    return {};
  }
  reuse.tiles.checked(scores->worst_block, scores->scene_score * 255.0);
  return {};
}

// What the stage knows about the previous output and SPAN's input, for the moving tiles.
struct TileContext {
  bool before_warp = false;       // SPAN before the warp: the previous output is in the other buffer
  bool previous_spanned = false;  // this buffer really holds the SPAN of the previous source
  bool previous_graded = false;   // and the grade before the warp went over it, in place
  bool ungraded_kept = false;     // its output as SPAN returned it is copied (SpanReuse::ungraded)
  bool output_has_source = false;
  std::uint32_t intermediates = 0;
  bool debanded = false;  // the SPAN input of this frame
  gpu::Reduction reduce;  // and its downscale filter
};

// The recipe of SPAN's input (TileFacts::input_key): FNV-1a of what makes it.
std::uint64_t input_recipe(bool debanded, const gpu::Reduction& reduce) {
  std::uint64_t key = core::kFnv1aBasis;
  const auto mix = [&key](std::uint64_t value) { key = core::fnv1a_step(key, value); };
  mix(debanded ? 1U : 0U);
  mix(static_cast<std::uint64_t>(reduce.kind));
  mix(std::bit_cast<std::uint32_t>(reduce.b));
  mix(std::bit_cast<std::uint32_t>(reduce.c));
  return key;
}

// Moving tiles (upscale_tiles.h): in playback only (the export replays the chain bit for bit), no TemporalFix
// (the pair measurement does not see its output), no Smooth (SPAN done ahead).
bool tiles_fit(const UpscaleSetup& setup) {
  const bool playing = setup.clock != nullptr && !setup.yuv_slots;
  return playing && setup.temporal_fix == nullptr && !setup.smooth_drawings;
}

// SPAN's output is copied before being rewritten by the grade when the next frame can start from the copy.
bool keeps_ungraded(const UpscaleSetup& setup, const SpanReuse& reuse) {
  return setup.engine != nullptr && reuse.tiles.active() && reuse.ungraded_ok && tiles_fit(setup);
}

// Before the warp, the previous output is in the other buffer, if the previous source really had its SPAN and
// the grade did not rewrite it, or it was since its pre-grade copy (keep_ungraded); otherwise in output_, if
// no created frame has overwritten it.
TileStale output_stale(const TileContext& at) {
  if (!at.before_warp)
    return at.output_has_source && at.intermediates == 0 ? TileStale::None : TileStale::Overwritten;
  if (!at.previous_spanned) return TileStale::Overwritten;
  return at.previous_graded && !at.ungraded_kept ? TileStale::Graded : TileStale::None;
}

// The side of a block of the pair measurement, in pixels of SPAN's input: both read the working frames.
constexpr auto kBlockPx = static_cast<float>(kernels::kHeldBlock);

void tile_facts(ReuseFacts& rf, const UpscaleSetup& setup, const TileContext& at, const PairFacts& facts) {
  rf.tiles_stale = tiles_fit(setup) ? output_stale(at) : TileStale::Chain;
  rf.spread_px = at.debanded ? static_cast<int>(std::ceil(kernels::ref::kDebandRadius)) : 0;
  rf.input_key = input_recipe(at.debanded, at.reduce);
  if (facts.scores && facts.scores->blocks_x > 0)
    rf.blocks =
        PairBlocks{.deviation = facts.scores->blocks, .cols = facts.scores->blocks_x, .side_px = kBlockPx};
}

// The previous output as SPAN returned it, from which the frame is computed by tiles: the previous frame's
// buf buffer, or its copy when the grade before the warp rewrote it (rewritten); null without it.
const gpu::Tensor* ungraded_previous(const SpanReuse& reuse, const gpu::Tensor& previous, std::uint32_t buf,
                                     bool rewritten) {
  if (!rewritten) return &previous;
  return reuse.ungraded && reuse.ungraded_of == buf ? &reuse.ungraded->tensor() : nullptr;
}

// Before the in-place grade of the buf buffer, its SPAN output as is is copied into reuse.ungraded: the next
// frame is computed by tiles from it (exact copy, same size). A refusal of space or copy turns the copy off,
// hence the tiles under the grade, not playback.
std::expected<void, Refusal> keep_ungraded(gpu::Backend& backend, const gpu::Tensor& spanned,
                                           std::uint32_t buf, SpanReuse& reuse) {
  KIRARI_TRACE("span.ungraded");
  const auto stop = [&reuse](const Refusal& why) {
    log_channel("gpu")->info(
        "tiled SPAN: copy from before the grade or the plate refused ({}); whole frames under them",
        why.detail);
    reuse.ungraded_ok = false;
  };
  if (!reuse.ungraded) {
    auto tensor = backend.alloc_tensor(spanned.type, spanned.shape);
    if (!tensor) {
      stop(tensor.error());
      return {};
    }
    reuse.ungraded = std::move(*tensor);
  }
  auto copied = backend.kernels()->resample(spanned, kernels::Filter::Area, reuse.ungraded->tensor());
  if (copied) {
    reuse.ungraded_of = buf;
    return {};
  }
  if (copied.error().code != RefusalCode::FormatUnsupported) return copied;
  stop(copied.error());
  return {};
}

// The engine forgets the tile request of a call that did not succeed: it only applies to that call.
void drop_tiles(gpu::Engine& engine) {
  static_cast<void>(engine.next_span_tiles({}, 0, 0, nullptr));
}

// SPAN of a frame that nothing takes over later, into an image alone when the backend can leave the tensor
// out; into both otherwise.
std::expected<void, Refusal> into_image(gpu::Backend& backend, gpu::Engine& engine,
                                        std::span<const gpu::Tensor> inputs, std::span<gpu::Tensor> outputs,
                                        const gpu::RingTarget& target) {
  if (engine.span_tile_grid().usable()) {
    auto only = backend.enqueue_ring(engine, inputs, {}, target);
    // Older modules reject the empty list with InputMismatch, before any queuing.
    if (only || (only.error().code != RefusalCode::FormatUnsupported &&
                 only.error().code != RefusalCode::InputMismatch))
      return only;
  }
  return backend.enqueue_ring(engine, inputs, outputs, target);
}

}  // namespace

// --- Reuse on a held drawing ---

namespace {

// The gap between the anchor and the current frame, and that of each block; nullopt if the backend cannot
// measure it (reuse then falls back to two in a row). waited_us: the host wait of the readback.
std::optional<AnchorGap> measure_anchor(gpu::KernelOps& ops, const gpu::Tensor& anchor,
                                        const gpu::Tensor& now, SpanReuse& reuse, std::int64_t& waited_us) {
  KIRARI_TRACE("span.anchor");
  const auto asked = std::chrono::steady_clock::now();
  auto scores = ops.scores_now(anchor, now);
  waited_us =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - asked).count();
  if (scores) {
    return AnchorGap{.worst_block = scores->worst_block,
                     .blocks = std::move(scores->blocks),
                     .blocks_x = scores->blocks_x,
                     .side_px = kBlockPx};
  }
  log_channel("gpu")->info("SPAN reused: no measurement against the anchor ({}); two in a row at most",
                           scores.error().detail);
  reuse.anchor_measure = false;
  return std::nullopt;
}

// Start of a series: the anchor (the previous frame, as the pair measures it) is copied before its buffer
// receives another frame; the copy follows on the current lane, without waiting. A refusal of space or copy
// turns off the measurement against the anchor (two in a row at most), not playback.
std::expected<void, Refusal> keep_anchor(gpu::Backend& backend, const gpu::Tensor& previous,
                                         SpanReuse& reuse) {
  const auto stop = [&reuse](const Refusal& why) {
    log_channel("gpu")->info("SPAN reused: anchor refused ({}); two in a row at most", why.detail);
    reuse.anchor_measure = false;
  };
  if (!reuse.anchor) {
    auto tensor = backend.alloc_tensor(previous.type, previous.shape);
    if (!tensor) {
      stop(tensor.error());
      return {};
    }
    reuse.anchor = std::move(*tensor);
  }
  auto copied = backend.kernels()->resample(previous, kernels::Filter::Area, reuse.anchor->tensor());
  if (copied) {
    reuse.anchor_kept();
    return {};
  }
  if (copied.error().code != RefusalCode::FormatUnsupported) return copied;
  stop(copied.error());
  return {};
}

// Does the pair (previous, frame) let the frame take over the previous output? Only an identical input
// (SpanReuse::kThreshold); without a pair measurement, the anchor decides.
bool pair_takes_over(const PairFacts& facts, bool held) {
  return !facts.scores || (held && SpanReuse::pair_identical(facts.scores->worst_block));
}

}  // namespace

bool SpanStage::graded_otherwise(std::uint32_t buf) const {
  return grader_ && graded_[buf] != 0 && graded_at_[buf] != grader_->revision();
}

std::expected<bool, Refusal> SpanStage::reuses(const DecodedFrame& frame, const PairFacts& facts,
                                               const PairState& pair) {
  if (setup_.engine == nullptr) return false;
  // Smooth, warp after SPAN: each copy of the hold takes over a's SPAN, whatever its length; none is shown as
  // is, and the other buffer holds b's (smooth_right).
  if (smooth_.leading() && engines_.warps_spanned()) {
    reuse_.force();
    return true;
  }
  const bool pair_measured = facts.scores.has_value();
  const std::uint32_t before = span_of_[frames_.current() ^ 1U];
  ReuseFacts rf{.same_epoch = facts.same_epoch,
                .corrupt = frame.corrupt,
                .has_output = !graded_otherwise(before) && (engines_.warps_spanned() || output_has_source_ ||
                                                            (setup_.skip_held && pair.shown_source)),
                .pair_held = pair_takes_over(facts, pair.held)};
  tile_facts(rf, setup_,
             TileContext{.before_warp = engines_.warps_spanned(),
                         .previous_spanned = reuse_.spanned_is(frames_.previous),
                         .previous_graded = graded_[before] != 0,
                         .ungraded_kept = reuse_.ungraded_of == before,
                         .output_has_source = output_has_source_,
                         .intermediates = pair.intermediates,
                         .debanded = frames_.head.debanded,
                         .reduce = pair.reduce},
             facts);
  const bool candidate = rf.same_epoch && !rf.corrupt && rf.has_output && rf.pair_held;
  if (pair_measured && rf.same_epoch) reuse_.note_pair(facts.scores->worst_block);
  const int in_row = reuse_.in_row();
  // The frames of the pair measurement.
  const gpu::Tensor& previous = ingest_.decision_source(frames_.before().rgb->tensor());
  // The anchor is the previous frame at the start of a series, its copy afterwards, if it belongs to this
  // series (a series imposed by Smooth copies none). Without a pair measurement (SPAN alone), it is measured
  // from the first frame.
  const bool anchored = in_row == 0 || reuse_.anchor_ready();
  if (candidate && reuse_.anchor_measure && reuse_.wants_anchor(pair_measured) && anchored) {
    std::int64_t waited = 0;
    rf.anchor = measure_anchor(*setup_.backend->kernels(), in_row == 0 ? previous : reuse_.anchor->tensor(),
                               ingest_.decision_source(frames_.now().rgb->tensor()), reuse_, waited);
    waits_.keep(waited);
  }
  // Without any measurement (SPAN alone, measurement refused): nothing says the frame is held.
  if (!pair_measured && !rf.anchor) rf.pair_held = false;
  const bool whole = reuse_.decide(rf) == ReuseKind::Whole;  // Tiles: SPAN, plan in reuse_.tile_plan
  if (whole && in_row == 0 && reuse_.anchor_measure) {
    if (auto ok = keep_anchor(*setup_.backend, previous, reuse_); !ok)
      return std::unexpected(std::move(ok.error()));
  }
  return whole;
}

// --- SPAN of the frame and grade before the warp ---

std::expected<bool, Refusal> SpanStage::settle(const DecodedFrame& frame, const PairFacts& facts,
                                               const PairState& pair) {
  auto reused = reuses(frame, facts, pair);
  if (!reused) return reused;
  reused_ = *reused;
  // The buffer is chosen now, before the pair's first warp asks for it. Chosen at the first SPAN, it would
  // stay the one from two frames ago, which after a held drawing is a's: the first instant of the pair would
  // blend a with itself, warped by the pair's motion (doubled outlines, RIFE's mask as a pattern).
  const std::uint32_t before = span_of_[frames_.current() ^ 1U];
  span_of_[frames_.current()] = reused_ ? before : before ^ 1U;
  done_ = false;
  source_written_ = false;
  body_queued_ = false;
  fed_ = false;
  body_enqueued_us_ = 0;
  return reused_;
}

bool SpanStage::may_lead() const {
  return !reused_ && !reuse_.check && setup_.engine != nullptr && engines_.warps_spanned() &&
         !setup_.drba_by_shot && setup_.gmfss.use == GmfssUse::Off && !setup_.smooth_drawings;
}

// In playback, b's SPAN starts at the arrival of the pair, after b's TemporalFix pass (deferred or done at
// the previous pair) and before what the next frame queues on the upscale lane (LookAhead or DistilDRBA: c's
// encoder and, under DistilDRBA, its window). Same queue, same activation zone as TemporalFix: order is
// enough, without a separate zone. The outputs do not change: SPAN reads the current frame and writes its
// spanned_ buffer, which nothing else touches before its first use.
std::expected<void, Refusal> SpanStage::early(bool b_written) {
  if (!setup_.span_early || !b_written || !may_lead()) return {};
  KIRARI_TRACE("span.B.early");
  const std::int64_t started = host_now_us();
  const gpu::Lane back = lane_.now();
  lane_.use(gpu::Lane::Upscale);
  auto ok = body(true);
  lane_.use(back);
  if (ok) {
    body_queued_ = true;
    body_enqueued_us_ = started;
    ++bodies_ahead_;
  }
  return ok;
}

std::expected<bool, Refusal> SpanStage::feed(std::span<const gpu::Tensor> inputs,
                                             std::span<gpu::Tensor> results) {
  if (!grader_ || setup_.yuv_slots || keeps_ungraded(setup_, reuse_)) return false;
  const gpu::Shape& shape = results[0].shape;
  const auto span = [&](const gpu::RingTarget& input) {
    return blame_stage(into_image(*setup_.backend, *setup_.engine, inputs, results, input), kSpanRefusalKey);
  };
  return grader_->feed(static_cast<int>(shape.dims[3]), static_cast<int>(shape.dims[2]), span);
}

std::expected<void, Refusal> SpanStage::body(bool ahead) {
  const std::array inputs{frames_.now().rgb->tensor()};
  std::array results{spanned(frames_.current())};
  const std::uint32_t before = span_of_[frames_.current() ^ 1U];
  if (reuse_.ungraded_of == span_of_[frames_.current()])
    reuse_.ungraded_of.reset();  // this buffer is about to change
  const gpu::Tensor* previous =
      ungraded_previous(reuse_, spanned(frames_.current() ^ 1U), before, graded_[before] != 0);
  if (previous == nullptr) drop_plan(reuse_);
  const bool tiled = previous != nullptr && send_tiles(reuse_, *setup_.engine, previous);
  // The grade is asked for behind the next frame's ingestion and the pair's motion: with its input written
  // there, the card had nothing to compute while the host handed the grade over.
  if (ahead && !tiled) {
    auto fed = feed(inputs, results);
    if (!fed) return std::unexpected(std::move(fed.error()));
    fed_ = *fed;
  }
  auto ok = fed_ ? std::expected<void, Refusal>{}
                 : blame_stage(setup_.backend->enqueue(*setup_.engine, inputs, results), kSpanRefusalKey);
  if (!ok && tiled) drop_tiles(*setup_.engine);
  if (ok && tiled) ok = check_tiles(reuse_, *setup_.backend, *setup_.engine, inputs, results[0]);
  reuse_.spanned = ok ? std::optional(frames_.head.id) : std::nullopt;
  return ok;
}

std::expected<void, Refusal> SpanStage::current() {
  KIRARI_TRACE("span");
  if (done_ || !engines_.warps_spanned()) return {};
  done_ = true;
  // The buffer is chosen at the arrival of the frame: the previous frame's for a held drawing, otherwise the
  // other one, because the previous frame's stays the a edge of the pair's warps.
  if (reused_) {
    reuse_.spanned = frames_.head.id;  // the anchor's buffer holds this frame's output
    return {};
  }
  // Smooth: this frame's SPAN was done ahead, in this same buffer (smooth_right).
  if (std::exchange(ahead_, std::nullopt) == frames_.head.id && ahead_buf_ == span_of_[frames_.current()])
    return {};
  // On SPAN's lane, in the middle of the pair's work: the caller's lane resumes afterwards.
  const gpu::Lane back = lane_.now();
  lane_.use(gpu::Lane::Upscale);
  if (setup_.engine == nullptr) {  // graded copies (ShotEngines): the source copied, then graded
    auto ok = upscale(frames_.now().rgb->tensor(), span_of_[frames_.current()]);
    if (ok) ok = grade(span_of_[frames_.current()], frames_.head, frames_.head.debanded);
    lane_.use(back);
    return ok;
  }
  // b's SPAN queued at arrival: called by a warp, the grade starts on the interpolation lane, where it only
  // waits for SPAN (through an event) and not for the TemporalFix window of the next frame, queued behind
  // SPAN on the upscale lane. Never on the measurement lane, which it would hold back. A single lane: the
  // same queue.
  if (body_queued_ && setup_.span_early && back == gpu::Lane::Interpolate) lane_.use(back);
  const std::uint32_t buf = span_of_[frames_.current()];
  auto ok = body_queued_ ? std::expected<void, Refusal>{} : body(false);
  if (ok) ok = grade(buf, frames_.head, frames_.head.debanded);
  // The grade turned off since, or refused: the frame was only in its input.
  if (ok && fed_ && graded_[buf] == 0) ok = upscale(frames_.now().rgb->tensor(), buf);
  lane_.use(back);
  return ok;
}

std::expected<void, Refusal> SpanStage::smooth_right() {
  if (!smooth_.leading() || !engines_.warps_spanned() || ahead_) return {};  // once per blended hold
  // The buffer the copies do not take (they take over a's): the one where b's SPAN would go anyway.
  ahead_buf_ = span_of_[frames_.current() ^ 1U] ^ 1U;
  ahead_ = smooth_.right_at().id;
  const gpu::Lane back = lane_.now();
  lane_.use(gpu::Lane::Upscale);
  auto ok = upscale(smooth_.right().rgb->tensor(), ahead_buf_);
  if (ok) ok = grade(ahead_buf_, smooth_.right_at(), smooth_.right_debanded());
  lane_.use(back);
  return ok;
}

std::expected<void, Refusal> SpanStage::upscale(const gpu::Tensor& rgb, std::uint32_t buf) {
  if (setup_.engine == nullptr)
    return setup_.backend->kernels()->resample(rgb, kernels::Filter::Area, spanned_[buf]->tensor());
  const std::array inputs{rgb};
  std::array results{spanned_[buf]->tensor()};
  return blame_stage(setup_.backend->enqueue(*setup_.engine, inputs, results), kSpanRefusalKey);
}

std::expected<void, Refusal> SpanStage::pair() {
  if (auto ok = current(); !ok || !engines_.warps_spanned()) return ok;
  const std::uint32_t a = span_of_[frames_.current() ^ 1U];
  const std::uint32_t wanted = graded_[right_buf()];
  if (graded_[a] == wanted) return {};
  KIRARI_TRACE("span.a.again");
  const gpu::Lane back = lane_.now();
  lane_.use(gpu::Lane::Upscale);
  const Upscaled source = upscaled_[a];
  std::expected<void, Refusal> ok;
  if (graded_[a] != 0) {
    ok = upscale(frames_.before().rgb->tensor(), a);  // the grade was done in place
    graded_[a] = 0;
  }
  if (ok && wanted != 0) ok = grade(a, source.at, source.debanded);
  lane_.use(back);
  return ok;
}

std::expected<void, Refusal> SpanStage::grade(std::uint32_t buf, const SourceAt& at, bool debanded) {
  graded_[buf] = 0;
  upscaled_[buf] = {.at = at, .debanded = debanded};
  if (reuse_.ungraded_of == buf) reuse_.ungraded_of.reset();
  if (!grader_ || setup_.yuv_slots) return {};
  KIRARI_TRACE("grade before the warp");
  // The pre-grade copy, if the tiles can be used and the grade wrote the previous frame: a grader that does
  // not grade (setting, display) costs no copy.
  if (graded_[buf ^ 1U] != 0 && keeps_ungraded(setup_, reuse_)) {
    if (auto ok = keep_ungraded(*setup_.backend, spanned_[buf]->tensor(), buf, reuse_); !ok) return ok;
  }
  const GradedSource source{.epoch = at.epoch, .pts_us = at.pts_us};
  graded_at_[buf] = grader_->revision();  // before the settings are read: a change in between is then seen
  auto graded = grader_->grade(*setup_.backend->kernels(), spanned_[buf]->tensor(), debanded, source);
  if (!graded) {
    log_channel("gpu")->warn("grade before the warp: {} {}; the screen takes the grade back",
                             name(graded.error().code), graded.error().detail);
    grader_.reset();
    return {};
  }
  graded_[buf] = *graded;
  return {};
}

std::uint32_t SpanStage::source_graded() const {
  return engines_.warps_spanned() ? graded_[span_of_[frames_.current()]] : 0;
}

std::uint32_t SpanStage::before_graded() const {
  return engines_.warps_spanned() ? graded_[span_of_[frames_.current() ^ 1U]] : 0;
}

std::uint32_t SpanStage::pair_graded() const {
  return graded_[span_of_[frames_.current() ^ 1U]] != 0 ? graded_[right_buf()] : 0;
}

// --- Writing the slot ---

std::expected<void, Refusal> SpanStage::write_source(std::uint32_t slot, const gpu::RingWrite& sync) {
  std::expected<void, Refusal> ok;
  if (engines_.warps_spanned()) {
    ok = current().and_then([&] { return writer_.write(spanned(frames_.current()), slot, sync); });
  } else if (output_has_source_ && (reused_ || source_written_)) {
    ok = writer_.write(output_->tensor(), slot, sync);  // SPAN of the previous frame, identical, or its own
  } else {
    ok = finish(frames_.now().rgb->tensor(), true, slot, sync);
  }
  if (ok) output_has_source_ = source_written_ = setup_.engine != nullptr;
  return ok;
}

std::expected<void, Refusal> SpanStage::write_before(std::uint32_t slot, const gpu::RingWrite& sync) {
  // Its SPAN was done by its own pair, for the warps of this one.
  if (engines_.warps_spanned()) return writer_.write(spanned(frames_.current() ^ 1U), slot, sync);
  if (setup_.engine != nullptr && before_ready()) return writer_.write(output_->tensor(), slot, sync);
  drop_plan(reuse_);  // output_ is about to change
  return write_created(frames_.before().rgb->tensor(), slot, sync);
}

std::expected<void, Refusal> SpanStage::write_created(const gpu::Tensor& rgb, std::uint32_t slot,
                                                      const gpu::RingWrite& sync) {
  if (engines_.warps_spanned()) return writer_.write(rgb, slot, sync);  // already at the output size
  auto ok = finish(rgb, false, slot, sync);
  output_has_source_ = false;
  return ok;
}

std::expected<void, Refusal> SpanStage::finish(const gpu::Tensor& rgb, bool source, std::uint32_t slot,
                                               const gpu::RingWrite& sync) {
  if (setup_.engine == nullptr) return writer_.write(rgb, slot, sync);
  const std::array inputs{rgb};
  std::array outputs{output_->tensor()};
  // Moving tiles: only the frame's source (output_ holds the previous one), through enqueue (the tail only
  // writes the computed tiles: the slot then receives the whole output_).
  if (source && send_tiles(reuse_, *setup_.engine, nullptr)) {
    // Without YUV export: the tail writes its tiles into the slot too, the backend copies the rest there; no
    // more whole 4K copy afterwards (10 to 15% of the GPU in SPAN playback by tiles).
    const bool ring = writer_.ring_targets();
    const gpu::RingTarget target = writer_.target(slot, sync);
    auto ok = ring ? setup_.backend->enqueue_ring(*setup_.engine, inputs, outputs, target)
                   : setup_.backend->enqueue(*setup_.engine, inputs, outputs);
    if (!ok) drop_tiles(*setup_.engine);
    if (ok) ok = check_tiles(reuse_, *setup_.backend, *setup_.engine, inputs, outputs[0]);
    if (!ok) return blame_stage(std::move(ok), kSpanRefusalKey);
    if (ring) return {};
    return writer_.write(output_->tensor(), slot, sync);
  }
  // Without YUV export: SPAN and the slot write in one call, which the backend can fuse. Only source frames
  // keep a tensor cache to reuse.
  if (!writer_.yuv()) {
    const gpu::RingTarget target = writer_.target(slot, sync);
    return blame_stage(!source && writer_.ring_targets()
                           ? into_image(*setup_.backend, *setup_.engine, inputs, outputs, target)
                           : setup_.backend->enqueue_ring(*setup_.engine, inputs, outputs, target),
                       kSpanRefusalKey);
  }
  if (auto ok = setup_.backend->enqueue(*setup_.engine, inputs, outputs); !ok)
    return blame_stage(std::move(ok), kSpanRefusalKey);
  return writer_.write(output_->tensor(), slot, sync);
}

void SpanStage::submitting() {
  if (body_enqueued_us_ <= 0) return;
  body_headroom_us_ += host_now_us() - std::exchange(body_enqueued_us_, 0);
  ++bodies_seen_;
}

// --- Summary in the log ---

void SpanStage::log() const {
  if (const std::string reuse = reuse_.summary(); !reuse.empty()) log_channel("gpu")->info("{}", reuse);
  if (const std::string tiles = reuse_.tiles.summary(); !tiles.empty()) log_channel("gpu")->info("{}", tiles);
}

void SpanStage::log_early() const {
  if (!setup_.span_early) return;
  log_channel("gpu")->info(
      "SPAN B: {} launched on the pair's arrival, {} reached a write submission, "
      "{:.1f} ms of host lead accumulated up to that submission",
      bodies_ahead_, bodies_seen_, static_cast<double>(body_headroom_us_) / 1000.0);
}

}  // namespace kirari::app::play
