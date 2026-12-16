// L'étage gpu : le contrat est dans upscale_stage.h. Ici, l'arrivée d'une image (ingestion, analyse, grille
// de cadence, mesures et décisions de la paire : outputs) et l'écriture de chacune de ses sorties (produce).
#include "chain/run/upscale_stage.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <format>
#include <utility>

#include "chain/run/rife_plan.h"
#include "core/clock.h"
#include "core/log.h"
#include "core/trace.h"
#include "kernels/spec/detect.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/warp.h"

namespace kirari::app::play {

// --- Arrivée d'une image ---

void UpscaleStage::analyze_source(const DecodedFrame& frame) {
  if (!frame_stats_ || !setup_.live) return;
  gpu::KernelOps& ops = *setup_.backend->kernels();
  // Les analyses finies passent aux scènes, dans l'ordre ; une analyse refusée est jetée et la suivante
  // continue.
  while (!stats_pending_.empty()) {
    auto taken = ops.frame_stats_take(stats_pending_.front().ticket);
    if (!taken) {
      stats_pending_.erase(stats_pending_.begin());
      continue;
    }
    if (!*taken) break;
    useful_area_ = ((*taken)->right - (*taken)->left) * ((*taken)->bottom - (*taken)->top);
    setup_.live->scenes().push(stats_pending_.front().pts_us, **taken, stats_pending_.front().transfer);
    stats_pending_.erase(stats_pending_.begin());
  }
  // Deux relectures attendent encore : la plus ancienne est abandonnée. Son image manque aux scènes ; le
  // limiteur de flashs l'apprend (A42-18), sinon une image claire perdue effacerait deux transitions.
  if (stats_pending_.size() >= gpu::kPendingReadbacks) {
    setup_.live->scenes().missed(stats_pending_.front().pts_us);
    if (stats_dropped_++ == 0)
      log_channel("gpu")->info(
          "analyse des images : une relecture en retard abandonnée (les suivantes ne "
          "sont plus journalisées)");
    stats_pending_.erase(stats_pending_.begin());
  }
  const kernels::FrameTransfer transfer = frame.color.transfer == Transfer::Pq ? kernels::FrameTransfer::Pq
                                          : frame.color.transfer == Transfer::Hlg
                                              ? kernels::FrameTransfer::Hlg
                                              : kernels::FrameTransfer::Sdr;
  auto ticket = ops.frame_stats_start(rgb_[current_]->tensor(), transfer);
  if (!ticket) {
    frame_stats_ = false;
    stats_pending_.clear();
    return;
  }
  stats_pending_.push_back({.ticket = *ticket, .pts_us = frame.pts_us, .transfer = transfer});
}

std::expected<std::optional<core::CadenceStep>, Refusal> UpscaleStage::advance_cadence(
    const DecodedFrame& frame, Factor factor, bool free_mode) {
  std::optional<core::CadenceStep> step;
  if (free_mode) {
    cadence_.reset();
    step = free_grid_.push(core::stamp_of(frame), free_inputs(frame));
  } else if (factor.num > factor.den && valid_factor(factor)) {
    if (!cadence_) {
      auto made = core::CadenceAccumulator::create({.num = factor.num, .den = factor.den});
      if (!made) return std::unexpected(std::move(made.error()));
      cadence_.emplace(*made);
      cadence_factor_ = factor;
    } else if (cadence_factor_ != factor) {
      // Un facteur changé en lecture : la grille garde sa phase (aucun saut de rythme).
      if (auto moved = cadence_->retarget({.num = factor.num, .den = factor.den}); !moved)
        return std::unexpected(std::move(moved.error()));
      cadence_factor_ = factor;
    }
    step = cadence_->push(core::stamp_of(frame));
  } else {
    cadence_.reset();
  }
  if (!free_mode) free_grid_.reset();
  return step;
}

std::expected<void, Refusal> UpscaleStage::ingest_arrival(const DecodedFrame& frame,
                                                          const gpu::IngestSpec& spec) {
  gpu::KernelOps& ops = *setup_.backend->kernels();
  use_lane(gpu::Lane::Measure);  // ingestion, mesures de la paire, suivante en avance
  next_source();
  frame_id_ = frame.id;
  head_ = Previous{.pts_us = frame.pts_us, .id = frame.id, .epoch = frame.epoch};
  rife_in_pair_ = false;  // les images de rife_in() sont celles de la paire d'avant
  half_.in_pair = false;
  if (auto ok = follow_shot(frame); !ok) return std::unexpected(std::move(ok.error()));  // plan par plan
  const bool ingested = looks_ahead() && take_ahead(frame, spec);  // déjà, derrière la précédente
  if (drba()) {
    if (auto ok = drba_arrive(frame, spec); !ok) return std::unexpected(std::move(ok.error()));
  } else if (!ingested) {
    auto debanded = ingest_source(frame, spec, rgb_[current_]->tensor());
    if (!debanded) return std::unexpected(std::move(debanded.error()));
    debanded_ = *debanded;
  }
  // L'analyse lit l'image stabilisée : après la passe différée de TemporalFix (temporal_settle).
  if (!temporal_defers()) analyze_source(frame);
  if (small_[current_] && !ingested && !std::exchange(drba_.small_taken, false)) {  // réduite par Area
    if (auto ok = ops.ingest(frame, gpu::IngestSpec{}, small_[current_]->tensor()); !ok)
      return std::unexpected(std::move(ok.error()));
  }
  return {};
}

std::size_t UpscaleStage::count_late_instants(const DecodedFrame& frame, Factor factor,
                                              const core::CadenceStep& step, bool free_mode,
                                              std::uint32_t& wanted) {
  // En retard sur l'horloge maître (GPU débordé : 4K ×3, scène lourde) : les instants intermédiaires de tête
  // qui seront passés quand ils seront prêts (une période de sortie plus loin, ou après le retard mesuré des
  // images) sont sautés, les suivants faits ; l'image seule s'il n'en reste aucun.
  if (free_mode || setup_.clock == nullptr || !previous_ || previous_->epoch != frame.epoch) return 0;
  const ClockSnapshot now = setup_.clock->snapshot();
  if (!now.valid || now.epoch != frame.epoch || now.rate <= 0.0) return 0;
  // A09-06 : une image sans date (kNoPts) ne se soustrait pas, la différence déborderait.
  const std::int64_t period =
      std::max<std::int64_t>(pts_gap_us(previous_->pts_us, frame.pts_us), 0) * factor.den / factor.num;
  const std::int64_t ready = ready_media_us(now, host_now_us(), period, latency_us());
  std::size_t late = 0;
  std::size_t middles = 0;
  for (const core::OutputInstant& at : step.instants()) {
    if (at.is_source()) continue;
    if (late == middles && at.pts_us && *at.pts_us < ready) ++late;
    ++middles;
  }
  if (late > 0) {
    ++late_pairs_;
    late_instants_ += late;
    if (setup_.live) setup_.live->count_late();
  }
  if (middles > 0 && late == middles) {
    wanted = 1;
    if (gmfss_only() && gmfss_.ahead_adopted) ++gmfss_.ahead_adopted_all_late;
  }
  return late;
}

std::expected<std::int64_t, Refusal> UpscaleStage::measure_pair(const DecodedFrame& frame, PairFacts& facts) {
  if (!facts.same_epoch) forget_motion();  // début ou saut : le mouvement d'avant ne dit plus rien
  // DistilDRBA mesure aussi une paire « source seule » (facteur 1) : sans cela, la paire suivante n'aurait
  // pas les mesures du côté d'avant. SPAN seul et tuiles de SPAN : chaque paire, à N = 1 aussi.
  if (!(facts.factor > 1 || drba() || reuse_.measures_pairs()) || !facts.same_epoch) return 0;
  const auto asked = std::chrono::steady_clock::now();
  auto scores = drba() ? drba_scores(frame) : pair_scores();
  // Les dernières attentes seulement : le journal de fin les résume, la mémoire reste bornée.
  const auto waited =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - asked).count();
  keep_scores_wait(waited);
  if (!scores) return std::unexpected(std::move(scores.error()));
  facts.scores = *scores;
  judge_cuts(frame, facts);
  count_measured(facts);
  mark_pair(frame, facts);
  return waited;
}

void UpscaleStage::fill_instants(const DecodedFrame& frame, const core::CadenceStep* step, bool runs,
                                 std::size_t late) {
  // L'image seule si l'interpolation ne tourne pas ; la grille repart alors d'elle.
  outputs_ = 1;
  intermediates_ = 0;
  middles_done_ = 0;
  middle_rank_ = 0;
  instants_[0] = Instant{.t = 1.0F, .pts_us = frame.pts_us};
  if (!runs || step == nullptr) return;
  outputs_ = 0;
  std::size_t skipped = 0;
  for (const core::OutputInstant& at : step->instants()) {
    // Smooth, première paire : la source tenue elle-même devient un instant du mouvement vers b.
    const bool source = at.is_source() && !smooth_first_;
    if (!source && skipped < late) {  // déjà en retard : sauté
      ++skipped;
      continue;
    }
    double t = static_cast<double>(at.t.num) / static_cast<double>(at.t.den);
    if (smooth_first_ || (smooth_second_ && !source)) t = smooth_hold_u(t, smooth_rank_, smooth_hold_);
    // Le pts de la grille, source comprise (Rapide sur écran fixe : au vsync, FreeGrid B12-04).
    instants_[outputs_++] =
        Instant{.t = source ? 1.0F : static_cast<float>(t), .pts_us = at.pts_us.value_or(frame.pts_us)};
    if (!source) ++intermediates_;
  }
  ++interpolated_;
  if (setup_.live) setup_.live->count_interpolated();
}

std::expected<void, Refusal> UpscaleStage::settle_span(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                       const PairFacts& facts) {
  // Garder les poses : la paire précédente compte si elle précède vraiment celle-ci ; une paire
  // tenue (dessin identique) n'a pas bougé. Le mouvement de cette paire va dans l'autre tampon.
  before_ = facts.same_epoch ? now_ : PairMotion::Unknown;
  const bool held = held_pair(facts);  // la zone qui bouge des autres paires est comptée (P6.6, P6.18)
  now_ = held ? PairMotion::Still : PairMotion::Unknown;
  // Dessin tenu : l'image agrandie de l'ancre sert à celle-ci, sans passe de SPAN. La série se juge contre
  // l'ancre et non paire par paire : un fondu lent ne fige pas l'image (upscale_reuse.h).
  auto reused = reuses_span(frame, facts, held, spec.reduce);
  if (!reused) return std::unexpected(std::move(reused.error()));
  reuse_span_ = *reused;
  pick_span_buffer();
  // TemporalFix différé : un dessin tenu repris ne se montre pas, sa passe est évitée.
  if (temporal_defers()) {
    if (auto ok = temporal_settle(frame, reuse_span_); !ok) return std::unexpected(std::move(ok.error()));
    analyze_source(frame);
  }
  return {};
}

void UpscaleStage::record_pair_flags(const DecodedFrame& frame, const PairFacts& facts, bool free_mode,
                                     bool runs, std::int64_t lead_us) {
  // Après un dessin tenu, b paraît à 1/2 sans passe ni warp (poses_copy) : une seule image écrite.
  copy_pair_ = runs && setup_.skip_held && by_motion() && setup_.live && setup_.live->keep_poses() &&
               before_ == PairMotion::Still && intermediates_ > 0;
  copy_written_ = false;
  b_shown_ = false;
  late_fate_now_ = setup_.late_fate && free_mode && !copy_pair_ && setup_.clock != nullptr;
  // Dessin tenu qui reprend l'agrandissement de la précédente, dont l'image est à l'écran : la source
  // est bit à bit celle qui est affichée, ni écrite ni présentée.
  held_same_ = setup_.skip_held && !runs && outputs_ == 1 && reuse_span_ && shown_source_;
  const int written = copy_pair_ ? 1 : held_same_ ? 0 : static_cast<int>(outputs_);
  // Une seule entrée par paire (P2.10) : une seconde, au même identifiant, masquerait le drapeau heavy.
  if (free_mode && facts.same_epoch) {
    expect_pair(frame.id.value, written, lead_us, true, runs);
    count_free(facts, written, free_grid_.starved());
  }
}

std::expected<std::uint32_t, Refusal> UpscaleStage::finish_pair_setup(const DecodedFrame& frame,
                                                                      const gpu::IngestSpec& spec,
                                                                      const PairFacts& facts, bool free_mode,
                                                                      bool runs, std::int64_t lead_us) {
  record_pair_flags(frame, facts, free_mode, runs, lead_us);
  if (intermediates_ > 0) mid_ ^= 1U;
  if (intermediates_ > 0 && !copy_pair_ && (setup_.rife != nullptr || by_motion())) {
    if (auto ok = prepare_rife_input(); !ok) return std::unexpected(std::move(ok.error()));
  }
  spanned_now_ = false;  // SPAN de cette image : à sa première utilisation (span_current)
  span_body_queued_ = false;
  span_body_enqueued_us_ = 0;
  if (auto ok = before_next(frame, spec, facts); !ok) return std::unexpected(std::move(ok.error()));
  // Avant RIFE et SPAN de cette image : la suivante, si elle attend, ingérée et mesurée. SPAN seul, l'avance
  // ne sert qu'à la mesure : un refus attend l'arrivée de la suivante, qui le redira.
  ahead_.ticket = 0;
  if (auto ok = looks_ahead() ? look_ahead(frame, spec) : std::expected<void, Refusal>{};
      !ok && !reuse_.alone)
    return std::unexpected(std::move(ok.error()));
  return run_early().transform([this] { return outputs_; });  // passes RIFE sans slot (upscale_early.cpp)
}

std::expected<UpscaleStage::GridChoice, Refusal> UpscaleStage::plan_grid(const DecodedFrame& frame) {
  Factor factor = interpolates() ? setup_.rife_factor : Factor{};
  if (interpolates() && setup_.live) factor = setup_.live->factor_now();
  const bool hidden = setup_.live != nullptr && setup_.live->quiet();  // P4.2, ou l'interface d'abord
  if (hidden) factor = Factor{};
  // mode Rapide : pas de facteur, la grille de la paire vient de l'horloge prédite et du temps de service.
  const bool free_mode = interpolates() && setup_.live && setup_.live->free_active() && !hidden;
  // Mouvement fort anticipé : la mesure du milieu de la paire d'avant, relue avant la grille de celle-ci,
  // dit si elle sera lourde (RIFE à chaque instant) ; la grille libre planifie alors son écart en
  // conséquence.
  heavy_pair_ = false;
  if (free_mode && by_motion()) {
    if (auto ok = settle_motion(); !ok) return std::unexpected(std::move(ok.error()));
    heavy_pair_ = strong_motion_;
  }
  auto advanced = advance_cadence(frame, factor, free_mode);
  if (!advanced) return std::unexpected(std::move(advanced.error()));
  GridChoice grid{.free_mode = free_mode, .step = *advanced};
  grid.on_grid = grid.step && grid.step->event == core::GridEvent::Pair && !grid.step->instants().empty() &&
                 !grid.step->instants().front().is_source();
  // ×N demandé, arrondi au-dessus (×1,5 compte pour ×2) ; 1 : pas d'interpolation.
  grid.wanted = grid.on_grid ? static_cast<std::uint32_t>((factor.num + factor.den - 1) / factor.den) : 1;
  if (free_mode) grid.wanted = grid.on_grid ? 2U : 1U;
  if (grid.on_grid) grid.late = count_late_instants(frame, factor, *grid.step, free_mode, grid.wanted);
  return grid;
}

std::expected<std::uint32_t, Refusal> UpscaleStage::outputs(const DecodedFrame& frame) {
  KIRARI_TRACE("upscale.outputs");
  if (frame.width != setup_.source_width || frame.height != setup_.source_height) {
    return refuse(RefusalCode::SourceResized,
                  std::format("{}x{} (la chaîne était en {}x{})", frame.width, frame.height,
                              setup_.source_width, setup_.source_height));
  }
  const gpu::IngestSpec spec{.reduce = setup_.live ? setup_.live->reduction() : gpu::Reduction{}};
  if (auto ok = ingest_arrival(frame, spec); !ok) return std::unexpected(std::move(ok.error()));
  auto planned = plan_grid(frame);
  if (!planned) return std::unexpected(std::move(planned.error()));
  const GridChoice& grid = *planned;
  PairFacts facts{.factor = grid.wanted,
                  .same_epoch = previous_ && previous_->epoch == frame.epoch,
                  .gap_us = previous_ ? pts_gap_us(previous_->pts_us, frame.pts_us) : 0,
                  .useful_area = useful_area_};
  auto lead_us = measure_pair(frame, facts);
  if (!lead_us) return std::unexpected(std::move(lead_us.error()));
  // Smooth : décisions à partir des mesures de la paire (upscale_smooth.cpp).
  smooth_advance(frame, facts, grid.on_grid);
  if (auto ok = smooth_decide(frame, spec, facts, grid.on_grid); !ok)
    return std::unexpected(std::move(ok.error()));
  const bool runs = grid.on_grid && (smooth_first_ || rife_runs(facts));
  // Mode auto : seules les paires qui ont chargé le GPU disent s'il tient ; à ×1 rien ne tourne, le
  // temps seul compte. Coupe de scène ou dessin tenu : aucun verdict, mais le moteur vit.
  if (interpolates() && setup_.live && !facts.same_epoch) setup_.live->auto_settle(host_now_us());
  uninterpolated_ =
      grid.on_grid && !runs && facts.factor > 1 && facts.scores && (pair_cut(facts) || pair_held(facts));
  resync_grids(grid.on_grid && !runs, grid.free_mode);
  const core::CadenceStep* step = grid.step ? &*grid.step : nullptr;
  fill_instants(frame, step, runs, grid.late);
  plan_gaps(frame, runs ? step : nullptr, grid.late, grid.free_mode && facts.same_epoch);
  if (auto ok = settle_span(frame, spec, facts); !ok) return std::unexpected(std::move(ok.error()));
  return finish_pair_setup(frame, spec, facts, grid.free_mode, runs, *lead_us);
}

std::expected<void, Refusal> UpscaleStage::before_next(const DecodedFrame& frame, const gpu::IngestSpec& spec,
                                                       const PairFacts& facts) {
  if (auto ok = span_b_early(); !ok) return ok;
  if (!drba()) return {};
  // Mesurée et sans coupe, la paire laisse a comme image d'avant à la paire suivante.
  drba_.continuous = facts.scores.has_value() && !pair_cut(facts);
  return drba_next(frame, spec, facts.same_epoch);
}

// --- Grille libre et images sautées ---

// Ce que la grille libre sait de l'instant : l'horloge maître prédite à la fin du calcul (retard vidéo mesuré
// compris), l'écart minimal de l'écran et le temps de service mesuré, en temps de contenu.
core::FreeInputs UpscaleStage::free_inputs(const DecodedFrame& frame) const {
  core::FreeInputs inputs;
  const std::int64_t at = host_now_us();
  const auto [plan, gap_real] = setup_.live->free_plan(at, heavy_pair_);
  double rate = 1.0;
  const ClockSnapshot now = setup_.clock != nullptr ? setup_.clock->snapshot() : ClockSnapshot{};
  const bool running = now.valid && now.epoch == frame.epoch && now.rate > 0.0;
  if (running) rate = now.rate;
  const auto media = [rate](std::int64_t real_us) {
    return static_cast<std::int64_t>(std::llround(static_cast<double>(real_us) * rate));
  };
  inputs.min_gap_us = std::max<std::int64_t>(media(gap_real), 1);
  inputs.step_us = media(plan.step_us);
  if (plan.fixed_us) inputs.fixed_us = media(*plan.fixed_us);  // essai --marginal-service
  inputs.max_instants = free_instants_limit(engine_kind());
  inputs.steady = setup_.live->steady_pacing();
  if (running) {
    inputs.ready_us = ready_media_us(now, at, inputs.min_gap_us, latency_us());
    // Écran à fréquence fixe : la grille des vsyncs en temps de contenu, calée sur la dernière phase mesurée.
    if (const auto grid = setup_.live->vsync_grid(at); grid.period_us > 0) {
      inputs.vsync_period_us = media(grid.period_us);
      inputs.vsync_origin_us = now.media_at(grid.anchor_host_us);
    }
  }
  return inputs;
}

bool UpscaleStage::passed(const DecodedFrame& frame, const DecodedFrame& next) {
  if (setup_.clock == nullptr || frame.pts_us == kNoPts || next.pts_us == kNoPts) return false;
  const ClockSnapshot now = setup_.clock->snapshot();
  if (!now.valid || now.epoch != frame.epoch || now.rate <= 0.0) return false;
  // L'image d'après sera passée quand celle-ci serait prête : celle-ci ne paraîtrait jamais.
  if (next.pts_us > ready_media_us(now, host_now_us(), 0, latency_us())) return false;
  // La suite repart de l'image d'après, comme au début d'une époque : ni paire ni grille de cadence ne
  // passent par-dessus l'image sautée. DistilDRBA la garde comme image d'avant (keep_skipped).
  previous_.reset();
  cadence_.reset();
  free_grid_.reset();
  drba_.continuous = false;
  keep_skipped(frame);
  ++skipped_;
  if (setup_.live) setup_.live->count_skipped();
  return true;
}

// --- Écriture des sorties ---

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_source(const DecodedFrame& frame,
                                                                       std::int64_t pts_us,
                                                                       std::uint32_t slot,
                                                                       const gpu::RingWrite& sync) {
  use_lane(gpu::Lane::Upscale);
  std::expected<void, Refusal> ok;
  if (warps_spanned()) {
    ok = span_current().and_then([&] { return write_slot(spanned(current_), slot, sync); });
  } else if (reuse_span_ && output_has_source_) {
    ok = write_slot(output_->tensor(), slot, sync);  // SPAN de la précédente, identique
  } else {
    ok = finish(rgb_[current_]->tensor(), slot, sync);
  }
  if (!ok) return std::unexpected(std::move(ok.error()));
  output_has_source_ = setup_.engine != nullptr;
  shown_source_ = true;
  previous_ = Previous{.pts_us = frame.pts_us, .id = frame.id, .epoch = frame.epoch};
  return source_output(pts_us != kNoPts ? pts_us : frame.pts_us, frame.id);
}

std::expected<void, Refusal> UpscaleStage::interpolate_unspanned(std::uint32_t output, float t) {
  if (!by_motion() && !drba()) return interpolate_image(t);
  if (drba_motion()) return interpolate_drba_motion(output, false, Target{.tensor = &middle()});
  if (drba()) return interpolate_drba(output);
  const gpu::Tensor& now = rgb_[current_]->tensor();
  return interpolate_by_motion(output, rgb_[current_ ^ 1U]->tensor(), smooth_first_ ? smooth_b_rgb() : now,
                               Target{.tensor = &middle()});
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_spanned_middle(const DecodedFrame& frame,
                                                                               std::uint32_t output,
                                                                               std::uint32_t slot,
                                                                               const gpu::RingWrite& sync,
                                                                               Output made) {
  const gpu::RingTarget ring{.slot = &setup_.slots[slot], .sync = sync};
  const Target out = ring_direct_ ? Target{.ring = &ring} : Target{.tensor = &middle_out()};
  if (smooth_first_) {
    if (auto ok = span_smooth_b(); !ok) return std::unexpected(std::move(ok.error()));
  }
  const gpu::Tensor& b_spanned = smooth_first_ ? spanned_[span_ahead_buf_]->tensor() : spanned(current_);
  if (auto ok = drba_motion() ? interpolate_drba_motion(output, true, out)
                              : interpolate_by_motion(output, spanned(current_ ^ 1U), b_spanned, out);
      !ok) {
    return std::unexpected(std::move(ok.error()));
  }
  use_lane(gpu::Lane::Upscale);
  if (out.tensor != nullptr) {
    if (auto ok = write_slot(*out.tensor, slot, sync); !ok) return std::unexpected(std::move(ok.error()));
  }
  if (output + 1 >= outputs_)
    previous_ = Previous{.pts_us = frame.pts_us, .id = frame.id, .epoch = frame.epoch};
  made.repeated = drba_held_;
  made.graded = pair_graded();
  return held_b(made, frame, output);
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce_direct_middle(const DecodedFrame& frame,
                                                                              std::uint32_t output,
                                                                              std::uint32_t slot,
                                                                              const gpu::RingWrite& sync,
                                                                              Output made) {
  const gpu::RingTarget ring{.slot = &setup_.slots[slot], .sync = sync};
  const gpu::Tensor& now = rgb_[current_]->tensor();
  if (auto ok = interpolate_by_motion(output, rgb_[current_ ^ 1U]->tensor(),
                                      smooth_first_ ? smooth_b_rgb() : now, Target{.ring = &ring});
      !ok)
    return std::unexpected(std::move(ok.error()));
  use_lane(gpu::Lane::Upscale);
  output_has_source_ = false;
  if (output + 1 >= outputs_)
    previous_ = Previous{.pts_us = frame.pts_us, .id = frame.id, .epoch = frame.epoch};
  made.repeated = drba_held_;
  return held_b(made, frame, output);
}

std::expected<RingStage::Output, Refusal> UpscaleStage::produce(const DecodedFrame& frame,
                                                                std::uint32_t output, std::uint32_t slot,
                                                                std::uint64_t wait_value,
                                                                std::uint64_t signal_value) {
  KIRARI_TRACE("upscale.produce");
  if (span_body_enqueued_us_ > 0) {
    span_body_headroom_us_ += host_now_us() - std::exchange(span_body_enqueued_us_, 0);
    ++span_body_seen_;
  }
  const Instant& instant = instants_[std::min<std::size_t>(output, instants_.size() - 1)];
  if (late_fate_now_ && instant_late(frame, output)) ++late_computed_;  // entre fate et ici : ne doit pas
  const gpu::RingWrite sync{.wait_value = wait_value, .signal_value = signal_value};
  const bool b_early = copy_pair_ && instant.t < 1.0F;  // b écrite à un instant intermédiaire
  if (instant.t >= 1.0F || b_early) return produce_source(frame, instant.pts_us, slot, sync);
  // Image intermédiaire, entre la précédente et celle-ci (rife_runs demande la précédente).
  if (!previous_) return refuse(RefusalCode::SequenceOrder, "RIFE : pas d'image précédente");
  middle_rank_ = middles_done_++;
  Output made{.pts_us = instant.pts_us,
              .left = previous_->id,
              .right = smooth_first_ ? smooth_b_.id : frame.id,
              .debanded = debanded_};
  drba_held_ = false;
  shown_source_ = false;
  use_lane(gpu::Lane::Interpolate);
  next_middle();  // l'autre tampon : SPAN ou l'écriture du ring lit peut-être encore le précédent
  if (warps_spanned()) return produce_spanned_middle(frame, output, slot, sync, made);
  if (by_motion() && ring_direct_) return produce_direct_middle(frame, output, slot, sync, made);
  if (auto ok = interpolate_unspanned(output, instant.t); !ok) return std::unexpected(std::move(ok.error()));
  use_lane(gpu::Lane::Upscale);
  if (auto ok = finish(middle(), slot, sync); !ok) return std::unexpected(std::move(ok.error()));
  output_has_source_ = false;
  // ×1,5 : l'image n'est pas sur la grille de cette paire, elle sert seulement de suivante.
  if (output + 1 >= outputs_)
    previous_ = Previous{.pts_us = frame.pts_us, .id = frame.id, .epoch = frame.epoch};
  made.repeated = drba_held_;
  return held_b(made, frame, output);
}

}  // namespace kirari::app::play
