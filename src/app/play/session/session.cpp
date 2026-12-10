// La session de lecture : commandes, seek, choix de l'image et tour de présentation ; le contrat est dans
// session.h. La période de l'écran est dans session_display.cpp, l'OSD dans session_osd.cpp, la reprise,
// l'image par image et la fin dans session_steps.cpp, la place des sous-titres dans session_subtitles.cpp.
#include "app/play/session/session.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <type_traits>
#include <utility>
#include <variant>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/visible_error.h"
#include "core/frame.h"
#include "core/pacing.h"
#include "core/vrr_floor.h"

namespace kirari::app::play {
namespace {

// Un seek dont une boîte a refusé un message est rejoué après ce délai.
constexpr std::int64_t kSeekRetryUs = 50'000;
// Un seek que la source a refusé sans retrouver de position (partage muet, MED-06) : rejoué après ce délai,
// doublé à chaque échec jusqu'à kSeekLostMaxUs, tant que l'époque n'a pas d'image (A13-08).
constexpr std::int64_t kSeekLostRetryUs = 2'000'000;
constexpr std::int64_t kSeekLostMaxUs = 16'000'000;
constexpr std::size_t kMaxRefusals = 3;
// L'OSD se recompose quatre fois par seconde, pas à chaque vsync.
constexpr std::int64_t kOsdPeriodUs = 250'000;
// À l'amorce, la première image attend ses sous-titres au plus ce temps.
constexpr std::int64_t kPrerollSubtitleWaitUs = 100'000;

template <class... F>
struct Overloaded : F... {
  using F::operator()...;
};

}  // namespace

// --- Construction, commandes et réglages ---

Session::Session(SessionConfig config, Stages& stages, Screen& screen, const MasterClock& clock)
    : config_(std::move(config)),
      stages_(stages),
      screen_(screen),
      clock_(clock),
      show_stats_(config_.stats) {
  plan_ = EditionPlan(config_.parts);
  late_.reserve(kMaxRingSlots);
  unwritten_.reserve(kMaxRingSlots);
  unmeasured_.reserve(kMaxRingSlots);
}

void Session::begin(std::int64_t /*host_now*/) {
  if (config_.start_us > 0) seek_to(config_.start_us, true);
}

void Session::handle(MainInbox::Message&& message) {
  std::visit(Overloaded{[this](RingFrame& frame) { on_frame(frame); },
                        [this](subs::SubtitleFrame& frame) { on_subtitles(std::move(frame)); },
                        [this](const StreamEnded& end) { on_stream_ended(end); },
                        [this](const StageRefusal& refusal) { on_refusal(refusal); }},
             message);
}

void Session::command(const Command& command) {
  std::visit(
      Overloaded{[this](const cmd::Play&) { resume(); },
                 [this](const cmd::Pause&) {
                   if (paused_) return;
                   paused_ = true;
                   stats_.hold(true);
                   send_pause();
                 },
                 [this](const cmd::TogglePause&) {
                   if (paused_) {
                     this->command(cmd::Play{});
                   } else {
                     this->command(cmd::Pause{});
                   }
                 },
                 [this](const cmd::Seek& seek) { seek_to(seek.target_us, seek.exact); },
                 [this](const cmd::SeekRelative& seek) {
                   std::int64_t base = 0;
                   if (pending_seek_us_) {
                     base = *pending_seek_us_;
                   } else if (current_ && current_->pts_us != kNoPts) {
                     base = current_->pts_us;
                   }
                   seek_to(base + seek.delta_us, seek.exact);
                 },
                 [this](const cmd::StepFrame& step) { step_frame(step.direction); },
                 [this](const cmd::Quit&) {
                   finished_ = true;
                   quit_ = true;
                 },
                 [this](const cmd::SetVolume& volume) {
                   if (!stages_.audio(volume)) {
                     on_refusal({.stage = "main",
                                 .refusal = {RefusalCode::PacketBacklog, "volume : boîte audio pleine"}});
                   }
                 },
                 [this](const cmd::SetAudioDelay& delay) {
                   if (!stages_.audio(delay)) {
                     on_refusal(
                         {.stage = "main",
                          .refusal = {RefusalCode::PacketBacklog, "délai audio : boîte audio pleine"}});
                   }
                 },
                 [this](const cmd::SubtitleSeek& line) {
                   const auto target = subtitle_line(line.direction);
                   if (!target) return;
                   // Les voisines d'avant le saut ne valent plus : un second appui attend l'image suivante.
                   previous_line_us_.reset();
                   next_line_us_.reset();
                   seek_to(*target, true);
                 },
                 [this](const cmd::ToggleOsd&) {
                   show_stats_.all = !show_stats_.all;
                   osd_at_us_.reset();  // relu au tour suivant
                 },
                 [](const auto&) {}},  // le reste ne concerne pas la tranche verticale
      command);
}

void Session::set_subtitle_delay(std::int64_t delay_us) {
  if (delay_us == config_.subtitle_delay_us) return;
  config_.subtitle_delay_us = delay_us;
  if (current_) request_subtitles(*current_);  // comme la taille : l'image à l'écran redemande les siens
}

void Session::set_subtitle_scale(float scale) {
  if (scale == config_.subtitle_scale) return;
  config_.subtitle_scale = scale;
  // Les réponses gardées sont à l'ancienne taille : l'image à l'écran redemande les siennes (en
  // pause aussi), les suivantes arrivent à la nouvelle.
  if (current_) request_subtitles(*current_);
}

void Session::set_stats(const StatsSettings& stats) {
  if (stats.pairs != show_stats_.pairs) present_requested_ = true;  // la teinte paraît ou part, même en pause
  show_stats_ = stats;
  osd_at_us_.reset();
}

void Session::set_tracks(std::vector<std::string> tracks) {
  config_.tracks = std::move(tracks);
  osd_at_us_.reset();
}

void Session::set_header(std::vector<std::string> header) {
  config_.header = std::move(header);
  osd_at_us_.reset();
}

void Session::set_output(std::string output) {
  config_.output = std::move(output);
  osd_at_us_.reset();
}

void Session::set_subtitles(bool on) {
  config_.subtitles = on;
  if (on) return;
  subtitles_.clear();
  previous_line_us_.reset();
  next_line_us_.reset();
}

void Session::toggle_fullscreen() {
  screen_.set_fullscreen(!screen_.fullscreen());
}

// --- Seek et messages des étages ---

void Session::seek_to(std::int64_t target_us, bool exact) {
  target_us = std::max<std::int64_t>(target_us, 0);
  if (config_.duration_us > 0) target_us = std::min(target_us, config_.duration_us);
  if (!plan_jump_) {
    // A14-03 : hors des parties de l'édition, le début de la suivante ; après la dernière, la fin.
    const std::optional<std::int64_t> planned = plan_.seek(target_us);
    if (!planned) {
      finished_ = true;
      return;
    }
    target_us = *planned;
  }
  const bool retrying = retry_seek_.has_value();
  retry_seek_.reset();
  clock_stalled_since_us_.reset();
  // Un pas garde sa marque jusqu'à sa première image (A13-05) ; tout autre seek l'oublie.
  last_step_.reset();
  stepped_in_queue_ = false;
  if (seek_lost_at_us_) {
    seek_lost_at_us_.reset();
  } else {
    seek_lost_wait_us_ = kSeekLostRetryUs;
  }
  send_pause();
  screen_.new_scene();
  ++epoch_;
  target_host_us_ = 0;  // B13-05 : la première image de l'époque n'a pas de date visée
  phase_trim_.reset();  // B13-06 : l'horloge repart à une phase quelconque de la grille des vblanks
  read_lost_.reset();   // un seek relit le fichier (la source repart, media/source.h)
  start_pts_.reset();
  // Le Seek part même si une boîte a refusé son Flush : la source qui a reçu le sien attend ce
  // Seek pour reprendre (media/source.h). La diffusion se rejoue ensuite, à une époque neuve,
  // tant qu'une boîte a refusé quelque chose.
  const bool flushed = stages_.flush(epoch_);
  const bool sought = stages_.seek(cmd::Seek{.target_us = target_us, .exact = exact});
  if (!flushed || !sought) {
    retry_seek_ = SeekRetry{.target_us = target_us, .exact = exact, .at_us = last_tick_us_ + kSeekRetryUs};
    if (!retrying) {
      on_refusal({.stage = "main",
                  .refusal = {RefusalCode::SeekFailed,
                              std::format("seek vers {} : boîte pleine", format_position(target_us))}});
    }
  }
  for (const RingFrame& frame : queue_.take_stale(epoch_)) {
    retire(frame);
    ++stats_.stale;
  }
  // Rendues, leurs slots repartent : leur écriture ne se mesure plus.
  std::erase_if(unmeasured_, [this](const RingFrame& frame) { return frame.epoch < epoch_; });
  stats_.restart_pacing();
  subtitles_.clear();
  subtitle_requests_ = 0;
  subtitle_waiting_.reset();
  subtitle_pts_.reset();
  held_subtitle_pts_.reset();
  subtitle_changes_.clear();
  prerolling_ = true;
  preroll_since_us_.reset();
  stream_ended_ = false;
  pending_seek_us_ = target_us;
}

void Session::on_frame(const RingFrame& frame) {
  if (frame.epoch < epoch_) {  // d'avant un seek : jamais montrée
    retire(frame);
    ++stats_.stale;
    return;
  }
  // Une image reçue tient son slot jusqu'à être écrite : jamais plus de kMaxRingSlots en attente.
  if (config_.latency != nullptr && frame.submitted_us > 0 && unmeasured_.size() < kMaxRingSlots)
    unmeasured_.push_back(frame);
  seek_lost_at_us_.reset();  // la source a retrouvé une position : rien à rejouer
  screen_.watch(frame);
  queue_.push(frame);
  newest_ = frame;
  request_subtitles(frame);
}

void Session::on_subtitles(subs::SubtitleFrame&& frame) {
  if (frame.epoch != epoch_) return;  // demande d'avant un seek : l'atlas rentre chez subs
  if (subtitle_requests_ > 0) --subtitle_requests_;
  if (subtitle_waiting_) {
    const RingFrame waiting = *subtitle_waiting_;
    subtitle_waiting_.reset();
    request_subtitles(waiting);
  }
  if (!config_.subtitles) return;  // désactivés depuis la demande
  previous_line_us_ = frame.previous_line_us;
  next_line_us_ = frame.next_line_us;
  note_subtitle_change(frame.next_change_us);
  subtitles_.push(std::move(frame), current_ ? current_->pts_us : kNoPts);
}

void Session::on_refusal(const StageRefusal& refusal) {
  refusals_.push_back(
      std::format("{} : {} {}", refusal.stage, name(refusal.refusal.code), refusal.refusal.detail));
  if (refusals_.size() > kMaxRefusals) refusals_.erase(refusals_.begin());
  osd_at_us_.reset();  // le refus paraît au tour suivant
  if (refusal.refusal.code == RefusalCode::SourceResized) resized_ = true;
  if (refusal.fatal && !resized_ && !failure_)
    failure_ = Refusal{.code = refusal.refusal.code,
                       .detail = std::format("{} : {}", refusal.stage, refusal.refusal.detail),
                       .key = refusal.refusal.key};  // B31-02 : la clé dit un refus de l'étage GPU
  if (refusal.fatal || resized_) finished_ = true;
  if (!refusal.fatal && refusal.refusal.recoverable && refusal.refusal.code != RefusalCode::FieldOutOfRange)
    notice_ = refusal.refusal;
  // B31-14 : le fil des sous-titres est tombé (libass ou son atlas ont levé, mémoire pleine) : la vidéo
  // continue sans eux et le dit, au lieu d'attendre à chaque seek des sous-titres qui ne viendront plus.
  if (!refusal.fatal && refusal.stage == "subs" && refusal.refusal.code == RefusalCode::ThreadFailed) {
    set_subtitles(false);
    notice_ = Refusal{.code = RefusalCode::ThreadFailed,
                      .detail = refusal.refusal.detail,
                      .recoverable = true,
                      .key = std::string(kSubtitlesLostKey)};
  }
  // La source rend une fin de flux après ce refus (media/source.h) : retenu pour on_stream_ended.
  if (!refusal.fatal && refusal.refusal.recoverable && refusal.stage == "source" &&
      (refusal.refusal.code == RefusalCode::DecodeFailed || refusal.refusal.code == RefusalCode::IoFailed)) {
    read_lost_ = Refusal{refusal.refusal.code, std::format("{} : {}", refusal.stage, refusal.refusal.detail)};
  }
  // La source n'a pas retrouvé de position après un seek refusé : rien ne viendra avant un autre seek. Il est
  // rejoué au tour où son délai passe (A13-08).
  if (refusal.stage == "source" && refusal.refusal.code == RefusalCode::SeekFailed && prerolling_ &&
      pending_seek_us_ && queue_.first_of(epoch_) == nullptr)
    seek_lost_at_us_ = last_tick_us_ + seek_lost_wait_us_;
}

// --- Horloge et reprises ---

void Session::send_play(std::uint32_t epoch, std::int64_t media_us) {
  clock_retry_ =
      stages_.play(epoch, media_us) ? std::nullopt : std::optional(ClockRetry{true, epoch, media_us});
}

void Session::send_pause() {
  clock_retry_ = stages_.pause() ? std::nullopt : std::optional(ClockRetry{false, 0, 0});
}

void Session::retry_pending(std::int64_t host_now) {
  if (retry_seek_ && host_now >= retry_seek_->at_us) seek_to(retry_seek_->target_us, retry_seek_->exact);
  if (seek_lost_at_us_ && host_now >= *seek_lost_at_us_ && prerolling_ && pending_seek_us_ &&
      queue_.first_of(epoch_) == nullptr) {
    seek_lost_wait_us_ = std::min(seek_lost_wait_us_ * 2, kSeekLostMaxUs);
    seek_to(*pending_seek_us_, true);  // garde le délai doublé : seek_lost_at_us_ est encore posé
  }
  retry_clock();
}

// A13-06 : un Play ou une Pause refusés (boîte audio pleine) sont redits à chaque tour, tant qu'ils valent
// encore. Perdue, une pause laisserait courir l'horloge audio sous une barre « en pause ».
void Session::retry_clock() {
  if (!clock_retry_) return;
  const ClockRetry retry = *clock_retry_;
  if (retry.play && (paused_ || retry.epoch != epoch_)) {
    clock_retry_.reset();
  } else if (retry.play) {
    send_play(retry.epoch, retry.media_us);
  } else {
    send_pause();
  }
}

// --- Demandes de sous-titres et retour des slots ---

void Session::request_subtitles(const RingFrame& frame) {
  // Une image d'avant un seek (l'écran la garde pendant la préroulée) : subs jette sa demande sans répondre,
  // et elle resterait comptée dans subtitle_requests_. Trois suffiraient à ne plus rien demander jusqu'au
  // seek suivant : plus aucun sous-titre (barre qui paraît pendant la préroulée).
  if (!config_.subtitles || frame.pts_us == kNoPts || frame.epoch != epoch_) return;
  if (subtitle_requests_ >= kMaxSubtitleRequests) {
    subtitle_waiting_ = frame;
    return;
  }
  const OutputSize size = screen_.size();
  if (size.width <= 0 || size.height <= 0) return;  // fenêtre réduite (P2.18) : rien à placer, rien de refusé
  subtitle_pts_ = frame.pts_us;
  const subs::RenderRequest request{.pts_us = frame.pts_us,
                                    .epoch = frame.epoch,
                                    .delay_us = config_.subtitle_delay_us,
                                    .target = subtitle_target(size)};
  if (stages_.request_subtitles(request)) ++subtitle_requests_;
}

void Session::retire(const RingFrame& frame) {
  // Pas encore écrite (seek, image d'avant un seek) : la rendre maintenant ferait attendre son
  // écriture à la file de l'affichage. Elle part au premier tour où elle l'est.
  if (!screen_.ready(frame)) {
    unwritten_.push_back(frame);
    return;
  }
  stages_.slot_free(screen_.retire(frame));
}

void Session::retire_written() {
  std::erase_if(unwritten_, [this](const RingFrame& frame) {
    if (!screen_.ready(frame)) return false;
    stages_.slot_free(screen_.retire(frame));
    return true;
  });
}

// Avant tout retour de slot du tour : un slot rendu puis réécrit paraîtrait écrit bien plus tard.
void Session::measure_latency(std::int64_t host_now) {
  if (config_.latency == nullptr) return;
  std::erase_if(unmeasured_, [&](const RingFrame& frame) {
    if (!screen_.ready(frame)) return false;
    // L'heure où le veilleur l'a vue écrite, sinon celle de ce tour (au plus une attente de main plus tard).
    const std::int64_t written = screen_.written_at(frame).value_or(host_now);
    ready_seen_.note({frame.generation, frame.slot, frame.ready_value}, written);
    config_.latency->observe(written - frame.submitted_us);
    if (config_.on_written) config_.on_written(frame, written);
    return true;
  });
}

// --- Choix de l'image ---

void Session::choose(std::int64_t host_now) {
  if (prerolling_) {
    const RingFrame* head = queue_.first_of(epoch_);
    // Pas encore là, ou pas encore écrite : l'image d'avant le seek reste à l'écran.
    if (head == nullptr || !screen_.ready(*head)) return;
    // L'horloge ne court pas encore : la première image attend ses sous-titres (au plus
    // kPrerollSubtitleWaitUs), pour ne pas être montrée sans eux puis recomposée.
    if (!preroll_since_us_) preroll_since_us_ = host_now;
    if (config_.subtitles && head->pts_us != kNoPts && subtitle_requests_ > 0 &&
        subtitles_.for_pts(head->pts_us) == nullptr &&
        host_now - *preroll_since_us_ < kPrerollSubtitleWaitUs) {
      return;
    }
    preroll_since_us_.reset();
    const std::optional<RingFrame> first = queue_.pop_front();
    if (!first) return;
    if (current_) retire(*current_);
    current_ = first;
    target_host_us_ = 0;  // B13-05
    fresh_ = true;
    prerolling_ = false;
    pending_seek_us_.reset();
    last_fresh_host_us_ = host_now;
    start_pts_ = first->pts_us;  // l'horloge part quand elle est rendue (shown_at)
    return;
  }
  const ClockSnapshot now = clock_.snapshot();
  watch_clock(now, host_now);
  if (!now.valid || now.epoch != epoch_) return;  // horloge pas encore partie : l'image reste
  // L'image choisie maintenant paraît après display_delay_us ; elle doit être celle dont le pts
  // est le plus proche de cet instant, à une demi-période près.
  const std::int64_t period = display_period();
  const std::int64_t lead_us = pick_lead_us(period);
  late_.clear();
  // Seules les images déjà écrites : l'écran garde la sienne tant que la suivante se calcule, au
  // lieu d'attendre le GPU des moteurs à chaque présentation.
  const std::optional<RingFrame> picked = pick(now, host_now, lead_us);
  for (const RingFrame& frame : late_) {
    // Écrite avant de devenir due : le GPU l'a livrée à temps, l'affichage l'a perdue (cadence_watch.h).
    const std::int64_t due =
        frame.pts_us != kNoPts ? host_of(now, host_now, frame.pts_us) - lead_us : host_now;
    if (ready_seen_.before({frame.generation, frame.slot, frame.ready_value}, due)) ++stats_.dropped_ready;
    retire(frame);
    ++stats_.dropped;
  }
  if (!picked) return;
  if (current_) retire(*current_);
  current_ = picked;
  fresh_ = true;
  last_fresh_host_us_ = host_now;
}

std::int64_t Session::host_of(const ClockSnapshot& now, std::int64_t host_now, std::int64_t pts_us) {
  return host_now + static_cast<std::int64_t>(std::llround(
                        static_cast<double>(pts_us - now.media_at(host_now)) / std::max(now.rate, 1e-6)));
}

std::optional<RingFrame> Session::pick(const ClockSnapshot& now, std::int64_t host_now,
                                       std::int64_t lead_us) {
  const auto ready = [this](const RingFrame& frame) { return screen_.ready(frame); };
  // L'instant hôte où le pts d'une image tombe sur l'horloge.
  const auto host_of = [&](const RingFrame& frame) { return Session::host_of(now, host_now, frame.pts_us); };
  std::optional<RingFrame> picked;
  const std::optional<core::VblankGrid> grid = config_.vsync_index ? screen_.vblank_grid() : std::nullopt;
  if (grid && grid->period_us > 0.0 && now.rate > 0.0) {
    // Le vblank où paraîtra l'image présentée maintenant : le premier après son rendu (et le compositeur ou
    // la file), sans l'attente moyenne du vsync, que l'arrondi supérieur compte déjà (C13-04 : sinon l'image
    // paraîtrait un vblank trop tôt sur le son). L'image retenue est la dernière dont le vblank (arrondi avec
    // hystérésis près du milieu) n'est pas après lui.
    const double next =
        std::ceil(grid->index_of(static_cast<double>(host_now + appear_delay_us(display_period()))));
    picked = queue_.pick_by(
        [&](const RingFrame& frame) {
          return static_cast<double>(
                     vsync_picker_.pick(grid->index_of(static_cast<double>(host_of(frame))))) <= next;
        },
        late_, ready);
    // La position de l'image neuve sur la grille mesurée règle la vitesse calée (core/phase_trim.h) ; la
    // nouvelle vitesse part au tour suivant (follow_display).
    if (speed_locked_ && picked && picked->pts_us != kNoPts)
      phase_trim_.note(grid->index_of(static_cast<double>(host_of(*picked))), host_now);
  } else {
    picked = queue_.pick(now.media_at(host_now), lead_us, late_, ready);
  }
  target_host_us_ =
      config_.vsync_index && picked && picked->pts_us != kNoPts && now.rate > 0.0 ? host_of(*picked) : 0;
  return picked;
}

// --- Sous-titres de l'image montrée ---

Session::SubtitleLook Session::look_of(const subs::SubtitleFrame* frame) {
  if (frame == nullptr || !frame->atlas || frame->rects.empty()) return {};
  return SubtitleLook{.generation = frame->atlas->generation, .rects = frame->rects};
}

bool Session::same_look(const SubtitleLook& shown, const subs::SubtitleFrame* frame) {
  if (frame == nullptr || !frame->atlas || frame->rects.empty()) return shown.generation == 0;
  return shown.generation == frame->atlas->generation && std::ranges::equal(shown.rects, frame->rects);
}

std::int64_t Session::subtitle_time(std::int64_t host_now) const {
  const std::int64_t shown = held_subtitle_pts_ ? *held_subtitle_pts_ : current_ ? current_->pts_us : kNoPts;
  const ClockSnapshot now = clock_.snapshot();
  if (paused_ || prerolling_ || !now.valid || now.epoch != epoch_ || now.rate <= 0.0 || shown == kNoPts)
    return shown;
  return std::max(shown, now.media_at(host_now + appear_delay_us(display_period())));
}

Session::SubtitleTick Session::subtitles_now(std::int64_t host_now) {
  SubtitleTick tick;
  if (current_) {
    tick.frame = subtitles_.for_pts(subtitle_time(host_now));
    tick.gap = tick.frame == nullptr && subtitles_.size() > 0;
  }
  tick.changed = !same_look(shown_subtitles_, tick.frame);
  return tick;
}

// Une image tenue plus d'une période source : les demandes de sous-titres continuent sur la grille des
// sources, et la lecture suit l'horloge (jamais au-delà de la dernière demande).
void Session::follow_subtitles(std::int64_t host_now, const UiFrame& ui) {
  place_subtitles(ui);
  if (fresh_) held_subtitle_pts_.reset();
  if (config_.subtitles && current_) request_changes(clock_.snapshot(), host_now);
  if (!config_.subtitles || !current_ || !subtitle_pts_ || config_.extra == nullptr) return;
  const std::int64_t period = config_.extra->source_period_us();
  if (period <= 0) return;
  const ClockSnapshot now = clock_.snapshot();
  if (!now.valid) return;
  const std::int64_t media = now.media_at(host_now);
  int asked = 0;
  const RingFrame shown = *current_;  // request_subtitles ne change pas l'image montrée
  while (subtitle_requests_ < kMaxSubtitleRequests && asked < 4) {
    const std::optional<std::int64_t> last = subtitle_pts_;
    if (!last || media - *last < period) break;
    RingFrame next = shown;
    next.pts_us = *last + period;
    request_subtitles(next);
    if (subtitle_pts_ != next.pts_us) break;  // refusée : on réessaie au tour suivant
    held_subtitle_pts_ = std::max(shown.pts_us, std::min(media, next.pts_us));
    ++asked;
  }
}

void Session::note_subtitle_change(std::optional<std::int64_t> change_us) {
  if (!change_us || std::ranges::contains(subtitle_changes_, *change_us)) return;
  subtitle_changes_.insert(std::ranges::upper_bound(subtitle_changes_, *change_us), *change_us);
  if (subtitle_changes_.size() > kMaxSubtitleChanges) subtitle_changes_.pop_back();  // la plus lointaine
}

// Une réplique qui commence entre deux images (ou pendant une image tenue, ou une lecture qui peine) paraît
// à son instant : la réponse de cet instant attend dans la file, et subtitle_time la prend quand l'horloge
// l'atteint. La demande garde la grille des sources (subtitle_pts_) là où elle en était.
void Session::request_changes(const ClockSnapshot& now, std::int64_t host_now) {
  if (!current_ || !now.valid || now.epoch != epoch_ || paused_ || prerolling_) return;
  const RingFrame shown = *current_;  // request_subtitles ne touche pas à current_
  const std::int64_t horizon = now.media_at(host_now) + kSubtitleChangeLeadUs;
  while (!subtitle_changes_.empty() && subtitle_changes_.front() <= horizon &&
         subtitle_requests_ < kMaxSubtitleRequests) {
    RingFrame at = shown;
    at.pts_us = subtitle_changes_.front();
    subtitle_changes_.erase(subtitle_changes_.begin());
    const std::optional<std::int64_t> grid = subtitle_pts_;
    request_subtitles(at);
    if (grid) subtitle_pts_ = std::max(*grid, at.pts_us);
  }
}

// --- Tour de présentation ---

bool Session::refresh_osd(std::int64_t host_now) {
  if (osd_at_us_ && host_now - *osd_at_us_ < kOsdPeriodUs) return false;
  std::vector<std::string> lines = osd_lines();
  const bool changed = lines != osd_;
  osd_ = std::move(lines);
  osd_at_us_ = host_now;
  return changed;
}

std::expected<std::optional<PresentRecord>, Refusal> Session::tick(std::int64_t host_now, const UiFrame& ui) {
  if (auto lost = screen_.device_lost()) return std::unexpected(std::move(*lost));  // relance, pas de gel
  begin_tick(host_now, ui.input_at_us);
  retry_pending(host_now);
  measure_latency(host_now);
  retire_written();
  follow_display();
  choose(host_now);
  follow_subtitles(host_now, ui);
  const bool fresh = fresh_;
  bool osd_changed = refresh_osd(host_now);  // overlay_due peut le lever
  const SubtitleTick subtitles = subtitles_now(host_now);
  const bool look_changed = subtitles.changed;
  const OutputSize size = screen_.size();
  // Présentation à la demande : rien n'a changé, l'écran garde l'image (et en VRR, il suit le
  // rythme des images au lieu de recomposer à chaque vsync, ce qui laisse le GPU aux moteurs).
  const bool requested = std::exchange(present_requested_, false);
  const bool ui_changed = overlay_due(host_now, ui, osd_changed) || requested;
  std::string why;
  if (fresh) why += 'i';
  if (look_changed) why += 's';
  if (osd_changed) why += 'o';
  if (ui_changed) why += 'u';
  if (size != shown_size_) why += 't';
  // Cadence fixe : la période de l'écran écoulée (à une demi-milliseconde près, pour ne pas
  // manquer le vsync), l'image est représentée telle quelle.
  const bool cadence = config_.steady_cadence && config_.display_period_us > 0 && shown_once_ &&
                       host_now - shown_at_us_ >= config_.display_period_us - kCadenceSlackUs;
  if (cadence && why.empty()) why += 'c';
  const std::int64_t floor_step = floor_step_us_now(host_now);
  const bool floor_due = floor_step > 0 && host_now - shown_at_us_ >= floor_step - kCadenceSlackUs;
  if (floor_due && why.empty()) why += 'f';
  if (shown_once_ && !fresh && !osd_changed && !ui_changed && !look_changed && size == shown_size_ &&
      !cadence && !floor_due) {
    check_end(host_now);
    return std::optional<PresentRecord>{};
  }
  auto timing = screen_.show(show_request(ui, subtitles.frame));
  if (!timing) return std::unexpected(std::move(timing.error()));

  // Présentation refusée (fenêtre cachée, swapchain à refaire) : l'image n'est pas à l'écran, elle se
  // représente au tour suivant au lieu d'être tenue pour affichée.
  if (!timing->presented) present_requested_ = true;
  shown_at(timing->presented ? timing->present_us : host_now);
  shown_ui_ = ui.draw != nullptr;
  if (look_changed) shown_subtitles_ = look_of(subtitles.frame);  // les rectangles copiés ici seulement
  shown_size_ = size;
  std::optional<PresentRecord> record;
  if (timing->presented) {
    const std::int64_t period = display_period();
    note_queue_wait(timing->acquire_us, period);
    stats_.subtitle_gaps += static_cast<std::int64_t>(subtitles.gap);
    const std::int64_t previous = stats_.last_new_present_us;
    stats_.presented(timing->render_us, timing->present_us, fresh, period);
    if (fresh && current_) pace(*current_, host_now + display_delay_us(period));
    record = PresentRecord{.seq = ++presented_seq_,
                           .host_us = timing->present_us,
                           .pts_us = current_ ? current_->pts_us : kNoPts,
                           .fresh = fresh,
                           .acquire_us = timing->acquire_us,
                           .render_us = timing->render_us,
                           .queue_wait_us = timing->queue_wait_us,
                           .vsync_us = timing->vsync_us,
                           .interval_us = fresh && previous != 0 ? timing->present_us - previous : 0,
                           .dropped = stats_.dropped,
                           .why = std::move(why),
                           .missing = stats_.missing,
                           .lag_us = fresh && stats_.lag.count() > 0 ? stats_.lag.latest() : 0,
                           .uninterpolated = stats_.uninterpolated,
                           .display_gpu_us = timing->display_gpu_us,
                           .present_id = timing->present_id,
                           .feedback_id = timing->feedback_id,
                           .target_us = timing->target_us,
                           .visible_us = timing->visible_us,
                           .vsync_k = timing->vsync_k,
                           .level = std::string(name(timing->level)),
                           .input_us = input_shown(timing->present_us)};
  }
  check_end(host_now);
  return record;
}

// Le début d'un tour : l'image avancée par un pas, l'heure du tour, l'image tenue à recalculer
// (refresh_held), et l'entrée la plus ancienne que montre une recomposition, gardée jusqu'à la présentation
// qui la montre.
void Session::begin_tick(std::int64_t host_now, std::int64_t input_at_us) {
  fresh_ = std::exchange(stepped_, false);
  last_tick_us_ = host_now;
  refresh_due(host_now);
  if (input_at_us > 0 && (input_at_us_ == 0 || input_at_us < input_at_us_)) input_at_us_ = input_at_us;
}

std::int64_t Session::input_shown(std::int64_t present_us) {
  return input_at_us_ > 0 ? present_us - std::exchange(input_at_us_, 0) : 0;
}

std::int64_t Session::floor_step_us_now(std::int64_t host_now) const {
  if (config_.vrr_floor_us <= 0 || !shown_once_ || !current_ || prerolling_) return 0;
  const ClockSnapshot now = clock_.snapshot();
  if (!now.valid || now.epoch != epoch_ || now.rate <= 0.0) return 0;
  // La tenue attendue : le temps déjà passé, plus ce qui reste avant l'image suivante (inconnu : le
  // plancher).
  std::int64_t hold = host_now - shown_at_us_ + config_.vrr_floor_us;
  if (const RingFrame* head = queue_.first_of(epoch_); head != nullptr && head->pts_us != kNoPts) {
    const std::int64_t period = display_period();
    const std::int64_t lead_us = pick_lead_us(period);
    const auto media_wait = static_cast<double>(head->pts_us - lead_us - now.media_at(host_now));
    hold = host_now - shown_at_us_ + std::max<std::int64_t>(std::llround(media_wait / now.rate), 0);
  }
  // Une tenue sous le plancher ne se représente pas : l'image suivante, due mais pas encore écrite, paraît
  // dès qu'elle l'est. floor_step_us rend alors la tenue elle-même, échue aussitôt l'image due : la
  // représentation partirait tout de suite et tiendrait l'écran une période, et l'image neuve, écrite juste
  // après, attendrait le rafraîchissement d'après (mesuré en VRR à 165 Hz, plancher 48 Hz : une image neuve
  // sur deux représentée, l'écran tenu à 165 Hz, 12 ms au lieu de 7).
  const std::int64_t step = core::floor_step_us(hold, config_.vrr_floor_us, display_period());
  return step < hold ? step : 0;
}

std::int64_t Session::idle_wait_us(std::int64_t host_now) {
  constexpr std::int64_t kPollUs = 1'000;
  constexpr std::int64_t kIdleUs = 4'000;
  if (prerolling_) return kPollUs;
  const RingFrame* head = queue_.first_of(epoch_);
  if (head == nullptr) return kIdleUs;
  // Pas encore écrite : le veilleur réveille main à son écriture, sinon main la sonde.
  if (!screen_.ready(*head)) return screen_.wakes_on_write() ? kIdleUs : kPollUs;
  const ClockSnapshot now = clock_.snapshot();
  if (!now.valid || now.epoch != epoch_ || now.rate <= 0.0 || head->pts_us == kNoPts) return kPollUs;
  const std::int64_t period = display_period();
  const std::int64_t lead_us = pick_lead_us(period);
  const auto media_wait = static_cast<double>(head->pts_us - lead_us - now.media_at(host_now));
  std::int64_t wait = std::llround(media_wait / now.rate) - kCadenceSlackUs;
  // B13-07 : par numéro de vblank, l'échéance est celle de pick() : l'image devient due quand le vblank où
  // paraîtrait une présentation faite maintenant dépasse le précédent du sien. Le seuil de pts, différent,
  // réveillerait main toutes les millisecondes jusque-là.
  if (const std::optional<core::VblankGrid> grid = config_.vsync_index ? screen_.vblank_grid() : std::nullopt;
      grid && grid->period_us > 0.0) {
    const double head_host =
        static_cast<double>(host_now) + static_cast<double>(head->pts_us - now.media_at(host_now)) / now.rate;
    const std::int64_t k = vsync_picker_.peek(grid->index_of(head_host));
    wait = std::llround(grid->at(k - 1) - static_cast<double>(host_now + appear_delay_us(period))) + 1;
  }
  // Cadence fixe : l'image se représente à chaque période de l'écran.
  if (config_.steady_cadence && config_.display_period_us > 0 && shown_once_)
    wait = std::min(wait, shown_at_us_ + config_.display_period_us - kCadenceSlackUs - host_now);
  if (const std::int64_t step = floor_step_us_now(host_now); step > 0)
    wait = std::min(wait, shown_at_us_ + step - kCadenceSlackUs - host_now);
  return std::clamp(wait, kPollUs, kIdleUs);
}

// --- Mesure et arrêt ---

std::int64_t Session::pacing_period_us() const {
  // Un écran plus lent que la sortie saute des images par construction : sa période compte.
  const std::int64_t nominal = config_.extra != nullptr ? config_.extra->output_period_us() : 0;
  return nominal > 0 ? std::max(nominal, display_period()) : 0;
}

void Session::pace(const RingFrame& frame, std::int64_t visible_us) {
  // Le retard ne se lit que pendant la lecture : en pause ou avant le départ, l'horloge est figée.
  const ClockSnapshot now = clock_.snapshot();
  const bool running = !paused_ && now.valid && now.epoch == epoch_ && frame.pts_us != kNoPts;
  stats_.paced(frame.pts_us, running ? now.media_at(visible_us) - frame.pts_us : 0, pacing_period_us(),
               frame.uninterpolated, frame.planned_gap_us);
}

void Session::end() {
  // À l'arrêt, l'écran peut attendre les écritures : tout est rendu tout de suite.
  for (const RingFrame& frame : queue_.take_all()) stages_.slot_free(screen_.retire(frame));
  for (const RingFrame& frame : unwritten_) stages_.slot_free(screen_.retire(frame));
  unwritten_.clear();
  unmeasured_.clear();
  if (current_) stages_.slot_free(screen_.retire(*current_));
  current_.reset();
  subtitles_.clear();
  stages_.quit();
}

}  // namespace kirari::app::play
