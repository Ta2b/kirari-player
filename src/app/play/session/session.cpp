// The playback session: commands, seek, frame choice and presentation round; the contract is in session.h.
// The screen's period is in session_display.cpp, the OSD in session_osd.cpp, resume, frame stepping and the
// end in session_steps.cpp, the placement of subtitles, the lines read late and the jumps to a line in
// session_subtitles.cpp.
#include "app/play/session/session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <type_traits>
#include <utility>
#include <variant>

#include "app/play/i18n/i18n.h"
#include "app/play/player/pumped_task.h"  // kNoAnswerKey
#include "app/play/ui/visible_error.h"
#include "core/frame.h"
#include "core/log.h"
#include "core/overloaded.h"
#include "core/pacing.h"
#include "core/vrr_floor.h"
#include "media/ffmpeg_log.h"

namespace kirari::app::play {
namespace {

// A seek for which a box refused a message is replayed after this delay.
constexpr std::int64_t kSeekRetryUs = 50'000;
// A seek that the source refused without finding a position again (silent share): replayed after this delay,
// doubled at each failure up to kSeekLostMaxUs, as long as the epoch has no frame.
constexpr std::int64_t kSeekLostRetryUs = 2'000'000;
constexpr std::int64_t kSeekLostMaxUs = 16'000'000;
constexpr std::size_t kMaxRefusals = 3;
// The OSD is recomposed four times per second, not at every vsync.
constexpr std::int64_t kOsdPeriodUs = 250'000;
// At startup, the first frame waits at most this long for its subtitles.
constexpr std::int64_t kPrerollSubtitleWaitUs = 100'000;

using core::Overloaded;

// A read of the video the source gave up. A lost disk or network is said as at the opening: "a file could not
// be read or written" would point at neither.
Refusal lost_read(const StageRefusal& refusal) {
  Refusal lost{refusal.refusal.code, std::format("{}: {}", refusal.stage, refusal.refusal.detail)};
  if (lost.code == RefusalCode::IoFailed) lost.key = kNoAnswerKey;
  return lost;
}

}  // namespace

// --- Construction, commands and settings ---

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
                        [this](const SubtitlesOutdated&) { note_outdated_subtitles(); },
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
                 // A seek of the user starts the lost-seek delay over (seek_to): only retry_pending's own
                 // replays keep it doubled.
                 [this](const cmd::Seek& seek) {
                   seek_lost_at_us_.reset();
                   burst_.reset();  // the next arrow starts from this target
                   seek_to(seek.target_us, seek.exact);
                 },
                 [this](const cmd::SeekRelative& seek) {
                   seek_lost_at_us_.reset();
                   // A key repeat comes every 30 to 50 ms: within this, the same burst.
                   constexpr std::int64_t kBurstUs = 500'000;
                   const bool forward = seek.delta_us >= 0;
                   const bool burst =
                       burst_ && burst_->forward == forward && last_tick_us_ - burst_->at_us <= kBurstUs;
                   std::int64_t base = 0;
                   if (pending_seek_us_) {
                     base = *pending_seek_us_;
                   } else if (current_ && current_->pts_us != kNoPts) {
                     base = content_us(*current_);
                   }
                   if (burst)
                     base = forward ? std::max(base, burst_->target_us) : std::min(base, burst_->target_us);
                   // In the log once per burst; the exact stop a held key ends with moves nothing (delta 0).
                   if (!burst && seek.delta_us != 0)
                     log_channel("app")->info("action: seek {:+g} s",
                                              static_cast<double>(seek.delta_us) / 1e6);
                   const std::int64_t target = base + seek.delta_us;
                   burst_ = RelativeBurst{.target_us = target, .at_us = last_tick_us_, .forward = forward};
                   seek_to(target, seek.exact);
                 },
                 [this](const cmd::StepFrame& step) { step_frame(step.direction); },
                 [this](const cmd::Quit&) {
                   finished_ = true;
                   quit_ = true;
                 },
                 [this](const cmd::SetVolume& volume) {
                   pending_volume_.reset();
                   if (!stages_.audio(volume)) {
                     pending_volume_ = volume;  // the bar shows it: the sound must follow
                     on_refusal({.stage = "main",
                                 .refusal = {RefusalCode::PacketBacklog, "volume: audio mailbox full"}});
                   }
                 },
                 [this](const cmd::SetAudioDelay& delay) {
                   pending_audio_delay_.reset();
                   if (!stages_.audio(delay)) {
                     pending_audio_delay_ = delay;
                     on_refusal({.stage = "main",
                                 .refusal = {RefusalCode::PacketBacklog, "audio delay: audio mailbox full"}});
                   }
                 },
                 [this](const cmd::SubtitleSeek& line) { seek_line(line.direction); },
                 [this](const cmd::ToggleOsd&) {
                   show_stats_.all = !show_stats_.all;
                   osd_at_us_.reset();  // read again at the next round
                 },
                 [](const auto&) {}},  // the rest does not concern the vertical slice
      command);
}

void Session::set_subtitle_delay(std::int64_t delay_us) {
  if (delay_us == config_.subtitle_delay_us) return;
  config_.subtitle_delay_us = delay_us;
  redo_subtitles();
}

void Session::set_viewer_subtitles(const ViewerSubtitles& wanted) {
  if (wanted == config_.viewer_subtitles) return;
  config_.viewer_subtitles = wanted;
  redo_subtitles();
}

void Session::set_shown_area(const ShownArea& area) {
  if (area == area_) return;
  area_ = area;
  request_present();
}

void Session::redo_subtitles() {
  // The answer of the frame on screen stays until its replacement arrives: no frame without subtitles. During
  // a jump, the next frame is the one the lines are for.
  const RingFrame* frame = prerolling_ ? queue_.first_of(epoch_) : current_ ? &*current_ : nullptr;
  subtitles_.drop_after(!prerolling_ && current_ ? content_us(*current_) : kNoPts);
  held_subtitle_pts_.reset();
  stale_subtitle_answers_ = subtitle_requests_;
  change_asked_us_ = kNoPts;  // its answer goes with the others
  if (frame != nullptr) request_subtitles(content_us(*frame), frame->epoch, frame->between);
}

void Session::set_stats(const StatsSettings& stats) {
  if (stats.pairs != show_stats_.pairs)
    present_requested_ = true;  // the tint appears or goes away, even
                                // while paused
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
  // An external file turned on without a seek: nothing else would request the frame on screen, a paused
  // video would stay without its line until playback resumes.
  if (on) return redo_subtitles();
  subtitles_.clear();
  previous_line_us_.reset();
  next_line_us_.reset();
}

void Session::toggle_fullscreen() {
  const bool on = !screen_.fullscreen();
  log_channel("app")->info("action: full screen {}", on ? "on" : "off");
  screen_.set_fullscreen(on);
}

// --- Seek and stage messages ---

void Session::seek_to(std::int64_t target_us, bool exact) {
  target_us = std::max<std::int64_t>(target_us, 0);
  // A header duration shorter than the file (a remux): once playback is past it, the demuxer bounds the seek
  // (known_extent_us), otherwise → would bring back to it.
  const bool past_duration = current_ && current_->pts_us != kNoPts && current_->pts_us > config_.duration_us;
  if (config_.duration_us > 0 && !past_duration) target_us = std::min(target_us, config_.duration_us);
  if (!plan_jump_) {
    // Outside the edition's parts, the start of the next one; after the last, the end.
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
  // The frame on screen keeps its subtitles until the jump's first frame, or until that of the last jump of a
  // burst. Before the pause and the new epoch, which move their instant.
  if (!prerolling_) subtitles_.hold(subtitle_time(last_tick_us_));
  // A step keeps its mark until its first frame; any other seek forgets it.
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
  target_host_us_ = 0;  // the epoch's first frame has no target date
  phase_trim_.reset();  // the clock restarts at an arbitrary phase of the vblank grid
  read_lost_.reset();   // a seek reads the file again (the source restarts, media/source.h)
  if (std::exchange(failure_from_read_, false)) failure_.reset();
  start_pts_.reset();
  // The Seek goes out even if a box refused its Flush: the source that received its own waits for this Seek
  // to resume (media/source.h). The broadcast is then replayed, at a new epoch, as long as a box has refused
  // something.
  const bool flushed = stages_.flush(epoch_);
  const bool sought = stages_.seek(cmd::Seek{.target_us = target_us, .exact = exact});
  if (!flushed || !sought) {
    retry_seek_ = SeekRetry{.target_us = target_us, .exact = exact, .at_us = last_tick_us_ + kSeekRetryUs};
    if (!retrying) {
      on_refusal({.stage = "main",
                  .refusal = {RefusalCode::SeekFailed,
                              std::format("seek to {}: mailbox full", format_position(target_us))}});
    }
  }
  for (const RingFrame& frame : queue_.take_stale(epoch_)) {
    retire(frame);
    ++stats_.stale;
  }
  // Returned, their slots go back: their writing is no longer measured.
  std::erase_if(unmeasured_, [this](const RingFrame& frame) { return frame.epoch < epoch_; });
  stats_.restart_pacing();
  subtitles_.drop_after(kNoPts);
  subtitle_requests_ = 0;
  stale_subtitle_answers_ = 0;
  subtitle_waiting_.reset();
  last_between_.reset();
  subtitle_pts_.reset();
  held_subtitle_pts_.reset();
  subtitle_changes_.clear();
  change_asked_us_ = kNoPts;
  outdated_until_us_.reset();
  line_wanted_until_us_.reset();
  prerolling_ = true;
  preroll_since_us_.reset();
  stream_ended_ = false;
  pending_seek_us_ = target_us;
  sought_us_ = exact ? target_us : kNoPts;
}

void Session::on_frame(const RingFrame& frame) {
  if (frame.epoch < epoch_) {  // from before a seek: never shown
    retire(frame);
    ++stats_.stale;
    return;
  }
  // A received frame holds its slot until it is written: never more than kMaxRingSlots waiting.
  if (config_.latency != nullptr && frame.submitted_us > 0 && unmeasured_.size() < kMaxRingSlots)
    unmeasured_.push_back(frame);
  seek_lost_at_us_.reset();  // the source found a position again: nothing to replay
  screen_.watch(frame);
  queue_.push(frame);
  // Two sources in a row: the interpolation has stopped, or the picture holds.
  const bool alone = frame.uninterpolated || (newest_ && !newest_->between);
  newest_ = frame;
  if (frame.between || alone) last_between_ = frame.between;
  request_subtitles(content_us(frame), frame.epoch, frame.between);
}

void Session::on_subtitles(subs::SubtitleFrame&& frame) {
  if (frame.epoch != epoch_) return;  // request from before a seek: the atlas goes back to subs
  if (subtitle_requests_ > 0) --subtitle_requests_;
  if (const auto waiting = std::exchange(subtitle_waiting_, std::nullopt))
    request_subtitles(waiting->pts_us, epoch_, waiting->between);
  if (stale_subtitle_answers_ > 0) {
    --stale_subtitle_answers_;
    return;
  }
  if (!config_.subtitles) return;  // disabled since the request
  // The neighbouring lines (Ctrl+arrows) are those of the instant on screen: an answer requested ahead (ring
  // frames, line changes) gives them only once it is shown (subtitles_now).
  const std::int64_t shown_us = current_ ? content_us(*current_) : kNoPts;
  if (!current_ || frame.pts_us <= shown_us) {
    previous_line_us_ = frame.previous_line_us;
    next_line_us_ = frame.next_line_us;
  }
  note_subtitle_change(frame.next_change_us);
  // Until the jump's first frame, the one on screen comes from before it: its instant says nothing of these
  // answers.
  subtitles_.push(std::move(frame), prerolling_ ? kNoPts : shown_us);
}

void Session::on_refusal(const StageRefusal& refusal) {
  refusals_.push_back(
      std::format("{}: {} {}", refusal.stage, name(refusal.refusal.code), refusal.refusal.detail));
  // At once: the problem report is copied while the video plays, and a crash would take the line with it.
  for (const std::string& line : refusal_lines_.push(refusals_.back(), std::chrono::steady_clock::now()))
    log_channel("app")->warn("{}", line);
  if (refusals_.size() > kMaxRefusals) refusals_.erase(refusals_.begin());
  if (refusal.refusal.code == RefusalCode::SourceResized) resized_ = true;
  if (refusal.fatal && !resized_ && !failure_)
    failure_ = Refusal{.code = refusal.refusal.code,
                       .detail = std::format("{}: {}", refusal.stage, refusal.refusal.detail),
                       .key = refusal.refusal.key};  // the key signals a refusal by the GPU stage
  if (refusal.fatal || resized_) finished_ = true;
  // A read the source abandons ends the video (read_lost_ below): "playback goes on" would say the opposite.
  const bool source_lost = refusal.stage == "source" && (refusal.refusal.code == RefusalCode::DecodeFailed ||
                                                         refusal.refusal.code == RefusalCode::IoFailed);
  if (!refusal.fatal && refusal.refusal.recoverable && refusal.refusal.code != RefusalCode::FieldOutOfRange &&
      !source_lost)
    tell(refusal.refusal);
  if (!refusal.fatal && refusal.stage == "subs") on_subtitle_refusal(refusal.refusal);
  // The source returns an end of stream after this refusal (media/source.h): kept for on_stream_ended.
  if (!refusal.fatal && refusal.refusal.recoverable && source_lost) {
    read_lost_ = lost_read(refusal);
  }
  // The source did not find a position again after a refused seek: nothing will come before another seek. It
  // is replayed at the round where its delay passes.
  if (refusal.stage == "source" && refusal.refusal.code == RefusalCode::SeekFailed && prerolling_ &&
      pending_seek_us_ && queue_.first_of(epoch_) == nullptr)
    seek_lost_at_us_ = last_tick_us_ + seek_lost_wait_us_;
}

void Session::on_subtitle_refusal(const Refusal& refusal) {
  // A track that does not read (file too large or refused, malformed SRT, ASS header refused): the video
  // plays without it, and says why.
  if (refusal.code == RefusalCode::SubtitleUnreadable || refusal.code == RefusalCode::SubtitleFormat)
    tell(refusal);
  // The subtitle thread has fallen (libass or its atlas threw, memory full): the video continues without them
  // and says so, instead of waiting at each seek for subtitles that will never come.
  if (refusal.code == RefusalCode::ThreadFailed) {
    set_subtitles(false);
    tell(Refusal{.code = RefusalCode::ThreadFailed,
                 .detail = refusal.detail,
                 .recoverable = true,
                 .key = std::string(kSubtitlesLostKey)});
  }
}

// An opening can miss both its sound and its subtitles: neither hides the other.
void Session::tell(Refusal refusal) {
  notices_.push_back(std::move(refusal));
  if (notices_.size() > kMaxRefusals) notices_.erase(notices_.begin());
}

// --- Clock and resumes ---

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
    seek_to(*pending_seek_us_, true);  // keeps the doubled delay: seek_lost_at_us_ is still set
  }
  if (line_wanted_until_us_) {
    if (host_now > *line_wanted_until_us_) {
      line_wanted_until_us_.reset();
    } else if (next_line_us_) {
      seek_line(1);
    }
  }
  retry_clock();
  // A refused volume or audio delay: the last value is sent again at each round until it passes.
  if (pending_volume_ && stages_.audio(*pending_volume_)) pending_volume_.reset();
  if (pending_audio_delay_ && stages_.audio(*pending_audio_delay_)) pending_audio_delay_.reset();
}

// A refused Play or Pause (audio box full) is repeated at each round, as long as it still holds. Lost, a
// pause would let the audio clock run under a "paused" bar.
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

// --- Subtitle requests and slot returns ---

// Only for a pair of one source period: the instants of a longer one (Smooth) do not follow the time.
std::optional<Between> Session::between_at(std::int64_t pts_us) const {
  if (!last_between_) return std::nullopt;
  const std::int64_t period = last_between_->to_us - last_between_->from_us;
  if (period <= 0 || period > source_period() * 3 / 2 || pts_us < last_between_->from_us) return std::nullopt;
  const std::int64_t since = pts_us - last_between_->from_us;
  const std::int64_t from_us = pts_us - (since % period);
  return Between{.from_us = from_us,
                 .to_us = from_us + period,
                 .at = static_cast<double>(since % period) / static_cast<double>(period)};
}

void Session::request_subtitles(std::int64_t pts_us, std::uint32_t epoch,
                                const std::optional<Between>& between) {
  // A frame from before a seek (the screen keeps it during preroll): subs drops its request without
  // answering, and it would stay counted in subtitle_requests_. Three would be enough to request nothing more
  // until the next seek: no more subtitles (bar that appears during preroll).
  if (!config_.subtitles || pts_us == kNoPts || epoch != epoch_) return;
  if (subtitle_requests_ >= kMaxSubtitleRequests) {
    subtitle_waiting_ = {.pts_us = pts_us, .between = between};
    return;
  }
  const OutputSize size = screen_.size();
  if (size.width <= 0 || size.height <= 0) return;  // window minimised: nothing to place, nothing refused
  const subs::RenderRequest request{.pts_us = pts_us,
                                    .epoch = epoch,
                                    .delay_us = config_.subtitle_delay_us,
                                    .between = between,
                                    .target = subtitle_target(size)};
  // The grid only moves with a request sent: a refused one is asked again (follow_subtitles).
  if (stages_.request_subtitles(request)) {
    subtitle_pts_ = pts_us;
    ++subtitle_requests_;
  }
}

void Session::retire(const RingFrame& frame) {
  // Not written yet (seek, frame from before a seek): returning it now would make the display queue wait for
  // its writing. It goes out at the first round where it is written.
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

// Before any slot return of the round: a slot returned then rewritten would appear written much later.
void Session::measure_latency(std::int64_t host_now) {
  if (config_.latency == nullptr) return;
  std::erase_if(unmeasured_, [&](const RingFrame& frame) {
    if (!screen_.ready(frame)) return false;
    // The time the watcher saw it written, otherwise that of this round (at most one main wait later).
    const std::int64_t written = screen_.written_at(frame).value_or(host_now);
    ready_seen_.note({frame.generation, frame.slot, frame.ready_value}, written);
    config_.latency->observe(written - frame.submitted_us);
    if (config_.on_written) config_.on_written(frame, written);
    return true;
  });
}

// --- Frame choice ---

void Session::take(const RingFrame& frame) {
  current_ = frame;
  shape_.follow(frame.sample_aspect);
}

void Session::choose(std::int64_t host_now) {
  if (prerolling_) {
    const RingFrame* head = queue_.first_of(epoch_);
    // Not there yet, or not written yet: the frame from before the seek stays on the screen.
    if (head == nullptr || !screen_.ready(*head)) return;
    // The clock is not running yet: the first frame waits for its subtitles (at most kPrerollSubtitleWaitUs),
    // so as not to be shown without them and then recomposed.
    if (!preroll_since_us_) preroll_since_us_ = host_now;
    if (config_.subtitles && head->pts_us != kNoPts && subtitle_requests_ > 0 &&
        subtitles_.for_pts(content_us(*head)) == nullptr &&
        host_now - *preroll_since_us_ < kPrerollSubtitleWaitUs) {
      return;
    }
    preroll_since_us_.reset();
    const std::optional<RingFrame> first = queue_.pop_front();
    if (!first) return;
    if (current_) retire(*current_);
    take(*first);
    target_host_us_ = 0;
    fresh_ = true;
    prerolling_ = false;
    subtitles_.release();
    // The clock starts when it is rendered (shown_at). An untimed first frame starts it at the seek's target
    // (or 0): from INT64_MIN, no timed frame would ever be due.
    start_pts_ = first->pts_us != kNoPts ? first->pts_us : pending_seek_us_.value_or(0);
    pending_seek_us_.reset();
    last_fresh_host_us_ = host_now;
    return;
  }
  ClockSnapshot now = clock_.snapshot();
  watch_clock(now, host_now);
  if (!now.valid || now.epoch != epoch_) return;  // clock not started yet: the frame stays
  // A stopped clock is still valid: with the display's lead, it would call for the frames after the one a
  // pause, a step or a seek holds. They stay in the queue (step_from_queue, resume).
  if (paused_) return;
  if (follow_jump()) now = clock_.snapshot();
  // The frame chosen now appears after display_delay_us; it must be the one whose pts is closest to that
  // instant, within half a period.
  const std::int64_t period = display_period();
  const std::int64_t lead_us = pick_lead_us(period);
  late_.clear();
  // Only frames already written: the screen keeps its own while the next one is being computed, instead of
  // waiting for the engines' GPU at each presentation.
  const std::optional<RingFrame> picked = pick(now, host_now, lead_us);
  for (const RingFrame& frame : late_) {
    // Written before becoming due: the GPU delivered it in time, the display lost it (cadence_watch.h).
    const std::int64_t due =
        frame.pts_us != kNoPts ? host_of(now, host_now, frame.pts_us) - lead_us : host_now;
    if (ready_seen_.before({frame.generation, frame.slot, frame.ready_value}, due)) ++stats_.dropped_ready;
    retire(frame);
    ++stats_.dropped;
  }
  if (!picked) return;
  if (current_) retire(*current_);
  take(*picked);
  fresh_ = true;
  last_fresh_host_us_ = host_now;
}

std::int64_t Session::host_of(const ClockSnapshot& now, std::int64_t host_now, std::int64_t pts_us) {
  return host_now + static_cast<std::int64_t>(std::llround(
                        static_cast<double>(pts_us - now.media_at(host_now)) / std::max(now.rate, 1e-6)));
}

std::optional<RingFrame> Session::pick(const ClockSnapshot& now, std::int64_t host_now,
                                       std::int64_t lead_us) {
  // A frame past the part of an ordered edition waits like one not written yet: the jump to the next part
  // drops it.
  const auto ready = [this, part_end_us = plan_.end_us()](const RingFrame& frame) {
    return content_us(frame) < part_end_us && screen_.ready(frame);
  };
  // The host instant where a frame's pts falls on the clock.
  const auto host_of = [&](const RingFrame& frame) { return Session::host_of(now, host_now, frame.pts_us); };
  std::optional<RingFrame> picked;
  const std::optional<core::VblankGrid> grid = config_.vsync_index ? screen_.vblank_grid() : std::nullopt;
  if (grid && grid->period_us > 0.0 && now.rate > 0.0) {
    // The vblank where the frame presented now will appear: the first after its render (and the compositor or
    // the queue), without the average vsync wait, which the rounding up already counts (otherwise the frame
    // would appear one vblank too early against the sound). The frame kept is the last one whose vblank
    // (rounded with hysteresis near the middle) is not after it.
    const double next =
        std::ceil(grid->index_of(static_cast<double>(host_now + appear_delay_us(display_period()))));
    picked = queue_.pick_by(
        [&](const RingFrame& frame) {
          return static_cast<double>(
                     vsync_picker_.pick(grid->index_of(static_cast<double>(host_of(frame))))) <= next;
        },
        late_, ready);
    // The position of the new frame on the measured grid sets the locked speed (core/phase_trim.h); the new
    // speed applies at the next round (follow_display).
    if (speed_locked_ && picked && picked->pts_us != kNoPts)
      phase_trim_.note(grid->index_of(static_cast<double>(host_of(*picked))), host_now);
  } else {
    picked = queue_.pick(now.media_at(host_now), lead_us, late_, ready);
  }
  target_host_us_ =
      config_.vsync_index && picked && picked->pts_us != kNoPts && now.rate > 0.0 ? host_of(*picked) : 0;
  return picked;
}

// --- Subtitles of the shown frame ---

Session::SubtitleLook Session::look_of(const subs::SubtitleFrame* frame) {
  if (frame == nullptr || !frame->atlas || frame->rects.empty()) return {};
  return SubtitleLook{.generation = frame->atlas->generation, .rects = frame->rects};
}

bool Session::same_look(const SubtitleLook& shown, const subs::SubtitleFrame* frame) {
  if (frame == nullptr || !frame->atlas || frame->rects.empty()) return shown.generation == 0;
  return shown.generation == frame->atlas->generation && std::ranges::equal(shown.rects, frame->rects);
}

std::int64_t Session::subtitle_time(std::int64_t host_now) const {
  const std::int64_t shown = held_subtitle_pts_.value_or(current_ ? content_us(*current_) : kNoPts);
  const ClockSnapshot now = clock_.snapshot();
  if (paused_ || prerolling_ || !now.valid || now.epoch != epoch_ || now.rate <= 0.0 || shown == kNoPts)
    return shown;
  return std::max(shown, now.media_at(host_now + appear_delay_us(display_period())));
}

Session::SubtitleTick Session::subtitles_now(std::int64_t host_now) {
  SubtitleTick tick;
  if (prerolling_) {
    tick.frame = subtitles_.held();
  } else if (current_) {
    tick.frame = subtitles_.for_pts(subtitle_time(host_now));
    tick.gap = tick.frame == nullptr && subtitles_.size() > 0;
    if (tick.frame != nullptr) {
      previous_line_us_ = tick.frame->previous_line_us;
      next_line_us_ = tick.frame->next_line_us;
    }
  }
  tick.changed = !same_look(shown_subtitles_, tick.frame);
  return tick;
}

// A frame held for more than one source period: subtitle requests continue on the source grid, and their
// reading follows the clock (never beyond the last request).
void Session::follow_subtitles(std::int64_t host_now, const UiFrame& ui) {
  place_subtitles(ui);
  if (fresh_) held_subtitle_pts_.reset();
  renew_outdated_subtitles();
  if (config_.subtitles && current_) request_changes(clock_.snapshot(), host_now);
  if (!config_.subtitles || !current_ || !subtitle_pts_ || config_.extra == nullptr) return;
  const std::int64_t period = config_.extra->source_period_us();
  if (period <= 0) return;
  const ClockSnapshot now = clock_.snapshot();
  if (!now.valid) return;
  const std::int64_t media = now.media_at(host_now);
  const std::int64_t shown_us = content_us(*current_);
  const std::uint32_t epoch = current_->epoch;
  int asked = 0;
  while (subtitle_requests_ < kMaxSubtitleRequests && asked < 4) {
    const std::optional<std::int64_t> last = subtitle_pts_;
    if (!last || media - *last < period) break;
    const std::int64_t next_us = *last + period;
    request_subtitles(next_us, epoch, std::nullopt);  // the picture is still
    if (subtitle_pts_ != next_us) break;              // refused: retried at the next round
    held_subtitle_pts_ = std::max(shown_us, std::min(media, next_us));
    ++asked;
  }
}

void Session::note_subtitle_change(std::optional<std::int64_t> change_us) {
  if (!change_us || *change_us <= change_asked_us_ || std::ranges::contains(subtitle_changes_, *change_us))
    return;
  subtitle_changes_.insert(std::ranges::upper_bound(subtitle_changes_, *change_us), *change_us);
  if (subtitle_changes_.size() > kMaxSubtitleChanges) subtitle_changes_.pop_back();  // the furthest one
}

// A line that starts between two frames (or during a held frame, or a struggling playback) appears at its
// instant: the answer for that instant waits in the queue, and subtitle_time takes it when the clock reaches
// it. The request keeps the source grid (subtitle_pts_) where it was.
void Session::request_changes(const ClockSnapshot& now, std::int64_t host_now) {
  if (!current_ || !now.valid || now.epoch != epoch_ || paused_ || prerolling_) return;
  const std::uint32_t epoch = current_->epoch;
  const std::int64_t horizon = now.media_at(host_now) + kSubtitleChangeLeadUs;
  while (!subtitle_changes_.empty() && subtitle_changes_.front() <= horizon &&
         subtitle_requests_ < kMaxSubtitleRequests) {
    const std::int64_t at_us = subtitle_changes_.front();
    const std::optional<std::int64_t> grid = subtitle_pts_;
    const std::size_t before = subtitle_requests_;
    request_subtitles(at_us, epoch, between_at(at_us));
    if (subtitle_requests_ == before) return;  // refused (mailbox full, minimised window): at the next round
    subtitle_changes_.erase(subtitle_changes_.begin());
    change_asked_us_ = at_us;
    if (grid) subtitle_pts_ = std::max(*grid, at_us);
  }
}

// --- Presentation round ---

bool Session::refresh_osd(std::int64_t host_now) {
  if (osd_at_us_ && host_now - *osd_at_us_ < kOsdPeriodUs) return false;
  std::vector<std::string> lines = osd_lines();
  const bool changed = lines != osd_;
  osd_ = std::move(lines);
  osd_at_us_ = host_now;
  return changed;
}

std::expected<std::optional<PresentRecord>, Refusal> Session::tick(std::int64_t host_now, const UiFrame& ui) {
  if (auto lost = screen_.device_lost()) return std::unexpected(std::move(*lost));  // restart, no freeze
  begin_tick(host_now, ui.input_at_us);
  retry_pending(host_now);
  measure_latency(host_now);
  retire_written();
  follow_display();
  choose(host_now);
  follow_subtitles(host_now, ui);
  const bool fresh = fresh_;
  bool osd_changed = refresh_osd(host_now);  // overlay_due can lift it
  const SubtitleTick subtitles = subtitles_now(host_now);
  const bool look_changed = subtitles.changed;
  const OutputSize size = screen_.size();
  // Presentation on demand: nothing has changed, the screen keeps the image (and in VRR, it follows the pace
  // of the frames instead of recomposing at each vsync, which leaves the GPU to the engines).
  const bool requested = std::exchange(present_requested_, false);
  const bool ui_changed = overlay_due(host_now, ui, osd_changed) || requested;
  std::string why;
  if (fresh) why += 'i';
  if (look_changed) why += 's';
  if (osd_changed) why += 'o';
  if (ui_changed) why += 'u';
  if (size != shown_size_) why += 't';
  // Fixed cadence: once the screen's period has elapsed (within half a millisecond, so as not to miss the
  // vsync), the image is presented again as it is.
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

  // Presentation refused (hidden window, swapchain to rebuild): the image is not on the screen, it is
  // presented again at the next round instead of being taken as displayed.
  if (!timing->presented) present_requested_ = true;
  shown_at(timing->presented ? timing->present_us : host_now);
  shown_ui_ = ui.draw != nullptr;
  if (look_changed) shown_subtitles_ = look_of(subtitles.frame);  // the rectangles copied here only
  shown_size_ = size;
  std::optional<PresentRecord> record;
  if (timing->presented) {
    const std::int64_t period = display_period();
    note_queue_wait(timing->acquire_us, period);
    stats_.subtitle_gaps += static_cast<std::int64_t>(subtitles.gap);
    const std::int64_t previous = stats_.last_new_present_us;
    count_presented(timing->render_us, timing->present_us, fresh, period);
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

// The start of a round: the frame moved forward by a step, the round's time, the held frame to recompute
// (refresh_held), and the oldest input that a recomposition shows, kept until the presentation that shows it.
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
  // The expected hold: the time already spent, plus what remains before the next frame (unknown: the floor).
  std::int64_t hold = host_now - shown_at_us_ + config_.vrr_floor_us;
  if (const RingFrame* head = queue_.first_of(epoch_); head != nullptr && head->pts_us != kNoPts) {
    const std::int64_t period = display_period();
    const std::int64_t lead_us = pick_lead_us(period);
    const auto media_wait = static_cast<double>(head->pts_us - lead_us - now.media_at(host_now));
    hold = host_now - shown_at_us_ + std::max<std::int64_t>(std::llround(media_wait / now.rate), 0);
  }
  // A hold below the floor is not presented again: the next frame, due but not yet written, appears as soon
  // as it is. floor_step_us then returns the hold itself, expired as soon as the frame is due: the
  // re-presentation would go out at once and hold the screen for a period, and the new frame, written right
  // after, would wait for the following refresh (measured in VRR at 165 Hz, 48 Hz floor: one new frame in two
  // re-presented, the screen held at 165 Hz, 12 ms instead of 7).
  const std::int64_t step = core::floor_step_us(hold, config_.vrr_floor_us, display_period());
  return step < hold ? step : 0;
}

std::int64_t Session::idle_wait_us(std::int64_t host_now) {
  constexpr std::int64_t kPollUs = 1'000;
  constexpr std::int64_t kIdleUs = 4'000;
  if (prerolling_) return kPollUs;
  const RingFrame* head = queue_.first_of(epoch_);
  if (head == nullptr) return kIdleUs;
  // Not written yet: the watcher wakes main when it is written, otherwise main samples it.
  if (!screen_.ready(*head)) return screen_.wakes_on_write() ? kIdleUs : kPollUs;
  const ClockSnapshot now = clock_.snapshot();
  if (!now.valid || now.epoch != epoch_ || now.rate <= 0.0 || head->pts_us == kNoPts) return kPollUs;
  const std::int64_t period = display_period();
  const std::int64_t lead_us = pick_lead_us(period);
  const auto media_wait = static_cast<double>(head->pts_us - lead_us - now.media_at(host_now));
  std::int64_t wait = std::llround(media_wait / now.rate) - kCadenceSlackUs;
  // By vblank number, the deadline is pick()'s: the frame becomes due when the vblank where a presentation
  // made now would appear goes past the one before its own. The pts threshold, different, would wake main
  // every millisecond until then.
  if (const std::optional<core::VblankGrid> grid = config_.vsync_index ? screen_.vblank_grid() : std::nullopt;
      grid && grid->period_us > 0.0) {
    const double head_host =
        static_cast<double>(host_now) + static_cast<double>(head->pts_us - now.media_at(host_now)) / now.rate;
    const std::int64_t k = vsync_picker_.peek(grid->index_of(head_host));
    wait = std::llround(grid->at(k - 1) - static_cast<double>(host_now + appear_delay_us(period))) + 1;
  }
  // Fixed cadence: the image is presented again at each screen period.
  if (config_.steady_cadence && config_.display_period_us > 0 && shown_once_)
    wait = std::min(wait, shown_at_us_ + config_.display_period_us - kCadenceSlackUs - host_now);
  if (const std::int64_t step = floor_step_us_now(host_now); step > 0)
    wait = std::min(wait, shown_at_us_ + step - kCadenceSlackUs - host_now);
  // Beyond 250 Hz, a millisecond at least would skip the deadline.
  return std::clamp(wait, std::min(kPollUs, period / 4), kIdleUs);
}

// --- Measurement and stop ---

std::int64_t Session::pacing_period_us() const {
  // A screen slower than the output skips frames by construction: its period counts.
  const std::int64_t nominal = config_.extra != nullptr ? config_.extra->output_period_us() : 0;
  return nominal > 0 ? std::max(nominal, display_period()) : 0;
}

void Session::count_presented(std::int64_t render_us, std::int64_t present_us, bool fresh,
                              std::int64_t period) {
  stats_.presented(render_us, present_us, fresh, period);
  if (config_.measure_after_us <= 0 || measure_restarted_) return;
  if (first_present_us_ == 0) first_present_us_ = present_us;
  if (present_us - first_present_us_ < config_.measure_after_us) return;
  measure_restarted_ = true;
  stats_.restart_measure();
}

void Session::pace(const RingFrame& frame, std::int64_t visible_us) {
  // The lag is only read during playback: while paused or before starting, the clock is frozen.
  const ClockSnapshot now = clock_.snapshot();
  const bool running = !paused_ && now.valid && now.epoch == epoch_ && frame.pts_us != kNoPts;
  // A slow passage of a variable-rate file is not late on the announced rate: its own dates say so.
  const std::int64_t nominal = pacing_period_us();
  const std::int64_t period = nominal > 0 ? std::max(nominal, frame.spacing_us) : 0;
  stats_.paced(frame.pts_us, running ? now.media_at(visible_us) - frame.pts_us : 0, period,
               frame.uninterpolated, frame.planned_gap_us);
}

void Session::end() {
  // At stop, the screen may wait for writes: everything is returned at once.
  for (const RingFrame& frame : queue_.take_all()) stages_.slot_free(screen_.retire(frame));
  for (const RingFrame& frame : unwritten_) stages_.slot_free(screen_.retire(frame));
  unwritten_.clear();
  unmeasured_.clear();
  if (current_) stages_.slot_free(screen_.retire(*current_));
  current_.reset();
  subtitles_.clear();
  for (const std::string& line : refusal_lines_.take_counts()) log_channel("app")->warn("{}", line);
  media::write_ffmpeg_counts();
  stages_.quit();
}

}  // namespace kirari::app::play
