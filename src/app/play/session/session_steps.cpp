// The session outside the frame choice: resume, frame stepping, clock guard and end of playback; the contract
// is in session.h.
#include <algorithm>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/session/session.h"

namespace kirari::app::play {
namespace {

// End of stream: nothing has arrived for this long, playback is over (if the clock has passed the end).
constexpr std::int64_t kEndGraceUs = 1'000'000;
// At most this long after the last new frame, even if the clock has not reached the announced duration.
constexpr std::int64_t kEndWaitMaxUs = 60'000'000;
// Everything read ends this far before the announced duration: the file is cut. Under it, an end card without
// a duration of its own, or a track the player does not read.
constexpr std::int64_t kMissingTailUs = 10'000'000;
// Frames have been waiting for the audio clock for 1.5 s (Session::audio_stall_grace_us_): the host clock
// takes over. After a first loss, the delay is shorter: the track is probably unreadable.
constexpr std::int64_t kAudioStallRepeatUs = 400'000;
// refresh_held: the time without another change before recomputing the held frame.
constexpr std::int64_t kHeldRefreshUs = 150'000;
constexpr std::int64_t kAssumedFramePeriodUs = 41'667;  // a source frame at 24 fps, for want of better

}  // namespace

void Session::resume() {
  if (!paused_) return;
  paused_ = false;
  stats_.hold(false);
  // Steps taken from the queue did not move the audio, which stayed paused. Playback restarts with an exact
  // seek on the shown frame, as after a step back.
  if (std::exchange(stepped_in_queue_, false) && !prerolling_ && current_ && current_->pts_us != kNoPts) {
    seek_to(shown_target_us(), true);
    return;
  }
  if (prerolling_ || start_pts_ || !current_) return;
  // The clock restarts from where it froze, and not from the pts of the shown frame, chosen up to half a
  // period and the display delay ahead: the leading host clock would jump from −24 to +18 ms at each resume,
  // and the audio would catch up the gap in about fifteen seconds. After a seek made while paused, the clock
  // is not from this epoch: the frame's pts.
  const ClockSnapshot frozen = clock_.snapshot();
  const bool held = frozen.valid && frozen.epoch == epoch_ && frozen.rate == 0.0;
  const std::int64_t shown = current_->pts_us != kNoPts ? current_->pts_us : 0;  // untimed: like the start
  send_play(epoch_, held ? frozen.media_us : shown);
}

// While paused, the held frame recomputed by the chain with the current settings (Session::refresh_held).
void Session::refresh_held(std::int64_t host_now, bool chain) {
  present_requested_ = true;
  if (!paused_ || !current_ || current_->pts_us == kNoPts) return;
  if (!chain && !current_->graded && !current_->debanded) return;
  refresh_at_us_ = host_now + kHeldRefreshUs;
}

void Session::refresh_due(std::int64_t host_now) {
  if (!refresh_at_us_ || host_now < *refresh_at_us_) return;
  refresh_at_us_.reset();
  if (!paused_ || !current_ || current_->pts_us == kNoPts) return;
  seek_to(shown_target_us(), true);
}

// Frame stepping: while paused, an exact seek of one source frame. The seek starts from the targeted
// position, so presses close together move forward accordingly. Forward, the next frame already in the queue,
// without a seek.
void Session::step_frame(int direction) {
  if (!paused_) command(cmd::Pause{});
  if (direction > 0 && step_from_queue()) return;
  const std::int64_t period = source_period();
  // The target is the middle of the neighbouring frame, not its start: pts rounded to the microsecond (23.976
  // fps) do not make the exact seek land two frames further. A pending target is already a middle.
  std::int64_t base = 0;
  int hop = direction;
  if (pending_seek_us_) {
    base = *pending_seek_us_ - period / 2;
  } else if (current_ && current_->pts_us != kNoPts) {
    // From an interpolated frame, the step starts from its left source: otherwise the target would land one
    // source further (t = 1/2 + one and a half periods: the source after the next).
    base = shown_source_us();
    // Backward, the previous frame is that left source itself, shown just before.
    if (direction < 0 && current_->t_num > 0) hop = 0;
    // The previous step fell back into the shown frame (it lasts longer than the average period, in VFR); the
    // next one starts from its target, otherwise nothing would ever move.
    if (direction > 0 && last_step_ && last_step_->from_pts_us == base)
      base = std::max(base, last_step_->target_us - period / 2);
  }
  const std::int64_t target = std::max<std::int64_t>(base + hop * period + period / 2, 0);
  const std::optional<std::int64_t> from =
      current_ ? std::optional(content_us(*current_)) : std::optional<std::int64_t>();
  seek_to(target, true);
  if (direction > 0 && from) last_step_ = StepMark{*from, target};
}

bool Session::step_from_queue() {
  if (pending_seek_us_ || prerolling_ || !current_ || current_->pts_us == kNoPts) return false;
  const std::int64_t period = source_period();
  const RingFrame shown = *current_;
  // The next source (t = 0), at most one and a quarter periods further; the interpolated frames in between
  // are skipped. It and those before must be written, otherwise the exact seek gives it.
  const auto ready = [this](const RingFrame& f) { return screen_.ready(f); };
  const std::int64_t shown_us = content_us(shown);
  const RingFrame* source =
      queue_.written_source_after(epoch_, shown_us, shown_us + period + period / 4, ready);
  if (source == nullptr) return false;
  late_.clear();
  const std::optional<RingFrame> next = queue_.pick(source->pts_us, 0, late_, ready);
  for (const RingFrame& frame : late_) retire(frame);
  late_.clear();
  if (!next) return false;
  retire(shown);
  current_ = next;
  target_host_us_ = 0;       // the previous frame's target date does not hold for this one
  stepped_ = true;           // shown at the next round
  stepped_in_queue_ = true;  // the audio stayed paused: the resume realigns it
  return true;
}

// Frames are waiting for a clock that is not running: the master audio no longer supplies it (unreadable
// track, gap, late start, end before the video). After the delay, the host clock leads and the video
// restarts; otherwise it would stay frozen, the source blocked on the held frame.
void Session::watch_clock(const ClockSnapshot& now, std::int64_t host_now) {
  const bool running = now.valid && now.epoch == epoch_ && now.rate != 0.0;
  if (running || paused_ || current_ == std::nullopt || queue_.first_of(epoch_) == nullptr) {
    clock_stalled_since_us_.reset();
    return;
  }
  if (!clock_stalled_since_us_) {
    clock_stalled_since_us_ = host_now;
    return;
  }
  // Where the track is silent (gap, late start, end before the video), the frame waits for a sound the source
  // only reads once the frame has left: the host clock leads at once and without a message, nothing failed.
  const bool silent = stages_.sound_exhausted();
  if (!silent && host_now - *clock_stalled_since_us_ < audio_stall_grace_us_) return;
  clock_stalled_since_us_.reset();
  if (!stages_.audio_lost(epoch_, current_->pts_us) || silent) return;
  audio_stall_grace_us_ = kAudioStallRepeatUs;  // the audio has already failed: faster next time
  on_refusal({.stage = "main",
              .refusal = {RefusalCode::DeviceUnavailable, i18n::tr("audio missing: the display clock leads")},
              .fatal = false});
}

void Session::check_end(std::int64_t host_now) {
  if (playing_since_us_) {
    const std::int64_t played = host_now - *playing_since_us_;
    // --seconds reached: a requested stop, without the next episode.
    if (config_.stop_after_us > 0 && played >= config_.stop_after_us) finished_ = quit_ = true;
    if (config_.fullscreen_after_us > 0 && !fullscreen_done_ && played >= config_.fullscreen_after_us) {
      screen_.set_fullscreen(true);
      fullscreen_done_ = true;
    }
  }
  if (plan_.active() && current_ && current_->epoch == epoch_ && current_->pts_us != kNoPts) {
    const EditionPlan::Step step = plan_.shown(current_->pts_us, pacing_period_us());
    if (const auto* jump = std::get_if<EditionPlan::Jump>(&step)) {
      plan_jump_ = true;
      seek_to(jump->to_us, true);
      plan_jump_ = false;
    } else if (std::holds_alternative<EditionPlan::End>(step)) {
      finished_ = true;
    }
  }
  if (stream_ended_ && !paused_ && queue_.empty() && stages_.idle() &&
      host_now - last_fresh_host_us_ > kEndGraceUs && media_over(host_now)) {
    finished_ = true;
  }
}

// The end falls when the clock has passed the last frame (its pts and its duration) and the file's duration,
// which covers a sound longer than the video or an end card held for several seconds. A file that stops well
// before it ends with what it holds, and one the source gave up with the sound already read: nothing else is
// coming. Clock
// stopped or from another epoch: the one-second grace is enough. A wrong announced duration does not hold
// back the end for more than kEndWaitMaxUs.
bool Session::media_over(std::int64_t host_now) const {
  if (host_now - last_fresh_host_us_ > kEndWaitMaxUs) return true;
  const ClockSnapshot now = clock_.snapshot();
  if (!now.valid || now.epoch != epoch_ || now.rate <= 0.0 || !current_ || current_->pts_us == kNoPts)
    return true;
  std::int64_t end_us = current_->pts_us + source_period();
  if (failure_from_read_) {
    end_us = std::max(end_us, read_.played_us);
  } else if (stops_short_of(config_.duration_us)) {
    end_us = std::max(end_us, read_.all_us);
  } else if (!plan_.active()) {
    // An ordered edition (EditionPlan) has its own end; the file's duration does not hold there.
    end_us = std::max(end_us, config_.duration_us);
  }
  return now.media_at(host_now) >= end_us;
}

// The file's duration covers a line of subtitles in full, one left open far past the end included: the
// lengths of the picture and the sound decide when the file gives them.
std::optional<std::int64_t> Session::cut_short_at() const {
  std::int64_t whole_us = config_.duration_us;
  if (config_.played_duration_us > 0) whole_us = std::min(whole_us, config_.played_duration_us);
  return stops_short_of(whole_us) ? std::optional(read_.played_us) : std::nullopt;
}

bool Session::stops_short_of(std::int64_t duration_us) const {
  return stream_ended_ && !failure_from_read_ && !plan_.active() && duration_us > 0 &&
         read_.played_us != kNoPts && read_.all_us < duration_us - kMissingTailUs;
}

// The start of the source on screen, the left one of an interpolated frame; 0 without a timed frame.
std::int64_t Session::shown_source_us() const {
  if (!current_ || current_->pts_us == kNoPts) return 0;
  const std::int64_t shown = content_us(*current_);
  if (current_->t_num <= 0 || current_->t_den <= 0) return shown;
  return shown - (source_period() * current_->t_num / current_->t_den);
}

// The middle of the source: at its start, a timestamp rounded to the millisecond would give back the source
// before it.
std::int64_t Session::shown_target_us() const {
  if (pending_seek_us_) return *pending_seek_us_;
  if (!current_ || current_->pts_us == kNoPts) return 0;
  return std::max<std::int64_t>(shown_source_us() + (source_period() / 2), 0);
}

std::int64_t Session::source_period() const {
  const std::int64_t period = config_.extra != nullptr ? config_.extra->source_period_us() : 0;
  return period > 0 ? period : kAssumedFramePeriodUs;
}

}  // namespace kirari::app::play
