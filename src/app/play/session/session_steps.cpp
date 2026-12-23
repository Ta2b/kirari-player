// The session outside the frame choice: resume, frame stepping, clock guard and end of playback; the contract
// is in session.h.
#include <algorithm>
#include <utility>

#include "app/play/i18n/i18n.h"
#include "app/play/session/session.h"
#include "core/saturated.h"
#include "core/timestamp_jump.h"

namespace kirari::app::play {
namespace {

// End of stream: nothing has arrived for this long, playback is over (if the clock has passed the end).
constexpr std::int64_t kEndGraceUs = 1'000'000;
// This long after the last new frame, the announced duration no longer counts.
constexpr std::int64_t kEndWaitMaxUs = 60'000'000;
// How long the end waits for the sound to restart the clock after a resume: a device given back during a long
// pause can take more than a second to open again (a wireless headset).
constexpr std::int64_t kResumeWaitUs = 5'000'000;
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
  resumed_at_us_ = last_tick_us_;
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
  const RingFrame shown = *current_;
  // The interpolated frames in between are skipped. Not in the queue, or not written yet: the exact seek
  // gives the source.
  const auto ready = [this](const RingFrame& f) { return screen_.ready(f); };
  const RingFrame* source = queue_.source_after(epoch_, shown, source_period(), ready);
  if (source == nullptr) return false;
  late_.clear();
  const std::optional<RingFrame> next = queue_.pick(source->pts_us, 0, late_, ready);
  for (const RingFrame& frame : late_) retire(frame);
  late_.clear();
  if (!next) return false;
  retire(shown);
  take(*next);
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
  // Without an audio output too: audio has said so itself.
  const bool silent = stages_.sound_exhausted();
  if (!silent && host_now - *clock_stalled_since_us_ < audio_stall_grace_us_) return;
  clock_stalled_since_us_.reset();
  if (!stages_.audio_lost(epoch_, current_->pts_us) || silent) return;
  audio_stall_grace_us_ = kAudioStallRepeatUs;  // the audio has already failed: faster next time
  on_refusal({.stage = "main",
              .refusal = {RefusalCode::DeviceUnavailable, i18n::tr("audio missing: the display clock leads")},
              .fatal = false});
}

// The timestamps of the file jump after the frame on screen: a leading host clock would live through the gap,
// the picture frozen and the sound mute. True: it went to the other side.
bool Session::follow_jump() {
  const RingFrame* next = queue_.first_of(epoch_);
  if (!current_ || current_->pts_us == kNoPts || next == nullptr || next->pts_us == kNoPts ||
      !core::jumps(current_->pts_us, next->pts_us) || content_us(*next) >= plan_.end_us() ||
      !screen_.ready(*next))
    return false;
  if (!stages_.follow_jump(epoch_, add_saturated(current_->pts_us, source_period()), next->pts_us))
    return false;
  phase_trim_.reset();  // like a seek: the clock restarts at an arbitrary phase of the vblank grid
  return true;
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
    follow_plan(plan_.shown(content_us(*current_), source_period()));
    // The part's last frame never came: its end falls when the clock passes it.
    const ClockSnapshot now = clock_.snapshot();
    if (now.valid && now.epoch == epoch_ && now.rate > 0.0 && !paused_ &&
        now.media_at(host_now) >= plan_.end_us())
      follow_plan(plan_.over());
  }
  if (starts_over(host_now)) {
    started_over_ = true;
    return restart({.target_us = read_.restarts_us, .read_on = true});
  }
  if (stream_ended_ && !paused_ && queue_.empty() && stages_.idle() &&
      host_now - last_fresh_host_us_ > kEndGraceUs && media_over(host_now)) {
    if (failure_) {
      finished_ = true;
    } else {
      follow_plan(plan_.over());  // the end of the file is not that of an ordered edition
    }
  }
}

bool Session::starts_over(std::int64_t host_now) const {
  if (!stream_ended_ || read_.restarts_us == kNoPts || plan_.active()) return false;
  if (!queue_.empty() || !stages_.idle()) return false;
  // A clock that does not run: not started yet by the frame just shown, or by none at all, a seek having
  // landed past the last one.
  const ClockSnapshot now = clock_.snapshot();
  const bool runs = now.valid && now.epoch == epoch_ && now.rate > 0.0;
  if (!runs && host_now - last_fresh_host_us_ <= kEndGraceUs) return false;
  return prerolling_ || (!paused_ && media_over(host_now));
}

void Session::follow_plan(const EditionPlan::Step& step) {
  if (const auto* jump = std::get_if<EditionPlan::Jump>(&step)) {
    plan_jump_ = true;
    seek_to(jump->to_us, true);
    plan_jump_ = false;
  } else if (std::holds_alternative<EditionPlan::End>(step)) {
    finished_ = true;
  }
}

// The end falls when the clock has passed the last frame (its pts and its duration) and the file's duration,
// which covers a sound longer than the video or an end card held for several seconds. A file that stops well
// before it ends with what it holds, and one the source gave up with the sound already read: nothing else is
// coming. Clock from another epoch: the one-second grace is enough. Stopped before the end: just after a
// resume, the sound has not restarted it yet; otherwise, the grace is enough too. Without a new frame for
// kEndWaitMaxUs, only a sound still playing holds back the end: neither a wrong announced duration nor a line
// of subtitles.
bool Session::media_over(std::int64_t host_now) const {
  const ClockSnapshot now = clock_.snapshot();
  if (!now.valid || now.epoch != epoch_ || !current_ || current_->pts_us == kNoPts) return true;
  const bool resuming = resumed_at_us_ && host_now - *resumed_at_us_ <= kResumeWaitUs;
  if (now.rate <= 0.0 && !resuming) return true;
  std::int64_t end_us = current_->pts_us + source_period();
  if (failure_from_read_ || read_.restarts_us != kNoPts) {
    end_us = std::max(end_us, read_.played_us);
  } else {
    // In an ordered edition, a part ends before the file does.
    const std::int64_t file_end_us =
        started_over_ || read_.stops_short_of(config_.duration_us) ? read_.all_us : config_.duration_us;
    end_us = std::max(end_us, std::min(file_end_us, plan_.end_us()));
  }
  if (host_now - last_fresh_host_us_ > kEndWaitMaxUs) end_us = std::min(end_us, read_.played_us);
  return now.media_at(host_now) >= end_us;
}

std::optional<std::int64_t> Session::cut_short_at() const {
  return read_whole() ? read_.cut_short_at(config_.duration_us, config_.played_duration_us) : std::nullopt;
}

bool Session::read_whole() const {
  return stream_ended_ && !failure_from_read_ && !plan_.active() && !started_over_;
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

std::int64_t Session::kept_target_us() const {
  const bool placed = pending_seek_us_ || (current_ && current_->pts_us != kNoPts);
  return placed ? shown_target_us() : kNoPts;
}

std::int64_t Session::source_period() const {
  const std::int64_t period = config_.extra != nullptr ? config_.extra->source_period_us() : 0;
  return period > 0 ? period : kAssumedFramePeriodUs;
}

}  // namespace kirari::app::play
