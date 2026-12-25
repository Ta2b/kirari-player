// Wiring of the playback threads as seen from the main thread: the contract is in wiring.h.
#include "app/play/player/wiring.h"

#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "app/play/session/subtitle_lead.h"
#include "core/log.h"
#include "core/saturated.h"
#include "core/timestamp_jump.h"

namespace kirari::app::play {

// --- Host clock ---

ClockSnapshot HostClock::snapshot() const {
  const std::scoped_lock lock(mutex_);
  return snapshot_;
}

void HostClock::start(std::uint32_t epoch, std::int64_t media_us, std::int64_t host_us, bool keep_position) {
  const std::scoped_lock lock(mutex_);
  if (keep_position && snapshot_.valid && snapshot_.epoch == epoch) media_us = snapshot_.media_at(host_us);
  snapshot_ = {.media_us = media_us, .host_us = host_us, .rate = rate_, .epoch = epoch, .valid = true};
  held_ = false;
}

void HostClock::hold(std::uint32_t epoch, std::int64_t media_us, std::int64_t host_us, bool keep_position) {
  const std::scoped_lock lock(mutex_);
  if (keep_position && snapshot_.valid && snapshot_.epoch == epoch) media_us = snapshot_.media_at(host_us);
  snapshot_ = {.media_us = media_us, .host_us = host_us, .rate = 0.0, .epoch = epoch, .valid = true};
  held_ = true;
}

bool HostClock::release(std::int64_t host_us) {
  const std::scoped_lock lock(mutex_);
  if (!held_) return false;
  held_ = false;
  snapshot_.host_us = host_us;
  snapshot_.rate = rate_;
  return true;
}

void HostClock::set_rate(double rate, std::int64_t host_us) {
  const std::scoped_lock lock(mutex_);
  rate_ = rate;
  if (!snapshot_.valid || snapshot_.rate == 0.0) return;  // stopped: the speed holds at the start
  snapshot_ = {.media_us = snapshot_.media_at(host_us),
               .host_us = host_us,
               .rate = rate,
               .epoch = snapshot_.epoch,
               .valid = true};
}

void HostClock::adopt(const ClockSnapshot& from, bool running, std::int64_t host_us) {
  const std::scoped_lock lock(mutex_);
  held_ = false;
  if (!from.valid) {
    snapshot_ = {.epoch = from.epoch, .valid = false};
    return;
  }
  snapshot_ = {.media_us = from.media_at(host_us),
               .host_us = host_us,
               .rate = running ? rate_ : 0.0,
               .epoch = from.epoch,
               .valid = true};
}

void HostClock::pause(std::int64_t host_us) {
  const std::scoped_lock lock(mutex_);
  held_ = false;
  if (!snapshot_.valid) return;
  snapshot_ = {.media_us = snapshot_.media_at(host_us),
               .host_us = host_us,
               .rate = 0.0,
               .epoch = snapshot_.epoch,
               .valid = true};
}

void HostClock::flush(std::uint32_t epoch) {
  const std::scoped_lock lock(mutex_);
  held_ = false;
  snapshot_ = {.epoch = epoch, .valid = false};
}

// --- Mail to main ---

void MainMail::end_of_stream(std::uint32_t epoch, const media::ReadExtent& read) {
  if (audio_ != nullptr) audio_->post(audio::EndOfStream{.epoch = epoch});
  if (video_ != nullptr) video_->post(StreamEnd{.epoch = epoch});
  if (!inbox_.try_push(StreamEnded{.epoch = epoch, .read = read}))
    log_channel("app")->warn("end of stream {} lost, inbox full", epoch);
}

void MainMail::failed(const Refusal& refusal) {
  // The source says itself whether it goes on (seek refused, Flush ignored, rest of the file unreadable
  // treated as its end); any other refusal stops it, and playback with it.
  report("source", refusal, !refusal.recoverable);
}

void MainMail::held_back(bool on) {
  held_back_since_us_.store(on ? host_now_us() : kNoPts);
}

std::int64_t MainMail::source_held_back_us(std::int64_t host_us) const {
  const std::int64_t since = held_back_since_us_.load();
  return since == kNoPts ? 0 : host_us - since;
}

void MainMail::reading_file(bool on) {
  reading_since_us_.store(on ? host_now_us() : kNoPts);
}

std::int64_t MainMail::file_wait_us(std::int64_t host_us) const {
  const std::int64_t since = reading_since_us_.load();
  return since == kNoPts ? 0 : host_us - since;
}

ThreadReport MainMail::reporter(std::string stage) {
  return ThreadReport([this, stage = std::move(stage)](const Refusal& refusal) {
    report(stage, refusal, refusal.code == RefusalCode::ThreadFailed || is_fatal_stage_key(refusal.key));
  });
}

void MainMail::report(std::string stage, const Refusal& refusal, bool fatal) {
  // A fatal refusal has its reserved slot: it stops playback even behind 64 refusals.
  if (!inbox_.try_push(StageRefusal{.stage = stage, .refusal = refusal, .fatal = fatal}, fatal))
    log_channel("app")->warn("{}: refusal lost, inbox full: {}", stage, refusal.detail);
}

// --- Orders to the threads ---

// The source stops at each frame while playback runs, for one frame at most: beyond, nobody takes them.
constexpr std::int64_t kSourceStuckUs = 80'000;

bool ThreadStages::flush(std::uint32_t epoch) {
  flushed_epoch_ = epoch;
  // Audio gets a new chance at this epoch, unless the screen leads. Nothing is forgotten before audio has
  // received its order; a refused send (full mailbox) is redone at the next Flush.
  if (audio_lost_) {
    const bool give_back = !host_must_lead(speed_, false, audio_delay_us_) && links_.audio != nullptr &&
                           links_.lead != nullptr && links_.lead->host_leads();
    if (give_back) {
      if (links_.audio->post(audio::SyncTo{})) {
        links_.host_clock->set_rate(1.0, host_now_us());
        links_.lead->lead_with_host(false);
        audio_lost_ = false;
        master_pending_ = false;
      }
    } else if (!master_pending_ || links_.audio == nullptr ||
               links_.audio->post(audio::SyncTo{.master = links_.host_clock})) {
      audio_lost_ = false;  // the screen leads: audio follows the host clock, which told it so
      master_pending_ = false;
    }
  }
  bool sent = links_.source->try_push(Flush{.epoch = epoch});
  sent = links_.video->post(Flush{.epoch = epoch}) && sent;
  if (links_.audio != nullptr) sent = links_.audio->post(Flush{.epoch = epoch}) && sent;
  links_.host_clock->flush(epoch);
  if (links_.subs) sent = links_.subs->try_push(Flush{.epoch = epoch}) && sent;
  return sent;
}

bool ThreadStages::seek(const cmd::Seek& seek) {
  if (links_.subs_lead != nullptr) links_.subs_lead->seek(seek.target_us);
  return links_.source->try_push(Command{seek});
}

// The host clock follows play and pause even when audio leads: it is ready to lead in turn. It starts before
// audio, which aligns to it as soon as it resumes when the screen leads. Not after a long pause: audio opens
// its device again, and what it would be late by would be cut from the sound (AudioPlayer::follow). The clock
// then waits for it, as master audio makes the image wait.
bool ThreadStages::play(std::uint32_t epoch, std::int64_t media_us) {
  playing_ = true;
  const bool host_leads_audio = links_.lead != nullptr && links_.lead->host_leads();
  if (host_leads_audio && links_.audio != nullptr && links_.audio->device_released()) {
    links_.host_clock->hold(epoch, media_us, host_now_us(), true);
  } else {
    links_.host_clock->start(epoch, media_us, host_now_us(), host_leads_audio);
  }
  return links_.audio == nullptr || links_.audio->post(Command{cmd::Play{}});
}

bool ThreadStages::pause() {
  playing_ = false;
  links_.host_clock->pause(host_now_us());
  return links_.audio == nullptr || links_.audio->post(Command{cmd::Pause{}});
}

// Speed 1: no alignment to the screen, audio leads (if there is any). Another speed: the host clock takes the
// audio's position, at this speed, then audio follows it (audio::SyncTo).
bool ThreadStages::set_speed(double speed) {
  const std::int64_t now = host_now_us();
  const bool host_leads = host_must_lead(speed, audio_lost_, audio_delay_us_);
  if (links_.audio == nullptr || links_.lead == nullptr || links_.lead->host_leads() == host_leads) {
    links_.host_clock->set_rate(speed, now);
    speed_ = speed;
    return true;
  }
  if (host_leads) {
    const ClockSnapshot audio = links_.lead->snapshot();  // audio, which still leads
    links_.host_clock->set_rate(speed, now);
    links_.host_clock->adopt(audio, playing_, now);
    if (!links_.audio->post(audio::SyncTo{.master = links_.host_clock})) return false;
  } else {
    if (!links_.audio->post(audio::SyncTo{})) return false;
    links_.host_clock->set_rate(1.0, now);
  }
  links_.lead->lead_with_host(host_leads);
  speed_ = speed;
  return true;
}

bool ThreadStages::audio_lost(std::uint32_t epoch, std::int64_t media_us) {
  if (links_.audio == nullptr || links_.lead == nullptr || !playing_) return false;
  if (links_.lead->host_leads()) return links_.host_clock->release(host_now_us());  // held by play()
  links_.host_clock->start(epoch, media_us, host_now_us());
  // Audio, if it comes back, aligns to the host clock (silence or trimming) instead of leading it. The frame
  // does not stop with audio: the host leads at once. A refused order is redone at the next Flush.
  master_pending_ = !links_.audio->post(audio::SyncTo{.master = links_.host_clock});
  links_.lead->lead_with_host(true);
  audio_lost_ = true;
  return true;
}

// Without a sound, a jump and an image held on purpose look the same: the timestamps are played as they are.
bool ThreadStages::follow_jump(std::uint32_t epoch, std::int64_t shown_end_us, std::int64_t next_us) {
  if (links_.audio_bridge == nullptr || links_.lead == nullptr || !links_.lead->host_leads()) return false;
  const std::int64_t now = host_now_us();
  const ClockSnapshot clock = links_.host_clock->snapshot();
  if (!clock.valid || clock.epoch != epoch || clock.rate <= 0.0) return false;
  // In the packets' time: their sound is heard audio_delay_us_ later.
  const auto of_sound = [delay_us = audio_delay_us_](std::int64_t us) {
    return add_saturated(us, -delay_us);
  };
  const std::optional<std::int64_t> sound_us =
      core::clock_after_jump(of_sound(clock.media_at(now)), of_sound(shown_end_us), of_sound(next_us),
                             links_.audio_bridge->jumps(epoch));
  if (!sound_us) return false;
  const std::int64_t to_us = add_saturated(*sound_us, audio_delay_us_);
  log_channel("app")->info("timestamps jump from {} to {} ms: the clock follows", shown_end_us / 1000,
                           to_us / 1000);
  links_.host_clock->start(epoch, to_us, now);
  // The silence queued while the sound waited goes away; a refused order only costs its length of sound.
  if (links_.audio->post(audio::SyncTo{.master = links_.host_clock})) master_pending_ = false;
  return true;
}

bool ThreadStages::sound_exhausted() const {
  if (links_.audio == nullptr) return false;
  return links_.audio->output_lost() ||
         (links_.mail->source_held_back_us(host_now_us()) >= kSourceStuckUs && links_.audio->dry());
}

bool ThreadStages::request_subtitles(const subs::RenderRequest& request) {
  if (links_.subs_lead != nullptr) links_.subs_lead->follow(request.pts_us, request.delay_us);
  return links_.subs && links_.subs->try_push(subs::RenderRequest{request});
}

void ThreadStages::find_next_line(std::int64_t pts_us, std::int64_t delay_us) {
  if (links_.subs_lead != nullptr) links_.subs_lead->find_next_line(pts_us, delay_us);
}

bool ThreadStages::audio(const Command& command) {
  if (const auto* delay = std::get_if<cmd::SetAudioDelay>(&command)) {
    const bool before = host_must_lead(speed_, audio_lost_, audio_delay_us_);
    audio_delay_us_ = delay->delay_us;
    // The delay changes who must lead: the switch happens like that of a speed change, before the delay
    // reaches audio (it then realigns to the leading clock).
    if (host_must_lead(speed_, audio_lost_, audio_delay_us_) != before) set_speed(speed_);
  }
  return links_.audio == nullptr || links_.audio->post(Command{command});
}

void ThreadStages::quit() {
  std::ignore = links_.source->try_push(Command{cmd::Quit{}});  // full mailbox: the jthread's stop is enough
  links_.video->post(Command{cmd::Quit{}});
  if (links_.audio != nullptr) links_.audio->post(Command{cmd::Quit{}});
  if (links_.subs) std::ignore = links_.subs->try_push(Command{cmd::Quit{}});
}

}  // namespace kirari::app::play
