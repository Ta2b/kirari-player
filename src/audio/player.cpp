// Audio thread logic (player.h): received messages, filling the device queue, published clock (PLL,
// core/clock_pll.h) or followed when the host leads, output lost and found again.
#include "audio/player.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <iterator>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <spdlog/spdlog.h>

extern "C" {
#include <libavutil/common.h>
}

#include "audio/converter.h"
#include "audio/log.h"
#include "core/clock.h"
#include "core/timestamp_jump.h"
#include "core/types.h"

namespace kirari::audio {

// --- Configuration bounds ---

namespace {

constexpr std::int64_t kMinQueueTargetUs = 20'000;
constexpr std::int64_t kMaxQueueTargetUs = 2'000'000;
constexpr std::int64_t kMinResyncUs = 10'000;
constexpr std::int64_t kMaxResyncUs = 1'000'000;
// A gap in the audio timestamps, under audio master, is filled with a dated silence: the clock advances at
// the sound's pace instead of jumping, and the image shows the gap. Under the threshold, packet jitter;
// beyond core::kMaxPlayedGapUs, an intended jump in the stream (program change) that the clock follows.
constexpr std::int64_t kGapFillUs = 100'000;
// After a packet the decoder refused, the gap is that packet and not jitter: a FLAC frame lasts 85 ms.
constexpr std::int64_t kLostGapFillUs = 10'000;
// Three refused blocks in a row: a dead device, not a hiccup.
constexpr int kPushFailuresBeforeLoss = 3;

bool positive(double value) {
  return std::isfinite(value) && value > 0.0;
}

}  // namespace

std::expected<PlayerConfig, Refusal> checked(const PlayerConfig& config) {
  if (config.queue_target_us < kMinQueueTargetUs || config.queue_target_us > kMaxQueueTargetUs) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("audio.queue_target_us = {}, expected {} to {}", config.queue_target_us,
                              kMinQueueTargetUs, kMaxQueueTargetUs));
  }
  if (config.reopen_retry_us < 0) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("audio.reopen_retry_us = {}, expected positive", config.reopen_retry_us));
  }
  if (config.pause_release_us < 0) {
    return refuse(RefusalCode::FieldOutOfRange,
                  std::format("audio.pause_release_us = {}, expected positive", config.pause_release_us));
  }
  if (config.resync_us < kMinResyncUs || config.resync_us > kMaxResyncUs) {
    return refuse(RefusalCode::FieldOutOfRange, std::format("audio.resync_us = {}, expected {} to {}",
                                                            config.resync_us, kMinResyncUs, kMaxResyncUs));
  }
  const DriftGains& gains = config.drift;
  if (!positive(gains.proportional) || !positive(gains.integral) || !positive(gains.smoothing_s)) {
    return refuse(RefusalCode::FieldOutOfRange, "audio.drift: positive gains and time constant expected");
  }
  return config;
}

// --- Received messages ---

AudioPlayer::AudioPlayer(std::unique_ptr<AudioOutput> output, const PlayerConfig& config, PlayerEvents events)
    : output_(std::move(output)),
      config_(config),
      events_(std::move(events)),
      log_(make_logger()),
      clock_(std::make_shared<AudioClock>()),
      regulator_(config.drift) {
  // No output opened at launch. Same state as for a removed device: playback continues without sound, on the
  // host clock, and the output is reopened in due time.
  if (!output_->ready()) {
    lose_output(Refusal{RefusalCode::AudioDeviceUnavailable, "no audio output opened at startup"});
  } else {
    if (output_->on_fallback()) log_->info("chosen audio device missing: sound on the system output");
    follow_device_delay();
    hold_paused();
  }
}

AudioPlayer::~AudioPlayer() = default;

void AudioPlayer::handle(AudioPacket&& packet) {
  if (packet.epoch < epoch_) {  // leftover from before a seek
    release(1);
    return;
  }
  if (packet.epoch > epoch_) start_epoch(packet.epoch);  // its packets got ahead of the Flush
  if (packet.discard_before_us) trim_before_us_ = packet.discard_before_us;
  held_.push_back(std::move(packet));
  pump();
}

void AudioPlayer::handle(const AudioTrack& track) {
  if (track.from_epoch > epoch_) {  // the old track finishes its epoch; this one opens with its own
    pending_track_ = track;
    return;
  }
  pending_track_.reset();
  track_ = track;
  open_decoder(track);
  pump();
}

// The decoder returns the device's channels: libswresample mixes a 5.1 or 7.1 source down to stereo, without
// other processing.
void AudioPlayer::open_decoder(const AudioTrack& track) {
  const PcmFormat wanted{.sample_rate = output_->format().sample_rate,
                         .channels = output_->format().channels};
  auto decoder = AudioDecoder::open(track.codec, wanted);
  if (!decoder) {
    decoder_.reset();
    decoder.error().recoverable = true;  // the video goes on without sound: told on screen
    report(decoder.error());
    return;
  }
  decoder_ = std::move(*decoder);
  decoder_->set_speed(speed_);
  log_->info("track \"{}\" ({} Hz, {} channels) to {} Hz, {} channels", track.codec.codec,
             track.codec.sample_rate, track.codec.channels, wanted.sample_rate, wanted.channels);
}

void AudioPlayer::queue(std::vector<PcmBlock>&& blocks) {
  for (PcmBlock& block : blocks) ready_.push_back(std::move(block));
}

void AudioPlayer::handle(const EndOfStream& end) {
  if (end.epoch < epoch_) return;                  // end from before a seek
  if (end.epoch > epoch_) start_epoch(end.epoch);  // seek after the last packet: got ahead of its Flush
  end_pending_ = true;
  pump();
}

void AudioPlayer::handle(const Command& command) {
  if (std::holds_alternative<cmd::Play>(command)) {
    resume();
  } else if (std::holds_alternative<cmd::Pause>(command)) {
    pause();
  } else if (std::holds_alternative<cmd::TogglePause>(command)) {
    if (paused_) {
      resume();
    } else {
      pause();
    }
  } else if (const auto* delay = std::get_if<cmd::SetAudioDelay>(&command)) {
    // On the system output for lack of the chosen device: the delay sent at opening is the chosen device's
    // and waits for its return; one set during playback is heard, like everything the menu sets.
    if (chosen_delay_us_) chosen_delay_us_ = delay->delay_us;
    if (!chosen_delay_us_ || !delay->opening) set_delay(delay->delay_us);
  } else if (const auto* volume = std::get_if<cmd::SetVolume>(&command)) {
    if (auto set = output_->set_volume(volume->gain); !set) report(set.error());
  }
  // The other commands do not concern audio; the seek arrives through Flush.
}

void AudioPlayer::handle(const Flush& flush) {
  if (flush.epoch > epoch_) start_epoch(flush.epoch);  // otherwise already applied by a packet
}

void AudioPlayer::handle(const DeviceReading& reading) {
  if (!paused_) {
    if (const auto heard = output_->position(reading)) {
      publish(*heard, reading);
      follow(*heard, reading);
    }
    follow_default(reading);
  }
  pump();
}

// SDL does not say that the queue moved to another default output when it opened that one with the queue's
// own channels: asked once a second, the answer costs a listing of the devices.
void AudioPlayer::follow_default(const DeviceReading& reading) {
  constexpr std::int64_t kCheckEveryUs = 1'000'000;
  if (reading.host_us - moved_checked_us_ < kCheckEveryUs) return;
  moved_checked_us_ = reading.host_us;
  if (output_->moved()) handle(DeviceReformatted{});
}

// A device with other channels: the decoder mixes to them from now on, and what was decoded for the old one
// is mixed again.
void AudioPlayer::follow_format() {
  const PcmFormat format = output_->format();
  if (!decoder_ || decoder_->output() == format) return;
  if (track_) open_decoder(*track_);
  for (PcmBlock& block : ready_) {
    if (auto mixed = remix(block, format.sample_rate, format.channels)) block = std::move(*mixed);
  }
  std::erase_if(ready_, [&](const PcmBlock& block) { return block.channels != format.channels; });
}

void AudioPlayer::adopt_output(std::vector<PcmBlock>&& back) {
  follow_format();
  output_retry_us_.reset();  // a retry still planned would drop the sound taken back, then reopen again
  pushed_end_us_.reset();
  ready_.insert(ready_.begin(), std::make_move_iterator(back.begin()), std::make_move_iterator(back.end()));
  aligning_ = master_ != nullptr;
  regulator_.restart();
  last_follow_us_.reset();
  resampling_ = false;
  restart_pll();
  play_reopened();
}

// A queue reopens paused.
void AudioPlayer::play_reopened() {
  if (paused_) {
    hold_paused();
  } else {
    output_->resume();
  }
}

void AudioPlayer::follow_device_delay() {
  std::int64_t delay_us = output_->delay_us();
  if (output_->on_fallback()) {
    if (!config_.fallback_delay_us || chosen_delay_us_) return;
    chosen_delay_us_ = delay_us;
    delay_us = *config_.fallback_delay_us;
  } else if (chosen_delay_us_) {
    delay_us = *chosen_delay_us_;
    chosen_delay_us_.reset();
  }
  if (delay_us == output_->delay_us()) return;
  log_->info("audio delay of the {}: {} ms", chosen_delay_us_ ? "system output" : "chosen device",
             delay_us / 1000);
  set_delay(delay_us);
}

// The audio not yet heard comes back to the head and restarts on the default output, at the same media time:
// nothing is lost or skipped. Reported to the statistics, since the sound changes device.
void AudioPlayer::handle(const DeviceRemoved& /*removed*/) {
  auto back = output_->reopen_default();
  if (!back) {
    lose_output(back.error());
    return;
  }
  adopt_output(std::move(*back));
  log_->warn("audio output removed: sound moves to the system default output");
  follow_device_delay();
  // Not `recoverable`, which tells it on screen: the sound goes on.
  report(Refusal{RefusalCode::AudioDeviceUnavailable, "audio output removed, sound on the default output"});
  pump();
}

// Without an output, the expected retry is moved to now; on the fallback default output, the sound comes back
// to the chosen device, with its delay; elsewhere, the event does not concern this player.
void AudioPlayer::handle(const DeviceReturned& /*returned*/) {
  if (output_retry_us_) {
    output_retry_us_ = 0;
    pump();
    return;
  }
  auto back = output_->reopen_chosen();
  if (!back) return;  // the sound is not on the fallback output, or the device is not there: nothing moves
  adopt_output(std::move(*back));
  log_->info("chosen audio device is back: sound returns to it");
  follow_device_delay();
  pump();
}

// SDL converts the queue to the device's new format, but its mix to fewer channels lowers everything by about
// 10 dB: the queue is opened again with the device's channels, without a message, since no device was lost.
void AudioPlayer::handle(const DeviceReformatted& /*reformatted*/) {
  // No output, or given back: opening it takes the device's channels.
  if (output_retry_us_ || released_.load()) return;
  if (const auto followed = follow_channels(); !followed) {
    log_->info("audio device format changed, queue kept: {}", followed.error().detail);
    return;
  }
  pump();
}

std::expected<void, Refusal> AudioPlayer::follow_channels() {
  auto back = output_->reopen_in_place();
  if (!back) return std::unexpected(std::move(back.error()));
  adopt_output(std::move(*back));
  log_->info("audio device format changed: queue reopened in {} channels", output_->format().channels);
  return {};
}

void AudioPlayer::handle(const SyncTo& sync) {
  master_ = sync.master;
  regulator_.reset();
  resampling_ = false;
  apply_ratio(1.0);
  if (master_) {
    realign();
  } else {
    aligning_ = false;
  }
  pump();
}

// --- Epochs, output lost and found again ---

void AudioPlayer::start_epoch(std::uint32_t epoch) {
  epoch_ = epoch;
  release(held_.size());
  held_.clear();
  ready_.clear();
  if (decoder_) decoder_->flush();
  if (pending_track_ && epoch >= pending_track_->from_epoch) {
    track_ = std::move(*pending_track_);
    pending_track_.reset();
    open_decoder(*track_);
  }
  output_->clear();
  trim_before_us_.reset();
  pushed_end_us_.reset();
  last_packet_lost_ = false;
  lost_before_next_ = false;
  epoch_begun_ = false;
  end_pending_ = false;
  ended_ = false;
  aligning_ = master_ != nullptr;
  regulator_.restart();
  last_follow_us_.reset();
  restart_pll();
  clock_->publish({.epoch = epoch, .valid = false});
}

void AudioPlayer::lose_output(const Refusal& why) {
  output_retry_us_ = host_now_us() + config_.reopen_retry_us;
  held_since_us_.reset();
  log_->warn("no audio output ({}): playing without sound, retrying every {} ms", why.detail,
             config_.reopen_retry_us / 1000);
  // One refusal, not one per block (47 per second).
  if (events_.refused)
    events_.refused(Refusal{.code = RefusalCode::AudioDeviceUnavailable,
                            .detail = "no audio output: playing without sound",
                            .recoverable = true});
  release(held_.size());
  held_.clear();
  ready_.clear();
  epoch_begun_ = true;                                 // the sound will come back further than its start
  clock_->publish({.epoch = epoch_, .valid = false});  // the host clock takes over
}

bool AudioPlayer::output_back() {
  if (!output_retry_us_) return true;
  const std::int64_t now = host_now_us();
  if (now < *output_retry_us_) return false;
  if (!output_->reopen_default()) {
    output_retry_us_ = now + config_.reopen_retry_us;
    return false;
  }
  output_retry_us_.reset();
  follow_format();
  // Like adopt_output: the first block taken back is not compared with the old end of playback.
  pushed_end_us_.reset();
  resampling_ = false;
  aligning_ = master_ != nullptr;
  regulator_.restart();
  last_follow_us_.reset();
  restart_pll();
  play_reopened();
  log_->info("audio output found again: sound resumes{}",
             output_->on_fallback() ? " on the system output, the chosen device missing" : "");
  follow_device_delay();
  return true;
}

// --- Decoding and filling the queue ---

// Keeps the device queue filled up to its target, no more. Without an output, what arrives leaves without
// being played: the source thread does not wait for a queue nothing empties.
void AudioPlayer::pump() {
  if (!output_back()) {
    release(held_.size());
    held_.clear();
    ready_.clear();
    return;
  }
  while (output_->queued_us() < config_.queue_target_us) {
    if (!ready_.empty()) {
      if (!push(ready_.front())) return;  // waits for the master clock to be valid
      ready_.pop_front();
    } else if (!held_.empty()) {
      decode_next();
    } else if (end_pending_) {
      finish_stream();
    } else {
      return;
    }
  }
}

void AudioPlayer::decode_next() {
  const AudioPacket packet = std::move(held_.front());
  held_.pop_front();
  follow_speed();
  if (decoder_) {
    auto blocks = decoder_->decode(packet);
    last_packet_lost_ = !blocks;
    lost_before_next_ = lost_before_next_ || !blocks;
    if (blocks) {
      queue(std::move(*blocks));
    } else {
      note_lost_packet(blocks.error());  // packet lost, playback goes on
    }
  }
  release(1);
}

// The speed of the screen's clock, constant for a display mode, goes to libswresample with the decoding:
// SDL's ratio, whose filter is shorter, only makes up for the drift. A change under kSpeedStep (the phase
// trim, core/phase_trim.h) does not restart the resampler, the ratio follows it.
void AudioPlayer::follow_speed() {
  constexpr double kSpeedStep = 1e-4;
  double speed = 1.0;
  if (master_) {
    const ClockSnapshot master = master_->snapshot();
    if (!master.valid || master.rate <= 0.0) return;  // stopped: it says nothing of its speed
    speed = std::clamp(master.rate, 1.0 - limits::kMaxDriftCorrection, 1.0 + limits::kMaxDriftCorrection);
    if (std::abs(speed - speed_) < kSpeedStep) return;
  }
  if (speed == speed_) return;
  speed_ = speed;
  if (decoder_) decoder_->set_speed(speed);
}

// A damaged file loses dozens of packets per second: at most one line per second, with the count, instead of
// a file write per packet on the audio thread.
void AudioPlayer::note_lost_packet(const Refusal& refusal) {
  ++lost_packets_;
  const std::int64_t now = host_now_us();
  if (last_loss_log_us_ && now - *last_loss_log_us_ < 1'000'000) return;
  log_->warn("{}: {} ({} packet(s) lost since the last line)", name(refusal.code), refusal.detail,
             lost_packets_);
  lost_packets_ = 0;
  last_loss_log_us_ = now;
}

void AudioPlayer::finish_stream() {
  end_pending_ = false;
  ended_ = true;
  if (!decoder_) return;
  if (auto blocks = decoder_->drain()) {
    queue(std::move(*blocks));
  } else {
    log_->warn("{}: {}", name(blocks.error().code), blocks.error().detail);
  }
}

// false: the block waits, nothing is pushed.
bool AudioPlayer::push(PcmBlock& block) {
  if (trim_before_us_) block.drop_before(*trim_before_us_, output_->format().sample_rate);
  if (block.frames() == 0) return true;  // entirely before the seek target: nothing to align
  if (aligning_ && !align(block)) return false;
  if (block.frames() == 0) return true;
  fill_gap(block.pts_us);
  const std::int64_t start_us = std::exchange(epoch_begun_, true) ? block.pts_us : lead_in(block.pts_us);
  if (auto pushed = output_->push(block.pts_us, block.samples); !pushed) {
    // A device that refuses every block is gone: one refusal and the reopen schedule, not one line per block.
    if (++push_failures_ >= kPushFailuresBeforeLoss) {
      push_failures_ = 0;
      lose_output(pushed.error());
      return false;  // ready_ was emptied: the caller must not pop it
    }
    report(pushed.error());
    return true;
  }
  push_failures_ = 0;
  pushed_end_us_ = av_sat_add64(block.pts_us, frames_to_us(block.frames(), output_->format().sample_rate));
  // First frames of the epoch: the position is known before it is heard.
  if (!clock_->snapshot().valid) {
    clock_->publish({.media_us = av_sat_add64(start_us, output_->delay_us()),
                     .host_us = output_->reading().host_us,
                     .epoch = epoch_,
                     .valid = true});
  }
  return true;
}

void AudioPlayer::fill_gap(std::int64_t pts_us) {
  const std::int64_t jitter_us = std::exchange(lost_before_next_, false) ? kLostGapFillUs : kGapFillUs;
  if (master_ || !pushed_end_us_) return;  // screen master: align() already aligns each block
  const std::int64_t gap_us = av_sat_sub64(pts_us, *pushed_end_us_);
  if (gap_us <= jitter_us || gap_us > core::kMaxPlayedGapUs) return;
  log_->info("{} ms gap in the audio: filled with silence", gap_us / 1000);
  const int rate = output_->format().sample_rate;
  if (auto silence = output_->push_silence(us_to_frames(gap_us, rate), pushed_end_us_); !silence)
    report(silence.error());
}

// Audio master, first block of the epoch: the clock starts where playback does, at the target of an exact
// seek or at this block, and not at the first sound heard. A positive delay, or a track that starts after the
// target, is a silence, during which the image plays. Returns the media time of the first frame pushed.
std::int64_t AudioPlayer::lead_in(std::int64_t pts_us) {
  if (master_) return pts_us;  // align() has placed the block
  const std::int64_t playback_us = trim_before_us_.value_or(pts_us);
  const std::int64_t silence_us = av_sat_sub64(av_sat_add64(pts_us, output_->delay_us()), playback_us);
  if (silence_us <= 0 || silence_us > core::kMaxPlayedGapUs) return pts_us;
  const std::int64_t from_us = pts_us - silence_us;
  if (auto silence = output_->push_silence(us_to_frames(silence_us, output_->format().sample_rate), from_us);
      !silence) {
    report(silence.error());
    return pts_us;
  }
  return from_us;
}

// Cuts the start of the block or precedes it with a silence, so that it is heard when the master clock
// reaches its media time (delay included). The silence goes in pieces of at most the queue target: a lead of
// several minutes does not occupy memory, and each piece is recomputed on the master clock of the moment.
// false: the block waits for the next piece.
bool AudioPlayer::align(PcmBlock& block) {
  const ClockSnapshot master = master_->snapshot();
  if (!master.valid || master.epoch != epoch_)
    return false;  // the screen does not yet have an image of the
                   // epoch
  const int rate = output_->format().sample_rate;
  // What is pushed now will be heard after the queue and the device buffer.
  const std::int64_t heard_at = output_->reading().host_us + output_->queued_us() + output_->latency_us();
  const std::int64_t target_us = av_sat_sub64(master.media_at(heard_at), output_->delay_us());
  const std::int64_t lead_us = av_sat_sub64(block.pts_us, target_us);
  if (lead_us > 0) {
    const std::int64_t silence_us = std::min(lead_us, config_.queue_target_us);
    if (auto silence = output_->push_silence(us_to_frames(silence_us, rate)); !silence) {
      report(silence.error());
    }
    if (silence_us < lead_us) return false;
  } else {
    block.drop_before(target_us, rate);
  }
  aligning_ = block.frames() == 0;  // block entirely late: the next one aligns in turn
  return true;
}

// --- Published clock and following the master ---

// When SDL resamples the queue, its filter keeps a few frames for good (7 measured from 48 to 44.1 kHz): a
// queue down to them is drained, or the clock would run without leaving that position.
bool AudioPlayer::drained(const DeviceReading& reading) const {
  constexpr std::int64_t kResamplerTailFrames = 64;
  return reading.consumed_frames + kResamplerTailFrames >= output_->pushed_frames();
}

bool AudioPlayer::dry() const {
  return decoder_ && !output_retry_us_ && !last_packet_lost_ && held_.empty() && ready_.empty() &&
         drained(output_->reading());
}

void AudioPlayer::publish(std::int64_t heard_us, const DeviceReading& reading) {
  const bool empty = drained(reading);
  if (empty && ended_) {
    // End of track: nothing more will come, the clock continues on the host, at speed 1. If it had stopped
    // (lack of frames before the end, pause), it starts again from where it was; if it was running at the
    // speed corrected by the PLL, it keeps its position and takes back the host's speed.
    const ClockSnapshot now = clock_->snapshot();
    if (now.valid && now.rate != 1.0) {
      clock_->publish({.media_us = now.media_at(reading.host_us),
                       .host_us = reading.host_us,
                       .rate = 1.0,
                       .epoch = epoch_,
                       .valid = true});
    }
    return;
  }
  // When frames run out, master audio stops: the image waits for it.
  std::int64_t media_us = heard_us;
  double rate = empty ? 0.0 : output_->ratio();
  if (config_.pll && !empty) {
    // The filtered heard − host difference: the jitter of the reading instant does not pass into the clock;
    // the followed drift corrects the published speed, by ±0.05% at most.
    const double interval = last_publish_us_ ? static_cast<double>(reading.host_us - *last_publish_us_) : 0.0;
    const core::ClockPll::Out filtered =
        pll_.update(static_cast<double>(heard_us - reading.host_us), interval);
    media_us = reading.host_us + std::llround(filtered.offset_us);
    rate *= filtered.speed;
    last_publish_us_ = reading.host_us;
  } else {
    restart_pll();
  }
  clock_->publish(
      {.media_us = media_us, .host_us = reading.host_us, .rate = rate, .epoch = epoch_, .valid = true});
}

void AudioPlayer::follow(std::int64_t heard_us, const DeviceReading& reading) {
  if (!master_ || aligning_) return;
  const ClockSnapshot master = master_->snapshot();
  // A stopped screen clock (pause): the next reading after it would count the whole pause as one step of the
  // regulator's integral.
  if (!master.valid || master.epoch != epoch_ || master.rate == 0.0) {
    last_follow_us_.reset();
    return;
  }
  const std::int64_t error_us = av_sat_sub64(heard_us, master.media_at(reading.host_us));
  if (error_us > config_.resync_us || error_us < -config_.resync_us) {
    log_->info("{} ms off the screen: resync", error_us / 1000);
    realign();
    return;
  }
  const std::int64_t elapsed_us = last_follow_us_ ? reading.host_us - *last_follow_us_ : 0;
  last_follow_us_ = reading.host_us;
  apply_ratio(with_dead_zone(regulator_.update(error_us, elapsed_us)));
}

// Any ratio other than 1 makes SDL resample the whole signal (short filter, attenuated highs, aliasing). A
// clock deviation of a few tens of ppm, the common case, is therefore kept at 1: the difference grows by 0.3
// ms per second at 300 ppm, and the regulator only leaves the zone if it exceeds a few milliseconds. A
// screen alignment (1.001) never comes here: the decoding takes it (follow_speed).
double AudioPlayer::with_dead_zone(double ratio) {
  constexpr double kEnter = 0.0003;  // 300 ppm
  constexpr double kLeave = 0.0001;  // 100 ppm: the hysteresis avoids toggling at each reading
  const double deviation = std::abs(ratio - 1.0);
  const bool wanted = resampling_ ? deviation >= kLeave : deviation > kEnter;
  if (wanted != resampling_) {
    resampling_ = wanted;
    if (wanted) {
      log_->info("rate ratio {:.5f}: SDL resamples the queue", ratio);
    } else {
      log_->info("rate ratio back to 1: no more resampling");
    }
  }
  return resampling_ ? ratio : 1.0;
}

// The audio not yet consumed comes back to the head, to align with the rest.
void AudioPlayer::realign() {
  std::vector<PcmBlock> back = output_->take_back();
  pushed_end_us_.reset();
  ready_.insert(ready_.begin(), std::make_move_iterator(back.begin()), std::make_move_iterator(back.end()));
  aligning_ = true;
  regulator_.restart();
  last_follow_us_.reset();
}

// --- Pause, delay and speed ---

void AudioPlayer::pause() {
  restart_pll();  // the clock stops: the heard − host difference will start from elsewhere
  last_follow_us_.reset();
  if (paused_) return;
  paused_ = true;
  output_->pause();
  if (!output_retry_us_) hold_paused();
  const ClockSnapshot now = clock_->snapshot();
  const std::int64_t host = output_->reading().host_us;
  clock_->publish({.media_us = now.media_at(host), .host_us = host, .epoch = now.epoch, .valid = now.valid});
}

// The clock stays stopped until the first reading: the device has not played anything yet, and a clock
// restarted right away would go back at that reading by the device's startup time.
void AudioPlayer::resume() {
  const bool was_paused = std::exchange(paused_, false);
  if (was_paused) {
    held_since_us_.reset();
    // The default output may have changed while the device was given back. Its channels are followed here: a
    // leading clock starts at events_.resumed, and opening the device once more would then cost the sound.
    const bool given_back = released_.load() && !output_retry_us_;
    if (!given_back || !follow_channels()) {
      output_->resume();
      // PulseAudio under SDL: the change is sometimes only known once the device opens.
      if (given_back && output_->moved()) std::ignore = follow_channels();
    }
    released_.store(false);
  }
  if (events_.resumed) events_.resumed();
  if (was_paused) pump();
}

// Paused with the device open: release_idle counts from here.
void AudioPlayer::hold_paused() {
  held_since_us_ = output_->reading().host_us;
}

std::optional<std::int64_t> AudioPlayer::release_idle() {
  if (!held_since_us_) return std::nullopt;
  const std::int64_t left_us = *held_since_us_ + config_.pause_release_us - output_->reading().host_us;
  if (left_us > 0) return left_us;
  held_since_us_.reset();
  released_.store(true);
  output_->release();
  log_->info("paused for {} s: audio device released until the resume", config_.pause_release_us / 1'000'000);
  return std::nullopt;
}

void AudioPlayer::set_delay(std::int64_t delay_us) {
  const std::int64_t before = output_->delay_us();
  if (auto set = output_->set_delay(delay_us); !set) {
    report(set.error());
    return;
  }
  if (master_) {  // the screen does not move: audio is what realigns
    realign();
    pump();
    return;
  }
  ClockSnapshot now = clock_->snapshot();  // master audio shifts the clock, right away
  // The PLL starts again from the next reading, which already carries the new delay: filtered, it would go
  // back by almost the whole step and then catch up, and the master clock would no longer be monotonic.
  restart_pll();
  if (!now.valid) return;
  now.media_us += delay_us - before;
  clock_->publish(now);
}

void AudioPlayer::apply_ratio(double ratio) {
  if (auto set = output_->set_ratio(ratio); !set) report(set.error());
}

void AudioPlayer::release(std::size_t count) const {
  if (!events_.packet_released) return;
  for (std::size_t i = 0; i < count; ++i) events_.packet_released();
}

void AudioPlayer::report(const Refusal& refusal) {
  log_->warn("{}: {}", name(refusal.code), refusal.detail);
  if (events_.refused) events_.refused(refusal);
}

}  // namespace kirari::audio
