// Audio thread logic, without the thread: decoding, device queue, clock and synchronization. AudioThread
// feeds it from its mailbox, one message at a time; the tests call it directly.
//
// Two possible clocks (who leads: host_must_lead, app/play/player/wiring.h):
// - The common case, on any screen (VRR or fixed): audio is master at speed 1. Each device reading publishes
//   the heard position in clock(), which present and gpu read.
// - The host leads only under screen alignment (speed other than 1), lost audio, or sound too far ahead:
//   present publishes the master clock, received through SyncTo. Audio aligns on it (silence added or frames
//   cut), decodes at its speed, then follows its drift by reading the queue at most
//   limits::kMaxDriftCorrection (pcm.h) faster or slower.
//
// The present instant is the output's (AudioOutput::reading): the host clock with SDL, the simulated time of
// the fake device in the tests.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <memory>
#include <optional>

#include "audio/clock.h"
#include "audio/decoder.h"
#include "audio/drift.h"
#include "audio/output.h"
#include "audio/packet.h"
#include "audio/pcm.h"
#include "core/clock.h"
#include "core/clock_pll.h"
#include "core/messages.h"
#include "core/types.h"

namespace spdlog {
class logger;
}

namespace kirari::audio {

// The open device disappeared (headphones unplugged): the output reopens on the system default.
struct DeviceRemoved {};

// The chosen device is back (headphones plugged back in, amplifier turned back on): if the sound had moved to
// the default output, it comes back to it; if the output was missing, it is reopened right away.
struct DeviceReturned {};

// The device under the queue changed format (another default output, a setting of the system).
struct DeviceReformatted {};

// Master choice: without a clock, audio is master; otherwise it follows this one.
struct SyncTo {
  std::shared_ptr<const MasterClock> master;
};

struct PlayerConfig {
  std::int64_t queue_target_us = 200'000;  // audio kept ahead in the device queue
  std::int64_t resync_us = 50'000;         // difference from the screen beyond which we realign abruptly
  DriftGains drift;
  // The published clock filtered by a second-order PLL (core/clock_pll.h): the jitter of the device readings
  // does not pass into the master clock. The player always keeps it; false only serves the tests, to compare
  // with the raw clock.
  bool pll = true;
  // The remembered delay of the system output, taken back when the chosen device disappears and the sound
  // moves there: a switched-off Bluetooth headset does not leave its latency to the speakers. Absent: delay
  // kept.
  std::optional<std::int64_t> fallback_delay_us;
  // Output removed without a default output to replace it: playback continues without sound, and the default
  // output is reopened at most every reopen_retry_us.
  std::int64_t reopen_retry_us = 2'000'000;
  // Paused this long, the device goes back to the system: an open one keeps a computer from going to sleep,
  // even in silence. Shorter, the resume does not wait for it to open.
  std::int64_t pause_release_us = 10'000'000;
};

// The configuration as is if it is within its bounds, a refusal otherwise.
std::expected<PlayerConfig, Refusal> checked(const PlayerConfig& config);

struct PlayerEvents {
  std::function<void()> packet_released;        // a packet left the module: its slot frees up
  std::function<void(const Refusal&)> refused;  // track or setting refused, for the OSD
  // cmd::Play carried out, the device taken back if it had been released: a leading clock that waited for the
  // sound can start.
  std::function<void()> resumed;
};

class AudioPlayer {
 public:
  AudioPlayer(std::unique_ptr<AudioOutput> output, const PlayerConfig& config, PlayerEvents events);
  AudioPlayer(const AudioPlayer&) = delete;
  AudioPlayer& operator=(const AudioPlayer&) = delete;
  ~AudioPlayer();

  std::shared_ptr<const MasterClock> clock() const { return clock_; }

  void handle(AudioPacket&& packet);
  void handle(const AudioTrack& track);
  void handle(const EndOfStream& end);
  void handle(const Command& command);
  void handle(const Flush& flush);
  void handle(const DeviceReading& reading);
  void handle(const SyncTo& sync);
  void handle(const DeviceRemoved& removed);
  void handle(const DeviceReturned& returned);
  void handle(const DeviceReformatted& reformatted);

  // Gives the device back when the pause has lasted PlayerConfig::pause_release_us. Returns the time left
  // before that, nothing when there is none to wait for.
  std::optional<std::int64_t> release_idle();
  // The device was given back, or is being: the resume will wait for it to open. Any thread.
  bool released() const { return released_.load(); }

  // No output: what arrives leaves without being played, and the clock says nothing until one is there again.
  bool output_lost() const { return output_retry_us_.has_value(); }
  // Everything received has been played: only another packet brings sound. False without an output or a
  // decoder, and after a packet that gave no sound: the track is not silent there, it cannot be heard.
  bool dry() const;

  // State, for the tests and the OSD.
  const AudioOutput& output() const { return *output_; }
  std::size_t held_packets() const { return held_.size(); }
  bool paused() const { return paused_; }

 private:
  void start_epoch(std::uint32_t epoch);
  void pump();
  // Without an output: what arrives leaves without being played, a single refusal reported; true when an
  // output is there again, reopened in due time.
  void lose_output(const Refusal& why);
  bool output_back();
  // The sound restarts on the reopened output: what was not heard comes back to the head, at the same media
  // time.
  void adopt_output(std::vector<PcmBlock>&& back);
  // The queue takes the channels of its device; refused, nothing has moved.
  std::expected<void, Refusal> follow_channels();
  // The delay belongs to the device: on the system output for lack of the chosen one, the system output's,
  // the other kept for the return of the chosen device.
  void follow_device_delay();
  double with_dead_zone(double ratio);
  void decode_next();
  void follow_speed();
  void note_lost_packet(const Refusal& refusal);
  void open_decoder(const AudioTrack& track);
  void queue(std::vector<PcmBlock>&& blocks);
  void finish_stream();
  bool push(PcmBlock& block);
  void fill_gap(std::int64_t pts_us);
  std::int64_t lead_in(std::int64_t pts_us);
  bool align(PcmBlock& block);
  bool drained(const DeviceReading& reading) const;
  void publish(std::int64_t heard_us, const DeviceReading& reading);
  void follow(std::int64_t heard_us, const DeviceReading& reading);
  void realign();
  void pause();
  void resume();
  void hold_paused();
  void play_reopened();
  void follow_default(const DeviceReading& reading);
  void set_delay(std::int64_t delay_us);
  void follow_format();
  void apply_ratio(double ratio);
  void release(std::size_t count) const;
  void report(const Refusal& refusal);

  std::unique_ptr<AudioOutput> output_;
  PlayerConfig config_;
  PlayerEvents events_;
  std::shared_ptr<spdlog::logger> log_;
  std::shared_ptr<AudioClock> clock_;
  std::shared_ptr<const MasterClock> master_;  // null: audio is master
  void restart_pll() {
    pll_.reset();
    last_publish_us_.reset();
  }
  DriftRegulator regulator_;
  std::optional<AudioDecoder> decoder_;
  std::optional<AudioTrack> track_;          // the open track
  std::optional<AudioTrack> pending_track_;  // the track of an upcoming epoch (AudioTrack::from_epoch)
  std::deque<AudioPacket> held_;             // received, not yet decoded: the device queue is full
  std::deque<PcmBlock> ready_;               // decoded, not yet pushed
  std::optional<std::int64_t> trim_before_us_;
  std::optional<std::int64_t> output_retry_us_;  // without an output: the instant of the next retry
  std::optional<std::int64_t> held_since_us_;    // paused with the device open: since when
  std::atomic<bool> released_{false};            // released()
  std::int64_t moved_checked_us_ = 0;            // last time the default output was looked at
  std::int64_t lost_packets_ = 0;                // packets lost since the last log line
  bool last_packet_lost_ = false;
  bool lost_before_next_ = false;                 // a packet was lost since the last pushed block
  int push_failures_ = 0;                         // consecutive blocks the device refused
  std::optional<std::int64_t> last_loss_log_us_;  // host, of that line
  std::optional<std::int64_t> pushed_end_us_;     // end of the last pushed block, in media time
  std::optional<std::int64_t> last_follow_us_;
  core::ClockPll pll_;                           // PlayerConfig::pll
  std::optional<std::int64_t> last_publish_us_;  // previous reading filtered by pll_
  std::uint32_t epoch_ = 0;
  bool paused_ = true;
  bool epoch_begun_ = false;                     // a block of the epoch was pushed, or lost with the output
  bool aligning_ = false;                        // the next block aligns on the master clock
  bool end_pending_ = false;                     // EndOfStream received, packets not all decoded yet
  bool ended_ = false;                           // all of the track's frames are pushed
  std::optional<std::int64_t> chosen_delay_us_;  // the chosen device's delay, kept during the fallback
  bool resampling_ = false;                      // the rate ratio is outside the dead zone: SDL resamples
  double speed_ = 1.0;                           // the master's, given to the decoding (follow_speed)
};

}  // namespace kirari::audio
