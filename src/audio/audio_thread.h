// Audio thread: waits on its Inbox and passes each message to AudioPlayer.
//
// Packets are bounded in flight (in the mailbox or held by the player while the device queue is full). When
// push_packet fails, the producer waits for a Credit in its own mailbox, returned by options.credit. The
// device wakes the thread at each request for frames, through a DeviceReading set in the mailbox: this is
// also the clock's rhythm.
#pragma once

#include <atomic>
#include <cstddef>
#include <expected>
#include <functional>
#include <memory>
#include <stop_token>
#include <thread>
#include <type_traits>
#include <utility>

#include "audio/output.h"
#include "audio/packet.h"
#include "audio/player.h"
#include "core/clock.h"
#include "core/inbox.h"
#include "core/messages.h"
#include "core/thread.h"
#include "core/types.h"

namespace kirari::audio {

using AudioInbox = Inbox<AudioPacket, AudioTrack, EndOfStream, Command, Flush, DeviceReading, SyncTo,
                         DeviceRemoved, DeviceReturned, DeviceReformatted>;

struct AudioThreadOptions {
  std::size_t max_packets = 256;  // packets in flight; covers the interleaving of common files
  PlayerConfig player;
  std::function<void(Credit)> credit;           // returns a slot to the producer
  std::function<void(const Refusal&)> refused;  // track or setting refused, for the OSD
  std::function<void()> resumed;                // PlayerEvents::resumed, on the audio thread
};

class AudioThread {
 public:
  // Refuses options out of bounds, or a thread refused by the system (ThreadUnavailable). output must be
  // open; the thread then owns it. An exception that would stop the loop goes, as a ThreadFailed refusal, to
  // the log and to options.refused.
  static std::expected<std::unique_ptr<AudioThread>, Refusal> start(std::unique_ptr<AudioOutput> output,
                                                                    AudioThreadOptions options);
  AudioThread(const AudioThread&) = delete;
  AudioThread& operator=(const AudioThread&) = delete;
  ~AudioThread();  // requests the stop and waits for the thread to end

  // false: bound reached, the packet is not taken; wait for a Credit.
  bool push_packet(AudioPacket&& packet);
  // AudioTrack, EndOfStream, Command, Flush or SyncTo; false if their bound is reached.
  template <class M>
  bool post(M&& message) {
    static_assert(!std::is_same_v<std::remove_cvref_t<M>, AudioPacket>, "packets go through push_packet");
    static_assert(!std::is_same_v<std::remove_cvref_t<M>, DeviceReading>, "reserved for the device");
    return inbox_.try_push(std::forward<M>(message));
  }

  // Every packet pushed has been played, and the next one would be heard (AudioPlayer::dry). Any thread.
  bool dry() const { return in_flight_.load() == 0 && dry_.load(); }
  // No sound is heard for want of an output (AudioPlayer::output_lost). Any thread.
  bool output_lost() const { return output_lost_.load(); }
  // A long pause gave the device back (AudioPlayer::released). Any thread.
  bool device_released() const { return player_->released(); }

  // Audio clock, master except when the host leads (alignment on the screen, host_must_lead in wiring.h).
  std::shared_ptr<const MasterClock> clock() const { return clock_; }

 private:
  AudioThread(std::unique_ptr<AudioOutput> output, AudioThreadOptions options);
  void run(const std::stop_token& stop);
  void release_packet();

  std::size_t max_packets_;
  std::function<void(Credit)> credit_;
  std::atomic<std::size_t> in_flight_{0};
  std::atomic<bool> dry_{false};          // of the player, between two messages
  std::atomic<bool> output_lost_{false};  // likewise
  AudioInbox inbox_;                      // lives longer than the output, whose callback writes into it
  std::unique_ptr<AudioPlayer> player_;
  std::shared_ptr<const MasterClock> clock_;
  ThreadReport report_;  // log and options.refused
  std::jthread thread_;  // last member: stops before the rest is destroyed
};

}  // namespace kirari::audio
