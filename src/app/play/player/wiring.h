// Wiring of the playback threads as seen from the main thread: the mailboxes the session talks to
// (ThreadStages), what the threads send back to it (MainMail), the host clock that replaces audio when the
// file has no audio track or when the screen leads, and the clock the session and the gpu thread read
// (LeadClock).
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "app/play/player/bridges.h"
#include "app/play/player/links.h"
#include "audio/audio_thread.h"
#include "chain/run/video_stage.h"
#include "core/clock.h"
#include "core/thread.h"
#include "media/source.h"
#include "subs/subs_messages.h"
#include "subs/subtitle_frame.h"

namespace kirari::app::play {

class SubtitleLead;

// --- Clocks ---

// Master clock without an audio track, or when the screen leads: host time, started and stopped by the
// session, at the speed that aligns the output with the vsyncs (1 otherwise); held for the sound, the audio
// thread starts it.
class HostClock final : public MasterClock {
 public:
  ClockSnapshot snapshot() const override;
  // Starts from media_us; keep_position: from where it stopped if it is the same epoch (resuming when the
  // screen leads and audio follows it, as master audio resumes from where it stopped).
  void start(std::uint32_t epoch, std::int64_t media_us, std::int64_t host_us, bool keep_position = false);
  // The same position, but stopped until release(): the sound, which follows this clock, opens its device
  // first. Any other order lifts the wait.
  void hold(std::uint32_t epoch, std::int64_t media_us, std::int64_t host_us, bool keep_position = false);
  // Starts a held clock; false, and nothing changed, for any other.
  bool release(std::int64_t host_us);
  void pause(std::int64_t host_us);
  void flush(std::uint32_t epoch);
  // Speed: at once if the clock is running (from its position at host_us), otherwise at the start.
  void set_rate(double rate, std::int64_t host_us);
  // Takes the position of another clock at host_us, running or not: the switch from master audio to master
  // screen makes neither a jump nor a step back.
  void adopt(const ClockSnapshot& from, bool running, std::int64_t host_us);

 private:
  mutable std::mutex mutex_;
  ClockSnapshot snapshot_;
  double rate_ = 1.0;
  bool held_ = false;  // hold(), without a release() yet
};

// The clock the session and the gpu thread read when the file has sound: audio's, or the host clock when the
// screen leads (sync to the screen, ThreadStages::set_speed). The choice changes in the middle of playback;
// both clocks live as long as it does.
class LeadClock final : public MasterClock {
 public:
  LeadClock(std::shared_ptr<const MasterClock> audio, std::shared_ptr<const MasterClock> host)
      : audio_(std::move(audio)), host_(std::move(host)) {}
  ClockSnapshot snapshot() const override { return (host_leads() ? host_ : audio_)->snapshot(); }
  bool host_leads() const { return host_leads_.load(std::memory_order_acquire); }
  void lead_with_host(bool on) { host_leads_.store(on, std::memory_order_release); }

 private:
  std::shared_ptr<const MasterClock> audio_;
  std::shared_ptr<const MasterClock> host_;
  std::atomic<bool> host_leads_{false};
};

// --- Mail to main ---

// What the other threads send to main, from their thread, into its mailbox.
class MainMail final : public RingSink, public subs::SubtitleSink, public media::SourceListener {
 public:
  // audio, if it exists, receives EndOfStream with the end of the stream.
  MainMail(MainInbox& inbox, audio::AudioThread* audio) : inbox_(inbox), audio_(audio) {}
  // Before the source thread starts, the only one to call end_of_stream.
  void attach_audio(audio::AudioThread* audio) { audio_ = audio; }
  void attach_video(VideoStage* video) { video_ = video; }

  bool try_push(const RingFrame& frame) override { return inbox_.try_push(RingFrame{frame}); }
  bool try_push(subs::SubtitleFrame&& frame) override { return inbox_.try_push(std::move(frame)); }
  void refused(const Refusal& refusal) override { report("subs", refusal, false); }
  // One already waiting says the same.
  void outdated() override { std::ignore = inbox_.try_push(SubtitlesOutdated{}); }
  void end_of_stream(std::uint32_t epoch, const media::ReadExtent& read) override;
  void failed(const Refusal& refusal) override;
  void held_back(bool on) override;
  // For how long the source has been stopped on a frame it cannot deliver; 0 if it is not.
  std::int64_t source_held_back_us(std::int64_t host_us) const;
  void reading_file(bool on) override;
  // For how long the source has been waiting for one read of the file; 0 if it is not.
  std::int64_t file_wait_us(std::int64_t host_us) const;

  // A thread's reporter: its refusals go to the OSD, its stop stops playback.
  ThreadReport reporter(std::string stage);
  void report(std::string stage, const Refusal& refusal, bool fatal);

 private:
  MainInbox& inbox_;
  audio::AudioThread* audio_;
  VideoStage* video_ = nullptr;
  std::atomic<std::int64_t> held_back_since_us_{kNoPts};
  std::atomic<std::int64_t> reading_since_us_{kNoPts};
};

// --- Orders to the threads ---

struct StageLinks {
  media::SourceInbox* source = nullptr;
  const MainMail* mail = nullptr;  // what the source said last
  VideoStage* video = nullptr;
  audio::AudioThread* audio = nullptr;  // nullptr: no audio track, the host clock leads
  AudioBridge* audio_bridge = nullptr;
  std::shared_ptr<subs::SubsInbox> subs;  // nullptr: no subtitles
  // Always: master without audio; with audio, ready to lead when the screen aligns (lead).
  std::shared_ptr<HostClock> host_clock;
  LeadClock* lead = nullptr;  // with audio: who leads, audio or the host clock
  // nullptr: no container subtitle track. Follows the seeks and the render requests.
  SubtitleLead* subs_lead = nullptr;
};

// A negative audio delay makes the sound heard before the frame: for the wanted frame to be shown, the source
// must read |delay| of sound further than the frame, hence keep as many decoded frames waiting. Past this
// delay, the frame queue (eight at most) is full before audio has its lead: the audio clock stops for lack of
// sound, the frame waits for the clock and the source waits for the frame (a stall at each start and each
// seek, until sound_exhausted). Beyond this delay the host clock leads from the outset, audio aligns to it
// with its lead.
inline constexpr std::int64_t kEarlyAudioUs = 60'000;

// Who leads: the host clock (alignment speed other than 1, audio lost, or sound ahead by more than
// kEarlyAudioUs) or audio.
constexpr bool host_must_lead(double speed, bool audio_lost, std::int64_t audio_delay_us) {
  return speed != 1.0 || audio_lost || audio_delay_us <= -kEarlyAudioUs;
}

class ThreadStages final : public Stages {
 public:
  explicit ThreadStages(StageLinks links) : links_(std::move(links)) {}

  bool flush(std::uint32_t epoch) override;
  bool seek(const cmd::Seek& seek) override;
  bool play(std::uint32_t epoch, std::int64_t media_us) override;
  bool pause() override;
  bool slot_free(const SlotFree& free) override { return links_.video->post(free); }
  bool idle() const override { return links_.video->idle(); }
  bool request_subtitles(const subs::RenderRequest& request) override;
  void find_next_line(std::int64_t pts_us, std::int64_t delay_us) override;
  bool audio(const Command& command) override;
  bool set_speed(double speed) override;
  bool audio_lost(std::uint32_t epoch, std::int64_t media_us) override;
  bool follow_jump(std::uint32_t epoch, std::int64_t shown_end_us, std::int64_t next_us) override;
  bool sound_exhausted() const override;
  void quit() override;

 private:
  StageLinks links_;
  std::uint32_t flushed_epoch_ = 0;
  bool playing_ = false;             // play since the last pause: the resumed host clock is running
  double speed_ = 1.0;               // last speed accepted by set_speed
  bool audio_lost_ = false;          // the host clock leads for lack of audio, until the next Flush
  bool master_pending_ = false;      // audio has not received SyncTo{host_clock} (full mailbox): to redo
  std::int64_t audio_delay_us_ = 0;  // last requested audio delay (host_must_lead)
};

}  // namespace kirari::app::play
