// Bridges between media and the modules that do not know it: audio and subs. They translate the source
// thread's packets into these modules' messages (audio::AudioPacket, subs::TrackPacket and subs::AttachFont).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include "audio/audio_thread.h"
#include "audio/packet.h"
#include "core/timestamp_jump.h"
#include "core/types.h"
#include "media/packet.h"
#include "media/track.h"
#include "subs/subs_messages.h"

namespace kirari::app::play {

// Audio stream parameters copied from AVCodecParameters. AudioCodecUnavailable refusal for a codec without a
// name known to FFmpeg.
std::expected<audio::AudioCodecInfo, Refusal> audio_codec_info(const media::TrackInfo& track);

// An audio packet from the demuxer in the audio module's format: bytes, timestamp, and the side data the
// decoder reads (priming, new extradata, parameter change).
audio::AudioPacket audio_packet(const media::Packet& packet);

// Packets of the chosen audio track to the audio thread, called from the source thread. Copying the bytes is
// allowed here: these are audio packets, not frames.
//
// All audio tracks go through it; it only keeps the chosen track. A track change holds from an epoch: the
// packets before keep the old track (its decoder still reads them), those after take the new one (after the
// Flush, audio opens its decoder).
class AudioBridge final : public media::PacketSink {
 public:
  AudioBridge(audio::AudioThread& audio, int track)
      : audio_(audio), track_(track), previous_(track), undo_track_(track), undo_previous_(track) {}

  // From main, before the epoch seek from_epoch that makes track heard.
  void select(int track, std::uint32_t from_epoch);
  // Cancels the last select (the audio thread refused the track): the packets of the following epochs stay
  // routed to the previous track.
  void undo_select();
  // The track a packet of this epoch keeps.
  int track_for(std::uint32_t epoch) const;

  bool try_push(media::Packet&& packet) override;
  bool lacks(std::uint32_t epoch, std::int64_t pts_us) const override;
  // Where the sound given for this epoch starts, then its last jumps, in order. Read from main, ahead of the
  // clock by the sound that waits: more than one jump can be on its way.
  std::vector<core::SoundJump> jumps(std::uint32_t epoch) const;

 private:
  static constexpr std::size_t kMaxJumps = 16;
  void note_given(const media::Packet& packet);

  audio::AudioThread& audio_;
  // The last packet given to the audio. Source thread only.
  std::int64_t given_pts_us_ = kNoPts;
  std::int64_t given_end_us_ = kNoPts;
  std::optional<std::uint32_t> given_epoch_;
  mutable std::mutex mutex_;
  std::vector<core::SoundJump> jumps_;
  std::uint32_t jumps_epoch_ = 0;
  int track_;
  int previous_;
  std::uint32_t switch_epoch_ = 0;
  // What select replaced, for undo_select.
  int undo_track_;
  int undo_previous_;
  std::uint32_t undo_switch_epoch_ = 0;
};

// The chosen subtitle track, as SelectTrack: ASS with its header, or text (SRT). TrackUnavailable refusal for
// a format subs does not read (PGS, VobSub).
std::expected<subs::SelectTrack, Refusal> subtitle_track(const media::TrackInfo& track, std::uint32_t id);

// Total ceiling of the attached fonts: each one exists in three copies (FFmpeg, TrackInfo, libass). 256 MiB,
// twice the largest fansub packs seen (CJK fonts included).
inline constexpr std::size_t kMaxAttachedFontBytes = std::size_t{256} << 20;

struct AttachedFonts {
  std::vector<subs::AttachFont> fonts;
  std::size_t dropped = 0;  // fonts set aside beyond kMaxAttachedFontBytes
};

// The file's attached fonts, to send before SelectTrack, in the file's order up to the ceiling.
AttachedFonts attached_fonts(std::span<const media::TrackInfo> tracks,
                             std::size_t max_bytes = kMaxAttachedFontBytes);

// The subs track identifier (SelectTrack, TrackPacket) of a container stream: never 0.
inline std::uint32_t subs_track_id(int stream_index) {
  return static_cast<std::uint32_t>(stream_index) + 1U;
}

// Packets of the chosen subtitle track to the subs thread. All readable tracks go through it; the others are
// set aside here (subs would also set aside a packet from a track other than its own). Its mailbox returns no
// Credit: on a refusal, take_refused() tells main once, which itself returns a Credit to source.
class SubsBridge final : public media::PacketSink {
 public:
  SubsBridge(std::shared_ptr<subs::SubsInbox> inbox, std::optional<int> track)
      : inbox_(std::move(inbox)), track_(track.value_or(kNone)) {}

  // From main: the track whose packets go through; nothing: none.
  void select(std::optional<int> track) { track_.store(track.value_or(kNone)); }
  // Before the threads start: the mov_text tracks, whose text follows a length.
  void mov_text(int track) { mov_text_.push_back(track); }
  bool try_push(media::Packet&& packet) override;
  bool take_refused() { return refused_.exchange(false); }

 private:
  static constexpr int kNone = -1;
  std::shared_ptr<subs::SubsInbox> inbox_;
  std::atomic<int> track_;
  std::atomic<bool> refused_{false};
  std::vector<int> mov_text_;  // written before the threads, only read afterwards
};

// The text of a mov_text (tx3g) packet: what follows its length, without the style boxes.
std::span<const std::byte> mov_text_payload(std::span<const std::byte> packet);
// The subs TrackPacket of a container packet; mov_text: the text without its length.
subs::TrackPacket subs_packet(const media::Packet& packet, bool mov_text);

}  // namespace kirari::app::play
