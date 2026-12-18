// Compressed packets of the audio and subtitle tracks, delivered by the source thread to the modules that
// decode them. No FFmpeg header here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>

#include "core/types.h"
#include "media/track.h"

struct AVPacket;

namespace kirari::media {

// A track's packet, shared without copy with the module that decodes it.
struct Packet {
  int track = -1;                // stream index
  std::int64_t pts_us = kNoPts;  // from the start of the file
  std::int64_t dts_us = kNoPts;
  std::int64_t duration_us = 0;
  bool keyframe = false;
  std::uint32_t epoch = 0;  // set at delivery, like DecodedFrame::epoch
  // Side packet after a seek: what precedes this instant, where playback resumes, is dropped after decoding.
  std::optional<std::int64_t> discard_before_us;
  std::shared_ptr<const AVPacket> av;  // for avcodec_send_packet

  std::span<const std::byte> data() const;
  // Bytes held in memory: the data plus kPacketOverhead.
  std::size_t footprint() const;
};

// Pre-roll kept before an exact seek for stateful audio codecs (TrueHD, DTS-HD, Opus, MP3): what ends more
// than kAudioPrerollUs before the target has nothing more to bring to it.
inline constexpr std::int64_t kAudioPrerollUs = 1'000'000;

// True for an audio packet the source does not have to deliver: an exact seek resumes at `trim_before`, and
// this packet ends at least kAudioPrerollUs before. Delivering it would decode seconds of high-bitrate audio
// only to drop them, and would fill the reserve up to the PacketBacklog refusal. Without a timestamp, it is
// delivered.
inline bool audio_before_preroll(const Packet& packet, std::optional<std::int64_t> trim_before) {
  if (!trim_before || packet.pts_us == kNoPts) return false;
  return packet.pts_us + packet.duration_us < *trim_before - kAudioPrerollUs;
}

// Estimate of what a packet costs beyond its data (AVPacket, shared buffer, control blocks): an empty packet
// still weighs something.
inline constexpr std::size_t kPacketOverhead = 256;

// What the source thread calls to deliver a packet, like FrameSink for images. false: the bound is reached,
// the producer waits for a Credit.
//
// Consumer contract (audio, subs, or app acting as a bridge): it removes its packets at its own pace, audio
// clock or subtitle rendering, never according to the video. It does not make its removals depend on the
// first image of an epoch, nor on gpu's progress: the source decodes the video in the same loop as the file
// reading, and only resumes it after the Credit of a full queue (see media/source.h).
class PacketSink {
 public:
  virtual ~PacketSink() = default;
  virtual bool try_push(Packet&& packet) = 0;
};

// Bounds of a PacketQueue: the queued duration (sum of duration_us) and the queued bytes (footprint). A
// packet that would exceed either is refused, except in an empty queue: a packet always passes.
struct PacketQueueLimits {
  // Audio: a few seconds. std::nullopt: no duration bound, for subtitles, whose durations overlap (karaoke,
  // signs).
  std::optional<std::int64_t> max_duration_us = 2'000'000;
  std::size_t max_bytes = std::size_t{8} << 20U;
};

inline constexpr std::int64_t kMaxQueueDurationUs = 60'000'000;
inline constexpr std::size_t kMinQueueBytes = 1024;
inline constexpr std::size_t kMaxQueueBytes = std::size_t{1} << 30U;

// Bounded queue of a track, to plug in a module that does not know media: the source thread pushes, the
// consumer removes from its own thread. Bounded in duration and bytes rather than in packets: 2 s of audio
// are 100 AAC packets or 2,400 TrueHD packets, and a burst of ASS subtitles counts hundreds at the same
// instant.
class PacketQueue final : public PacketSink {
 public:
  // on_space is called by try_pop, outside the lock, when room frees up after a refusal: the producer pushes
  // a Credit into its mailbox there. FieldOutOfRange refusal: duration outside ]0, kMaxQueueDurationUs],
  // bytes outside [kMinQueueBytes, kMaxQueueBytes].
  static std::expected<std::unique_ptr<PacketQueue>, Refusal> create(const PacketQueueLimits& limits,
                                                                     std::function<void()> on_space);

  bool try_push(Packet&& packet) override;
  std::optional<Packet> try_pop();
  std::size_t size() const;
  std::int64_t duration_us() const;
  std::size_t bytes() const;

 private:
  PacketQueue(const PacketQueueLimits& limits, std::function<void()> on_space);
  void forget(const Packet& packet);  // under the lock

  mutable std::mutex mutex_;
  std::deque<Packet> queue_;
  PacketQueueLimits limits_;
  std::int64_t duration_us_ = 0;
  std::size_t bytes_ = 0;
  bool refused_ = false;  // a try_push failed since the last try_pop
  std::function<void()> on_space_;
};

}  // namespace kirari::media
