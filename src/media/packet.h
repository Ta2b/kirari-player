// Compressed packets of the audio and subtitle tracks, delivered by the source thread to the modules that
// decode them. No FFmpeg header here.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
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
  // Side packet at opening or after an exact seek: the instant where playback starts. What precedes it is
  // dropped after decoding.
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
  // Saturated: a forged file's timestamps near the limits must not overflow.
  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
  constexpr std::int64_t kMin = std::numeric_limits<std::int64_t>::min();
  const std::int64_t duration = std::max<std::int64_t>(packet.duration_us, 0);
  const std::int64_t end = packet.pts_us > kMax - duration ? kMax : packet.pts_us + duration;
  const std::int64_t limit = *trim_before < kMin + kAudioPrerollUs ? kMin : *trim_before - kAudioPrerollUs;
  return end < limit;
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
  // The picture follows this sink, and none of the epoch's packets it received reaches pts_us: the source
  // reads on to its next one even when no image can leave. Called from the source thread.
  virtual bool lacks(std::uint32_t /*epoch*/, std::int64_t /*pts_us*/) const { return false; }
};

}  // namespace kirari::media
