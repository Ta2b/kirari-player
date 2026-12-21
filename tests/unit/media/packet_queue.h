// A side track's queue bounded in duration and in bytes, for the tests: it plugs the source thread's
// PacketSink into a consumer that removes packets from its own thread, and exercises the source's
// back-pressure (Credit after a refusal). The player's sinks are the audio and subtitle bridges.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>

#include "core/types.h"
#include "media/packet.h"

namespace kirari::media {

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
