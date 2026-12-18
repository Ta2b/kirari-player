// Reserve of the audio and subtitle packets their sink refused while an epoch is priming. Internal to the
// module: SourceLoop owns it.
//
// One queue per track, in file order: a packet only leaves after those of its track already held. The ceiling
// covers the sum of the footprints of all tracks; exceeding it is a PacketBacklog refusal, never a wait.
// Packets carry the epoch of their delivery, not of their reading.
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <span>
#include <vector>

#include "core/types.h"
#include "media/packet.h"

namespace kirari::media {

class PacketReserve {
 public:
  // sinks[i] receives the packets of routed track i; max_bytes bounds the reserve.
  PacketReserve(std::span<PacketSink* const> sinks, std::size_t max_bytes);

  // Delivers what it can, track by track and in order, under `epoch`. true: the reserve is empty.
  bool offer(std::uint32_t epoch);

  // Delivers `packet` to track `route` under `epoch`, or keeps it behind those it already holds.
  // PacketBacklog if the ceiling is exceeded: the reserve is then emptied, and the source stops until the
  // next Seek.
  std::expected<void, Refusal> route(std::size_t route, Packet packet, std::uint32_t epoch);

  // On Flush and on Seek: what is held belongs to the old position.
  void clear();

  bool empty() const { return bytes_ == 0; }
  std::size_t bytes() const { return bytes_; }
  std::size_t held(std::size_t route) const { return lanes_[route].packets.size(); }

 private:
  struct Lane {
    PacketSink* sink;
    std::deque<Packet> packets;
  };

  std::vector<Lane> lanes_;
  std::size_t max_bytes_;
  std::size_t bytes_ = 0;
};

}  // namespace kirari::media
