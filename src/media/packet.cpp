// Packets of the side tracks (packet.h).
#include "media/packet.h"

extern "C" {
#include <libavcodec/packet.h>
}

namespace kirari::media {

std::span<const std::byte> Packet::data() const {
  if (!av || av->data == nullptr || av->size <= 0) return {};
  return std::as_bytes(std::span(av->data, static_cast<std::size_t>(av->size)));
}

std::size_t Packet::footprint() const {
  return data().size() + kPacketOverhead;
}

}  // namespace kirari::media
