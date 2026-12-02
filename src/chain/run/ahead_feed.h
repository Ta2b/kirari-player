// Les images de la réserve (span_reserve.h) : un second décodage du même fichier, qui court devant la
// lecture. La lecture garde son propre flux, de quelques images ; celui-ci est lu par l'étage gpu quand il a
// de la marge, sur son thread. Implémenté par app/play/player/ahead_source.h autour d'un second thread
// source.
#pragma once

#include <cstdint>
#include <optional>

#include "core/frame.h"

namespace kirari::app::play {

class AheadFeed {
 public:
  virtual ~AheadFeed() = default;
  // L'image suivante déjà décodée, sans attendre ; rien si le décodage n'en a pas encore.
  virtual std::optional<DecodedFrame> pop() = 0;
  // Reprend le décodage à pts (un saut de la lecture), sous l'époque epoch : les images d'avant sont jetées.
  virtual void restart(std::uint32_t epoch, std::int64_t pts_us) = 0;
};

}  // namespace kirari::app::play
