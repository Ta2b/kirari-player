// Le thread gpu vu par app : il reçoit les images décodées de media, écrit le ring et
// envoie chaque RingFrame au thread main.
//
// L'étage réel est UpscaleStage (ring_stage.h, upscale_stage.h), fabriqué par la VideoStageFactory
// de player/pipeline.h ; les tests le remplacent par une doublure (tests/unit/app/doubles.h).
#pragma once

#include <cstdint>

#include "core/frame.h"
#include "core/messages.h"
#include "core/ring.h"

namespace kirari::app::play {

// Où le thread gpu pousse ses images, depuis son thread. false : la boîte de main est
// pleine, le slot reste à gpu qui réessaiera.
class RingSink {
 public:
  virtual ~RingSink() = default;
  virtual bool try_push(const RingFrame& frame) = 0;
};

class VideoStage {
 public:
  virtual ~VideoStage() = default;
  // Le puits des images décodées, que media appelle depuis le thread source.
  virtual FrameSink& frames() = 0;
  virtual bool post(const SlotFree& free) = 0;
  virtual bool post(const Flush& flush) = 0;
  virtual bool post(const Command& command) = 0;
  // La fin du flux : les images déjà poussées sont les dernières de l'époque.
  virtual bool post(const StreamEnd& /*end*/) { return true; }
  // Toute image reçue est écrite dans le ring et sa RingFrame postée (ou ne le sera jamais : la
  // dernière image d'un étage qui attend la suivante). Lu par main après StreamEnded : la fin d'un
  // export. Une doublure sans file d'attente l'est toujours.
  virtual bool idle() const { return true; }
};

}  // namespace kirari::app::play
