// Le thread gpu vu par app : il reçoit les images décodées de media, écrit le ring et
// envoie chaque RingFrame au thread main.
//
// L'étage réel est UpscaleStage (ring_stage.h, upscale_stage.h), fabriqué par la VideoStageFactory
// de video_stage.h (VideoStageFactory, player.cpp) ; les tests le remplacent par une doublure
// (tests/unit/app/doubles.h).
#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>

#include "core/clock.h"
#include "core/frame.h"
#include "core/messages.h"
#include "core/ring.h"
#include "core/thread.h"
#include "core/types.h"
#include "media/track.h"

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

// Ce que reçoit la fabrique du thread gpu.
struct VideoStageInit {
  const media::TrackInfo* track = nullptr;  // la piste vidéo choisie
  RingSink* ring = nullptr;                 // boîte de main
  std::function<void()> credit;             // rend une place au thread source
  ThreadReport report;                      // refus et arrêt du thread
  const MasterClock* clock = nullptr;       // horloge maître de la lecture ; vit plus longtemps que le thread
};
using VideoStageFactory = std::function<std::expected<std::unique_ptr<VideoStage>, Refusal>(VideoStageInit)>;

}  // namespace kirari::app::play
