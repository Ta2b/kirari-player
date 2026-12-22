// The gpu thread as app sees it: it receives decoded frames from media, writes the ring and sends each
// RingFrame to the main thread.
//
// The real stage is UpscaleStage (ring_stage.h, upscale_stage.h), made by the VideoStageFactory of
// video_stage.h (VideoStageFactory, player.cpp); tests replace it with a double (tests/unit/app/doubles.h).
#pragma once

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>

#include "core/clock.h"
#include "core/frame.h"
#include "core/messages.h"
#include "core/ring.h"
#include "core/thread.h"
#include "core/types.h"
#include "media/track.h"

namespace kirari::app::play {

// Where the gpu thread pushes its frames, from its thread. false: main's mailbox is full, the slot stays with
// gpu, which will retry.
class RingSink {
 public:
  virtual ~RingSink() = default;
  virtual bool try_push(const RingFrame& frame) = 0;
};

class VideoStage {
 public:
  virtual ~VideoStage() = default;
  // The sink of decoded frames, which media calls from the source thread.
  virtual FrameSink& frames() = 0;
  virtual bool post(const SlotFree& free) = 0;
  virtual bool post(const Flush& flush) = 0;
  virtual bool post(const Command& command) = 0;
  // The end of the stream: the frames already pushed are the last of the epoch.
  virtual bool post(const StreamEnd& /*end*/) { return true; }
  // Every frame received is written into the ring and its RingFrame posted (or never will be: the last frame
  // of a stage that waits for the next one). Read by main after StreamEnded: the end of an export. A double
  // without a queue always is.
  virtual bool idle() const { return true; }
  // The frame whose size the stage refused (SourceResized), without its pixels: what the chain reopens on.
  // Read by main once it has received the refusal, which is posted after it is set.
  virtual const std::optional<DecodedFrame>& resized() const {
    static const std::optional<DecodedFrame> none;
    return none;
  }
};

// What the gpu thread's factory receives.
struct VideoStageInit {
  const media::TrackInfo* track = nullptr;  // the chosen video track
  RingSink* ring = nullptr;                 // main's mailbox
  std::function<void()> credit;             // gives a place back to the source thread
  ThreadReport report;                      // refusal and thread stop
  const MasterClock* clock = nullptr;       // master clock of the playback; outlives the thread
};
using VideoStageFactory = std::function<std::expected<std::unique_ptr<VideoStage>, Refusal>(VideoStageInit)>;

}  // namespace kirari::app::play
