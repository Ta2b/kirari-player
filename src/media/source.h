// Source thread: reads the file, decodes the video track, delivers images to gpu through a FrameSink and
// audio and subtitle packets through PacketSinks.
//
// Protocol with app:
// - Flush{e}: the held image and packet are dropped; those delivered afterwards carry epoch e, which must
//   increase. app also sends it to gpu, audio and subs. Nothing leaves until the following cmd::Seek: without
//   this wait, an image from the old position would leave under the new epoch between the two messages. app
//   therefore always sends Flush then Seek, even toward the displayed position (Plan change); the Inbox keeps
//   this order.
// - cmd::Seek: repositions. Exact: keyframe displayed at or before the target, then decoding and dropping
//   until the image visible at the target. Fast: closest keyframe. A refused Seek is reported (`recoverable`
//   refusal) and playback resumes where it was.
// - File read error: retried by the Demuxer; if it lasts, `recoverable` refusal, then the decoder returns its
//   last images and the end of stream is reported, as at the end of the file. Any other refusal stops the
//   source.
// - ReadOn: where the timestamps of the file start over (SourceLinks::restarts, media/splice_finder.h), the
//   stream is reported ended, with ReadExtent::restarts_us; once it has been played, app sends Flush{e} then
//   ReadOn, and what follows leaves under epoch e, without a repositioning.
// - cmd::Quit, or the std::jthread's stop: the loop ends.
// - Credit: a consumer freed a slot; the thread retries its delivery.
// The other commands (pause, frame step, relative seek) are translated in app, which knows the displayed
// position, into an absolute cmd::Seek.
//
// Side tracks (audio, subtitles): the video is decoded in the same loop as the file reading, so a full side
// queue would also stop the video. Three rules keep it from blocking playback:
// - Priming: from the start, or from a Seek, until gpu accepts the epoch's first image, the source never
//   waits for a side queue. A refused packet goes into a FIFO reserve per track, offered again at each round,
//   capped in bytes (SourceLinks::reserve_bytes) and emptied at Flush and Seek. The decoder still holds back
//   its first images (frame threads, B-frames) and an exact seek decodes and drops up to the target: hundreds
//   of audio packets can precede the first image. Beyond the cap: PacketBacklog refusal, which stops the
//   source and playback (not a `recoverable` refusal).
// - Afterwards, a full queue makes the source wait for its Credit as soon as gpu refuses an image, or the
//   reserve reaches half its cap: this is what aligns file reading on the audio clock, without starving the
//   video of packets on a badly interleaved file.
// - Read-ahead: an image gpu refuses waits for the clock, which can wait for a sound further in the file (a
//   hole, a late start, a broadcast or a Blu-ray that puts the picture up to a second before its sound).
//   While the audio sink lacks packets up to that image, the source reads on, bounded, and keeps the video
//   packets for later.
// In return, each consumer removes its packets at its own pace, never according to the video (PacketSink's
// contract in media/packet.h): an audio module that waited for the first image to empty its queue would block
// the source as soon as priming ends.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <thread>
#include <vector>

#include "core/frame.h"
#include "core/inbox.h"
#include "core/messages.h"
#include "core/types.h"
#include "media/demuxer.h"
#include "media/packet.h"
#include "media/read_extent.h"
#include "media/video_decoder.h"

namespace kirari::media {

// After a Flush: goes on past the place where the timestamps start over.
struct ReadOn {};

using SourceInbox = Inbox<Credit, Command, Flush, ReadOn>;

// Mailbox bounds: Credit, Command, Flush, ReadOn. A Credit refused on a full bound is lossless: another one
// is already waiting in the mailbox.
inline constexpr SourceInbox::Bounds kSourceInboxBounds{8, 16, 4, 4};

// What the source thread reports, from its thread: the implementation pushes into app's mailbox.
class SourceListener {
 public:
  virtual ~SourceListener() = default;
  virtual void end_of_stream(std::uint32_t epoch, const ReadExtent& read) = 0;
  virtual void failed(const Refusal& refusal) = 0;
  // on: an image finds no room and every packet read before it is delivered, so nothing more is read; false
  // once it has left. Called for each change.
  virtual void held_back(bool /*on*/) {}
};

struct PacketRoute {
  int track = -1;
  PacketSink* sink = nullptr;
};

// Decoded images the source thread holds at most: the one gpu refused, and the last one dropped by an exact
// seek (delivered if the end of stream comes before the target).
inline constexpr int kSourceHeldFrames = 2;

inline constexpr std::size_t kDefaultReserveBytes = std::size_t{64} << 20U;
inline constexpr std::size_t kMinReserveBytes = std::size_t{64} << 10U;
inline constexpr std::size_t kMaxReserveBytes = std::size_t{1} << 30U;

// The thread's consumers: they must live longer than it.
struct SourceLinks {
  FrameSink* frames = nullptr;
  SourceListener* listener = nullptr;
  std::vector<PacketRoute> packets;  // audio and subtitle tracks to deliver
  // The sound and subtitle tracks nobody takes are read too, for the end of stream to say how far the file
  // goes (ReadExtent): without them, a picture that ends before its sound looks like a file cut there.
  bool measure_all = false;
  // Cap of the priming reserve, all side tracks included (packet footprint): 10 s of TrueHD fit in 64 MiB.
  // [64 KiB, 1 GiB].
  std::size_t reserve_bytes = kDefaultReserveBytes;
  // A Flush and a Seek are on their way: nothing leaves before them. The start of the file would be decoded
  // for nothing, and its frames, at another size than those of the target, would refuse the chain.
  bool from_seek = false;
  // Reading starts in the middle of the file (Demuxer::seek_byte): the timestamps there have an origin of
  // their own, playback starts at the first sound or frame and not at 0.
  bool mid_file = false;
  // The stream ends where the timestamps of the file start over, and goes on after a ReadOn: a clock that has
  // passed them would find late, and skip, all that follows. Without it, the timestamps leave as they are.
  bool restarts = false;
};

// What the thread owns: the open file and the decoder of its video track.
struct SourceMedia {
  Demuxer demuxer;
  VideoDecoder decoder;
  int video_track = -1;
};

// Opens the decoder of the chosen video track.
std::expected<SourceMedia, Refusal> open_source(Demuxer demuxer, int video_track,
                                                const DecoderOptions& options);

class SourceThread {
 public:
  // Checks the links (routed audio or subtitle tracks, non-null sinks), limits reading to the useful tracks,
  // then starts the thread. The mailbox exists before it, so that consumers know where to return their
  // Credits, and must outlive it.
  static std::expected<std::unique_ptr<SourceThread>, Refusal> start(SourceMedia media, SourceLinks links,
                                                                     SourceInbox& inbox);

  SourceThread(const SourceThread&) = delete;
  SourceThread& operator=(const SourceThread&) = delete;
  ~SourceThread() = default;  // the std::jthread requests the stop and waits

 private:
  SourceThread() = default;

  std::jthread thread_;
};

}  // namespace kirari::media
