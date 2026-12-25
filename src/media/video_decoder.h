// Video decoding with libavcodec: hardware through an ordered list of attempts, software fallback if the list
// allows it, a named refusal if nothing works.
//
// By default NVDEC copies each image into the CUDA pool (nvdec.c:568, av_frame_make_writable). With
// DecoderOptions::direct_surfaces, it sets AV_HWACCEL_FLAG_UNSAFE_OUTPUT: the image is the output surface
// mapped by cuvidMapVideoFrame, returned at unmapping when its last reference drops (frame->buf[1]). The
// decode surface, for its part, is no longer held by the returned image (decode.c:724), only by the decoder's
// DPB: it does not run short of them, and a held image is never rewritten. Only the output surfaces are fixed
// in number (the pool, 64 at most): the downstream holds at most direct_surfaces of them, and extra_hw_frames
// rises to that number.
#pragma once

#include <expected>
#include <memory>
#include <optional>
#include <span>

#include "core/frame.h"
#include "core/types.h"
#include "media/hw_api.h"
#include "media/packet.h"
#include "media/track.h"

namespace kirari::media {

// Threads of a background decode (shot pre-analysis, calibration images): half the cores, from 2 to 4, so as
// not to compete with rendering for cores, under Windows as elsewhere.
int background_decoder_threads();

class VideoDecoder {
 public:
  // Tries options.attempts in order; the discarded attempts stay in rejected().
  static std::expected<VideoDecoder, Refusal> open(const TrackInfo& track, const DecoderOptions& options);

  VideoDecoder(VideoDecoder&&) noexcept;
  VideoDecoder& operator=(VideoDecoder&&) noexcept;
  ~VideoDecoder();

  // API that really decodes: Software after a fallback in get_format. A fallback before the first image
  // reopens the decoder in software on its threads (the hardware context only has one) and replays the
  // packets already sent: 10-bit H.264 under NVDEC, for example.
  HwApi api() const;
  // Threads of the current decoder: 1 under a hardware API.
  int threads() const;
  std::span<const Attempt> rejected() const;
  // Data errors (AVERROR_INVALIDDATA) passed since opening, logged. A damaged stream loses images but
  // continues, with or without frame threads: these errors come out when sending a packet or receiving an
  // image.
  int data_errors() const;
  // Surfaces reserved by the hwaccel (initial pool size of its AVHWFramesContext), extra_hw_frames included;
  // 0 in software or before the first image. Under NVDEC, it is ulNumDecodeSurfaces before its limit of 32.
  // Tests only.
  int hw_surfaces() const;
  // True if NVDEC returns its surfaces without copy (DecoderOptions::direct_surfaces).
  bool direct_surfaces() const;

  // Sends a packet of the track; to call when receive() returned std::nullopt.
  std::expected<void, Refusal> send(const Packet& packet);
  // End of stream: receive() returns the remaining images, then drained() becomes true.
  std::expected<void, Refusal> send_end();
  // Next image, without identity or epoch; std::nullopt if a packet is needed.
  std::expected<std::optional<DecodedFrame>, Refusal> receive();
  bool drained() const;
  // Exact seek: an image that ends before this target is dropped as soon as it leaves the decoder, before the
  // copy into host memory and the conversion, which it would only pay for to be dropped. The last dropped one
  // comes out again at the end of stream (the target is then after the last image). Interlaced images all
  // pass (bwdif needs the image before). std::nullopt: nothing dropped here anymore.
  void skip_before(std::optional<std::int64_t> target_us);
  // On seek: empties the decoder without reopening it.
  void flush();
  // For the tests, before the first packet: the open software decoder behaves like hardware decoder api (one
  // thread, GOP kept, software resume on the requested threads), and receiving image after_frames (from 0)
  // returns error, once, like a driver that gives up mid-playback.
  std::expected<void, Refusal> fail_as_hardware(HwApi api, int after_frames, int error);

 private:
  struct State;
  explicit VideoDecoder(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

}  // namespace kirari::media
