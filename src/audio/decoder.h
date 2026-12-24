// Audio decoding through libavcodec, then conversion to the queue format.
#pragma once

#include <expected>
#include <memory>
#include <vector>

#include "audio/converter.h"
#include "audio/packet.h"
#include "audio/pcm.h"
#include "core/types.h"

struct AVCodecContext;
struct AVFrame;
struct AVPacket;

namespace kirari::audio {

class AudioDecoder {
 public:
  // Refuses a codec without a decoder (AudioCodecUnavailable), a stream or an output out of bounds.
  static std::expected<AudioDecoder, Refusal> open(const AudioCodecInfo& codec, PcmFormat output);

  AudioDecoder(AudioDecoder&&) noexcept;
  AudioDecoder& operator=(AudioDecoder&&) noexcept;
  ~AudioDecoder();

  // Decodes a packet; returns zero, one or several blocks in the output format.
  std::expected<std::vector<PcmBlock>, Refusal> decode(const AudioPacket& packet);
  // End of stream: returns what the decoder and the resampler were holding.
  std::expected<std::vector<PcmBlock>, Refusal> drain();
  // Seek: forgets the current packets and the resampler's state.
  void flush();
  // The speed of the frames to come (PcmConverter::set_speed).
  void set_speed(double speed) { converter_.set_speed(speed); }
  PcmFormat output() const { return converter_.output(); }

 private:
  struct Free {
    void operator()(AVCodecContext* context) const;
    void operator()(AVPacket* packet) const;
    void operator()(AVFrame* frame) const;
  };

  explicit AudioDecoder(PcmFormat output);
  std::expected<std::vector<PcmBlock>, Refusal> receive();

  std::unique_ptr<AVCodecContext, Free> context_;
  std::unique_ptr<AVPacket, Free> packet_;
  std::unique_ptr<AVFrame, Free> frame_;
  PcmConverter converter_;
};

}  // namespace kirari::audio
