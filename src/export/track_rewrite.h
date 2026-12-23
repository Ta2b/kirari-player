// A copied track rewritten packet by packet, where the container does not take what the source stores
// (track_copy.h): a disc's LPCM as little-endian PCM, the same samples in FFmpeg's channel order, which is
// the files'; an MP4's text as SubRip. Each packet keeps its instant. Internal to the module.
#pragma once

#include <cstdint>
#include <expected>
#include <vector>

#include "core/types.h"
#include "export/av_handles.h"
#include "export/track_copy.h"

namespace kirari::exporter {

class TrackRewrite {
 public:
  // how: Pcm or SubRip. Refused: EncodeFailed, a decoder or an encoder that does not open.
  static std::expected<TrackRewrite, Refusal> open(const AVStream& source, TrackCopy how);
  // The parameters of the written track.
  std::expected<void, Refusal> describe(AVCodecParameters& out) const;
  // Replaces the source's packet. False: nothing to write for it, a silence between two subtitles or damaged
  // data.
  bool rewrite(AVPacket& packet);

 private:
  TrackRewrite() = default;
  bool rewrite_sound(const AVPacket& packet);
  bool rewrite_text(const AVPacket& packet);

  AVRational time_base_{1, 1'000'000};  // the source track's
  CodecContextPtr decoder_;
  CodecContextPtr encoder_;
  FramePtr frame_;
  PacketPtr made_;
  std::vector<std::uint8_t> text_;  // SubRip: what the encoder fills
  bool changed_ = false;            // the sound left the format the file announces, said once
};

}  // namespace kirari::exporter
