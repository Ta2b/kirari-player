// What the demuxer hands to the audio thread. Structures specific to the module: audio does not depend on
// media, app translates its packets into this format.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace kirari::audio {

// Stream parameters, copied from AVCodecParameters by the demuxing side.
struct AudioCodecInfo {
  std::string codec;               // FFmpeg descriptor name: "aac", "flac", "pcm_s16le"…
  int sample_rate = 0;             // 0: read from the stream
  int channels = 0;                // 0: read from the stream
  std::uint64_t channel_mask = 0;  // AV_CH_* mask; 0: default layout
  int block_align = 0;
  int bits_per_coded_sample = 0;
  std::int64_t bit_rate = 0;
  std::vector<std::uint8_t> extradata;
};

// A packet's side data (AVPacketSideDataType): encoder priming and padding (SKIP_SAMPLES), new extradata,
// parameter change.
struct AudioSideData {
  int type = 0;
  std::vector<std::uint8_t> bytes;
};

// A compressed packet, timestamped in microseconds.
struct AudioPacket {
  std::vector<std::uint8_t> data;
  std::vector<AudioSideData> side_data;
  std::optional<std::int64_t> pts_us;  // absent: follows the previous packet
  std::uint32_t epoch = 0;             // Flush epoch; a packet from a past epoch is dropped
  // Opening or exact seek: where playback starts. The samples before it are dropped after decoding, and the
  // clock starts there even if the first sound comes later.
  std::optional<std::int64_t> discard_before_us;
};

// Opens a track's decoder: at the first stream, then at each track change. from_epoch: the track applies from
// this epoch on, set before the Flush of the seek that opens it; its packets never go through the old track's
// decoder. 0: right away.
struct AudioTrack {
  AudioCodecInfo codec;
  std::uint32_t from_epoch = 0;
};

// End of the track: the decoder returns its last frames, then the clock continues without audio instead of
// stopping for lack of samples.
struct EndOfStream {
  std::uint32_t epoch = 0;
};

}  // namespace kirari::audio
