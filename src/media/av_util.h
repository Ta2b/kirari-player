// FFmpeg tools internal to the module: RAII ownership, time in microseconds, named refusals from an AVERROR
// code. Only media's .cpp files include it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
}

#include "av/av_handles.h"
#include "core/types.h"
#include "media/track.h"

namespace kirari::media {

using av::av_error_text;
using av::BufferPtr;
using av::CodecContextPtr;
using av::FormatPtr;
using av::FramePtr;
using av::kMicroseconds;
using av::PacketFree;
using av::PacketPtr;
using av::refuse_av;

// Timestamp of a stream in microseconds from the start of the file; kNoPts stays kNoPts.
std::int64_t to_us(std::int64_t ts, AVRational time_base, std::int64_t start_us);
// Inverse of to_us, to aim at a position in a stream. Rounded down: an AVSEEK_FLAG_BACKWARD seek must never
// aim after the target.
std::int64_t from_us(std::int64_t us, AVRational time_base, std::int64_t start_us);
// Duration of a stream in microseconds, 0 if unknown or negative.
std::int64_t duration_to_us(std::int64_t duration, AVRational time_base);

// Computations at the limits for container timestamps. The distance can exceed INT64_MAX.
std::int64_t add_saturated(std::int64_t a, std::int64_t b);
constexpr std::uint64_t time_distance(std::int64_t a, std::int64_t b) {
  const auto x = static_cast<std::uint64_t>(a), y = static_cast<std::uint64_t>(b);
  return a < b ? y - x : x - y;
}

// The luma of an image in host memory, for the meters that read its fields.
struct LumaPlane {
  const std::uint8_t* data = nullptr;
  std::ptrdiff_t stride = 0;
  int width = 0;
  int height = 0;
  int sample_bytes = 1;  // 1 or 2, little-endian
  int bits = 8;
};
// Nothing for a format without a separate luma plane of 8 to 16 bits (hardware, RGB, packed).
std::optional<LumaPlane> luma_plane_of(const AVFrame& frame);

// A track whose chroma is not 4:2:0 (HEVC RExt 4:4:4, VP9 profiles 1 and 3, AV1 High and Professional, and on
// RTX 50 4:2:2 HEVC): NVDEC decodes it as yuv444p, p210 or nv16, which CUDA ingestion does not take in CUDA
// memory (NV12, P010, P016 only). Software decoding converts it. The track's format is authoritative; if
// unknown, the profile.
bool chroma_beyond_420(const AVCodecParameters& av);

}  // namespace kirari::media
