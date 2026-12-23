// FFmpeg tools of the module (av_util.h): named refusals, timestamps in microseconds computed at the bounds
// of int64, chroma of a track.
#include "media/av_util.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <format>
#include <limits>

extern "C" {
#include <libavutil/error.h>
#include <libavutil/mathematics.h>
#include <libavutil/pixdesc.h>
}

namespace kirari::media {

namespace {

constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
constexpr std::int64_t kMin = std::numeric_limits<std::int64_t>::min();

}  // namespace

// a + b, clamped to [INT64_MIN, INT64_MAX] (std::add_sat only arrives in C++26).
std::int64_t add_saturated(std::int64_t a, std::int64_t b) {
  if (b > 0 && a > kMax - b) return kMax;
  if (b < 0 && a < kMin - b) return kMin;
  return a + b;
}

// av_rescale_q returns INT64_MIN (AV_NOPTS_VALUE) when the result overflows, and subtracting the offset from
// it would be undefined. An overflow stays "without timestamp", the offset is saturated.
std::int64_t to_us(std::int64_t ts, AVRational time_base, std::int64_t start_us) {
  if (ts == AV_NOPTS_VALUE) return kNoPts;
  const std::int64_t us = av_rescale_q(ts, time_base, kMicroseconds);
  if (us == AV_NOPTS_VALUE) return kNoPts;
  const std::int64_t shifted = add_saturated(us, start_us == kNoPts ? kMax : -start_us);
  return shifted == kNoPts ? kNoPts + 1 : shifted;  // a saturated value is not "without timestamp"
}

std::int64_t from_us(std::int64_t us, AVRational time_base, std::int64_t start_us) {
  const auto down = static_cast<AVRounding>(AV_ROUND_DOWN | AV_ROUND_PASS_MINMAX);
  return av_rescale_q_rnd(add_saturated(us, start_us), kMicroseconds, time_base, down);
}

std::int64_t duration_to_us(std::int64_t duration, AVRational time_base) {
  if (duration == AV_NOPTS_VALUE || duration <= 0) return 0;
  return std::max<std::int64_t>(0, av_rescale_q(duration, time_base, kMicroseconds));
}

std::optional<LumaPlane> luma_plane_of(const AVFrame& frame) {
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame.format));
  constexpr int kBlocked = AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_RGB;
  if (desc == nullptr || frame.data[0] == nullptr || (desc->flags & kBlocked) != 0 ||
      (desc->flags & AV_PIX_FMT_FLAG_PLANAR) == 0)
    return std::nullopt;
  const int bits = desc->comp[0].depth;
  if (bits < 8 || bits > 16) return std::nullopt;
  return LumaPlane{.data = frame.data[0],
                   .stride = frame.linesize[0],
                   .width = frame.width,
                   .height = frame.height,
                   .sample_bytes = bits > 8 ? 2 : 1,
                   .bits = bits};
}

bool chroma_beyond_420(const AVCodecParameters& av) {
  if (const AVPixFmtDescriptor* format = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(av.format)))
    return format->nb_components >= 3 && (format->log2_chroma_w != 1 || format->log2_chroma_h != 1);
  switch (av.codec_id) {
    case AV_CODEC_ID_HEVC:
      return av.profile == AV_PROFILE_HEVC_REXT;
    case AV_CODEC_ID_VP9:
      return av.profile == AV_PROFILE_VP9_1 || av.profile == AV_PROFILE_VP9_3;
    case AV_CODEC_ID_AV1:
      return av.profile == AV_PROFILE_AV1_HIGH || av.profile == AV_PROFILE_AV1_PROFESSIONAL;
    default:
      return false;
  }
}

}  // namespace kirari::media
