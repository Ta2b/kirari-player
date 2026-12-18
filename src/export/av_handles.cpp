// The export's FFmpeg tools (av_handles.h): UTF-8 paths, named refusals, colors to FFmpeg, and a source's
// color, guessed like mpv when its tags are missing.
#include "export/av_handles.h"

#include <array>
#include <format>
#include <utility>

#include "core/utf8_path.h"
#include "kernels/spec/color.h"

extern "C" {
#include <libavutil/error.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/rational.h>
}

namespace kirari::exporter {

// --- Paths, refusals and formats ---

AVPixelFormat pixel_format(Layout layout) {
  switch (layout) {
    case Layout::P010:
      return AV_PIX_FMT_P010LE;
    case Layout::Nv12:
      return AV_PIX_FMT_NV12;
    case Layout::Yuv420p10:
      return AV_PIX_FMT_YUV420P10LE;
  }
  return AV_PIX_FMT_NONE;
}

// --- Color to FFmpeg ---

AvColor av_color(const ColorInfo& color) {
  AvColor out;
  switch (color.primaries) {
    case Primaries::Bt709:
      out.primaries = AVCOL_PRI_BT709;
      break;
    case Primaries::Bt601_625:
      out.primaries = AVCOL_PRI_BT470BG;
      break;
    case Primaries::Bt601_525:
      out.primaries = AVCOL_PRI_SMPTE170M;
      break;
    case Primaries::Bt2020:
      out.primaries = AVCOL_PRI_BT2020;
      break;
    case Primaries::DciP3:
      out.primaries = AVCOL_PRI_SMPTE431;
      break;
    case Primaries::DisplayP3:
      out.primaries = AVCOL_PRI_SMPTE432;
      break;
  }
  switch (color.transfer) {
    case Transfer::Bt1886:
      out.transfer = AVCOL_TRC_BT709;
      break;
    case Transfer::Srgb:
      out.transfer = AVCOL_TRC_IEC61966_2_1;
      break;
    case Transfer::Linear:
      out.transfer = AVCOL_TRC_LINEAR;
      break;
    case Transfer::Pq:
      out.transfer = AVCOL_TRC_SMPTE2084;
      break;
    case Transfer::Hlg:
      out.transfer = AVCOL_TRC_ARIB_STD_B67;
      break;
  }
  switch (color.matrix) {
    case ColorMatrix::Bt601:
      out.matrix = AVCOL_SPC_BT470BG;
      break;
    case ColorMatrix::Bt2020Ncl:
      out.matrix = AVCOL_SPC_BT2020_NCL;
      break;
    case ColorMatrix::Bt709:
    case ColorMatrix::Rgb:  // converted images are always YUV
      out.matrix = AVCOL_SPC_BT709;
      break;
  }
  out.range = color.range == ColorRange::Full ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
  switch (color.siting) {
    case ChromaSiting::Left:
      out.siting = AVCHROMA_LOC_LEFT;
      break;
    case ChromaSiting::Center:
      out.siting = AVCHROMA_LOC_CENTER;
      break;
    case ChromaSiting::TopLeft:
      out.siting = AVCHROMA_LOC_TOPLEFT;
      break;
  }
  return out;
}

// --- Source color ---

namespace {

// The container's primaries; unstated, those the matrix assumes.
Primaries primaries_of(const AVCodecParameters& video, ColorMatrix matrix) {
  switch (video.color_primaries) {
    case AVCOL_PRI_BT709:
      return Primaries::Bt709;
    case AVCOL_PRI_BT470BG:
      return Primaries::Bt601_625;
    case AVCOL_PRI_SMPTE170M:
    case AVCOL_PRI_SMPTE240M:
      return Primaries::Bt601_525;
    case AVCOL_PRI_BT2020:
      return Primaries::Bt2020;
    case AVCOL_PRI_SMPTE431:
      return Primaries::DciP3;
    case AVCOL_PRI_SMPTE432:
      return Primaries::DisplayP3;
    default:
      if (matrix == ColorMatrix::Bt2020Ncl) return Primaries::Bt2020;
      if (matrix == ColorMatrix::Bt601)
        return video.height == 576 ? Primaries::Bt601_625 : Primaries::Bt601_525;
      return Primaries::Bt709;
  }
}

}  // namespace

ColorInfo color_of(const AVCodecParameters& video) {
  ColorInfo out;  // video levels, BT.709, BT.1886, chroma on the left
  const bool sd = kernels::sd_size(video.width, video.height);
  switch (video.color_space) {
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:
      out.matrix = ColorMatrix::Bt601;
      break;
    case AVCOL_SPC_BT2020_NCL:
      out.matrix = ColorMatrix::Bt2020Ncl;
      break;
    case AVCOL_SPC_BT709:
    case AVCOL_SPC_RGB:
      break;
    default:
      if (sd) out.matrix = ColorMatrix::Bt601;
      break;
  }
  out.primaries = primaries_of(video, out.matrix);
  switch (video.color_trc) {
    case AVCOL_TRC_SMPTE2084:
      out.transfer = Transfer::Pq;
      break;
    case AVCOL_TRC_ARIB_STD_B67:
      out.transfer = Transfer::Hlg;
      break;
    case AVCOL_TRC_IEC61966_2_1:
      out.transfer = Transfer::Srgb;
      break;
    case AVCOL_TRC_LINEAR:
      out.transfer = Transfer::Linear;
      break;
    default:
      break;
  }
  switch (video.chroma_location) {
    case AVCHROMA_LOC_CENTER:
      out.siting = ChromaSiting::Center;
      break;
    case AVCHROMA_LOC_TOPLEFT:
      out.siting = ChromaSiting::TopLeft;
      break;
    case AVCHROMA_LOC_UNSPECIFIED:  // like media/color.cpp (map_siting): centered in full range
      if (video.color_range == AVCOL_RANGE_JPEG) out.siting = ChromaSiting::Center;
      break;
    default:
      break;
  }
  // HDR10: the mastering display and light levels the container carries, joined at the encoder
  // (video_encoder.cpp: hdr_side_data) so that the exported file keeps them.
  if (out.transfer == Transfer::Pq || out.transfer == Transfer::Hlg) {
    const auto rational = [](AVRational r) { return r.den != 0 ? static_cast<float>(av_q2d(r)) : 0.0F; };
    HdrMetadata hdr;
    bool found = false;
    if (const AVPacketSideData* side = av_packet_side_data_get(
            video.coded_side_data, video.nb_coded_side_data, AV_PKT_DATA_MASTERING_DISPLAY_METADATA)) {
      const auto& display = *reinterpret_cast<const AVMasteringDisplayMetadata*>(side->data);
      if (display.has_primaries != 0) {
        for (std::size_t i = 0; i < 3; ++i) {
          hdr.primaries_xy[2 * i] = rational(display.display_primaries[i][0]);
          hdr.primaries_xy[2 * i + 1] = rational(display.display_primaries[i][1]);
        }
        hdr.white_xy = {rational(display.white_point[0]), rational(display.white_point[1])};
      }
      if (display.has_luminance != 0) {
        hdr.max_luminance = rational(display.max_luminance);
        hdr.min_luminance = rational(display.min_luminance);
      }
      found = true;
    }
    if (const AVPacketSideData* side = av_packet_side_data_get(
            video.coded_side_data, video.nb_coded_side_data, AV_PKT_DATA_CONTENT_LIGHT_LEVEL)) {
      const auto& level = *reinterpret_cast<const AVContentLightMetadata*>(side->data);
      hdr.max_cll = static_cast<float>(level.MaxCLL);
      hdr.max_fall = static_cast<float>(level.MaxFALL);
      found = true;
    }
    if (found) out.hdr = hdr;
  }
  return out;
}

}  // namespace kirari::exporter
