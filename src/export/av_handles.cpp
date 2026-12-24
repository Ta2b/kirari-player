// The export's layouts and colors in FFmpeg's terms (av_handles.h).
#include "export/av_handles.h"

namespace kirari::exporter {

// --- Formats ---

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

}  // namespace kirari::exporter
