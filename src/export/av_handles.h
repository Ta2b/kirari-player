// Outils FFmpeg internes au module : la propriété et les refus de av/av_handles.h, les couleurs de
// core/frame.h vers celles de FFmpeg. Seuls les .cpp de export l'incluent.
#pragma once

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}

#include "av/av_handles.h"
#include "core/frame.h"
#include "core/types.h"
#include "export/encoder_choice.h"

namespace kirari::exporter {

using av::av_error_text;
using av::BufferPtr;
using av::CodecContextPtr;
using av::FormatPtr;
using av::FramePtr;
using av::kMicroseconds;
using av::PacketPtr;
using av::refuse_av;

// Le format de pixels FFmpeg d'une disposition.
AVPixelFormat pixel_format(Layout layout);

// La couleur d'une image ou d'un flux encodés, telle que FFmpeg l'étiquette.
struct AvColor {
  AVColorPrimaries primaries = AVCOL_PRI_BT709;
  AVColorTransferCharacteristic transfer = AVCOL_TRC_BT709;
  AVColorSpace matrix = AVCOL_SPC_BT709;
  AVColorRange range = AVCOL_RANGE_MPEG;
  AVChromaLocation siting = AVCHROMA_LOC_LEFT;
};
AvColor av_color(const ColorInfo& color);
// La couleur d'un flux vidéo de la source, en niveaux vidéo : primaires, transfert, matrice et siting
// de ses étiquettes, ceux qui manquent devinés comme mpv (BT.601 en SD, BT.709 au-delà). Sans HDR10.
ColorInfo color_of(const AVCodecParameters& video);

}  // namespace kirari::exporter
