// FFmpeg tools internal to the module: av/av_handles.h's ownership and refusals, core/frame.h's colors to
// FFmpeg's. Only export's .cpp files include it.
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

// The FFmpeg pixel format of a layout.
AVPixelFormat pixel_format(Layout layout);

// The color of an encoded image or stream, as FFmpeg tags it.
struct AvColor {
  AVColorPrimaries primaries = AVCOL_PRI_BT709;
  AVColorTransferCharacteristic transfer = AVCOL_TRC_BT709;
  AVColorSpace matrix = AVCOL_SPC_BT709;
  AVColorRange range = AVCOL_RANGE_MPEG;
  AVChromaLocation siting = AVCHROMA_LOC_LEFT;
};
AvColor av_color(const ColorInfo& color);
// The color of a source video stream, in video levels: primaries, transfer, matrix and siting from its tags,
// the missing ones guessed like mpv (BT.601 in SD, BT.709 beyond). Without HDR10.
ColorInfo color_of(const AVCodecParameters& video);

}  // namespace kirari::exporter
