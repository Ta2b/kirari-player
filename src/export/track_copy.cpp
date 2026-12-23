// What the containers of an export carry (track_copy.h).
#include "export/track_copy.h"

#include <format>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

namespace kirari::exporter {
namespace {

// A track the container carries as it is, without a refusal at the header. avformat_query_codec accepts
// almost everything in MP4 and MOV, but movenc refuses FLAC and Opus outside MP4, TrueHD everywhere
// ("experimental"), MP3 under 16 kHz in MP4; for subtitles, it only carries mov_text.
bool carried(Container container, const AVCodecParameters& par) {
  const AVOutputFormat* format =
      av_guess_format(std::string(format_name(container)).c_str(), nullptr, nullptr);
  if (format == nullptr || avformat_query_codec(format, par.codec_id, FF_COMPLIANCE_NORMAL) != 1)
    return false;
  if (container == Container::Matroska) return true;
  switch (par.codec_id) {
    case AV_CODEC_ID_AAC:
    case AV_CODEC_ID_AC3:
    case AV_CODEC_ID_EAC3:
    case AV_CODEC_ID_ALAC:
    case AV_CODEC_ID_MOV_TEXT:
      return true;
    case AV_CODEC_ID_MP3:
      return container == Container::Mov || par.sample_rate >= 16'000;
    case AV_CODEC_ID_FLAC:
    case AV_CODEC_ID_OPUS:
    case AV_CODEC_ID_DTS:
      return container == Container::Mp4;
    case AV_CODEC_ID_PCM_S16LE:
    case AV_CODEC_ID_PCM_S16BE:
    case AV_CODEC_ID_PCM_S24LE:
    case AV_CODEC_ID_PCM_S24BE:
      return container == Container::Mov;
    default:
      return false;
  }
}

// No container of the export takes a disc's LPCM, but MKV and MOV take the same samples in plain PCM. Its
// format is only known once a packet has been read.
bool rewritten_pcm(Container container, const AVCodecParameters& par) {
  return (par.codec_id == AV_CODEC_ID_PCM_BLURAY || par.codec_id == AV_CODEC_ID_PCM_DVD) &&
         container != Container::Mp4 && par.sample_rate > 0 && par.ch_layout.nb_channels > 0 &&
         (par.format == AV_SAMPLE_FMT_S16 || par.format == AV_SAMPLE_FMT_S32);
}

// An attachment the MKV can write: a name, and a MIME type given, or deducible from the codec or from a
// font's extension.
bool attachment_ready(const SourceTrack& track) {
  if (track.filename.empty()) return false;
  if (!track.mime_type.empty() || !font_mime_type(track.filename).empty()) return true;
  const AVCodecDescriptor* descriptor =
      track.codec != nullptr ? avcodec_descriptor_get(track.codec->codec_id) : nullptr;
  return descriptor != nullptr && descriptor->mime_types != nullptr;
}

}  // namespace

TrackCopy track_copy(Container container, const SourceTrack& track) {
  if (track.attachment)
    return carries_attachments(container) && attachment_ready(track) ? TrackCopy::AsIs : TrackCopy::LeftOut;
  if (track.codec == nullptr) return TrackCopy::LeftOut;
  const AVCodecParameters& par = *track.codec;
  if (par.codec_type != AVMEDIA_TYPE_AUDIO && par.codec_type != AVMEDIA_TYPE_SUBTITLE)
    return TrackCopy::LeftOut;
  if (carried(container, par)) return TrackCopy::AsIs;
  if (rewritten_pcm(container, par)) return TrackCopy::Pcm;
  return par.codec_id == AV_CODEC_ID_MOV_TEXT ? TrackCopy::SubRip : TrackCopy::LeftOut;
}

std::string left_out_name(const SourceTrack& track) {
  if (track.cover) return "cover image";
  if (track.attachment) return "attachments";
  if (track.codec == nullptr) return {};
  const char* codec = avcodec_get_name(track.codec->codec_id);
  switch (track.codec->codec_type) {
    case AVMEDIA_TYPE_AUDIO:
      return std::format("audio {}", codec);
    case AVMEDIA_TYPE_SUBTITLE:
      return std::format("subtitles {}", codec);
    case AVMEDIA_TYPE_VIDEO:
      return std::format("video {}", codec);
    default:
      return {};
  }
}

std::string_view font_mime_type(std::string_view filename) {
  for (const std::string_view extension : {".ttf", ".TTF", ".ttc", ".TTC"})
    if (filename.ends_with(extension)) return "application/x-truetype-font";
  for (const std::string_view extension : {".otf", ".OTF"})
    if (filename.ends_with(extension)) return "application/vnd.ms-opentype";
  return {};
}

}  // namespace kirari::exporter
