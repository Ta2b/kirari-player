// The only FFmpeg containers and decoders a video opened by the player can reach. Without these lists, the
// file, the most exposed input (an episode from a torrent), would be probed against all of FFmpeg's demuxers
// and decoders, including those of formats no anime uses and where most vulnerabilities fall, and "concat",
// which opens other files of the folder. Lists passed to FFmpeg (format_whitelist, codec_whitelist): a
// missing name makes the file or track refused, like an unknown format.
//
// Adding a name here opens that demuxer or decoder to any file: only for a format that real episodes carry.
#pragma once

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/avstring.h>
}

namespace kirari::av {

// Demuxer names (AVInputFormat::name, including each name of a list like "matroska,webm").
inline constexpr const char* kAllowedDemuxers =
    "matroska,webm,mov,mp4,m4a,3gp,avi,mpegts,mpeg,flv,ogg,asf,ivf,obu,h264,hevc,m4v";

// Decoder names (AVCodec::name): video (with their NVDEC "_cuvid" variants and the attached cover image),
// sound, text subtitles. Image subtitles (pgssub, dvdsub, dvbsub) are not read (media/selection.cpp,
// subtitle_image): their decoders stay closed.
inline constexpr const char* kAllowedDecoders =
    "h264,hevc,av1,libdav1d,vp9,vp8,mpeg1video,mpeg2video,mpeg4,msmpeg4,msmpeg4v2,h263,vc1,wmv3,ffv1,prores,"
    "h264_cuvid,hevc_cuvid,av1_cuvid,vp9_cuvid,vp8_cuvid,mpeg1_cuvid,mpeg2_cuvid,mpeg4_cuvid,vc1_cuvid,"
    "mjpeg,png,"
    "aac,aac_fixed,aac_latm,ac3,ac3_fixed,eac3,dca,truehd,mlp,flac,tta,wavpack,opus,libopus,vorbis,mp3,"
    "mp3float,mp2,mp2float,mp1,mp1float,alac,wmav1,wmav2,wmapro,pcm_s16le,pcm_s16be,pcm_s24le,pcm_s24be,pcm_"
    "s32le,pcm_"
    "s32be,"
    "pcm_f32le,pcm_f32be,pcm_f64le,pcm_u8,pcm_bluray,pcm_dvd,"
    "ass,ssa,subrip,srt,text,webvtt,mov_text";

// Whether a track of this codec can be opened, known before trying.
inline bool decoder_allowed(AVCodecID codec) {
  const AVCodec* decoder = avcodec_find_decoder(codec);
  return decoder != nullptr && av_match_list(decoder->name, kAllowedDecoders, ',') > 0;
}

}  // namespace kirari::av
