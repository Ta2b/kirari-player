// Outils FFmpeg internes au module : propriété RAII, temps en microsecondes,
// refus nommés depuis un code AVERROR. Seuls les .cpp de media l'incluent.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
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

// Horodatage d'un flux en microsecondes depuis le début du fichier ;
// kNoPts reste kNoPts.
std::int64_t to_us(std::int64_t ts, AVRational time_base, std::int64_t start_us);
// Inverse de to_us, pour viser une position dans un flux. Arrondi vers le bas :
// un seek AVSEEK_FLAG_BACKWARD ne doit jamais viser après la cible.
std::int64_t from_us(std::int64_t us, AVRational time_base, std::int64_t start_us);
// Durée d'un flux en microsecondes, 0 si inconnue ou négative.
std::int64_t duration_to_us(std::int64_t duration, AVRational time_base);

// Calculs aux limites pour les horodatages des conteneurs. La distance peut dépasser INT64_MAX.
std::int64_t add_saturated(std::int64_t a, std::int64_t b);
constexpr std::uint64_t time_distance(std::int64_t a, std::int64_t b) {
  const auto x = static_cast<std::uint64_t>(a), y = static_cast<std::uint64_t>(b);
  return a < b ? y - x : x - y;
}

// A15-01 : une piste dont la chroma n'est pas en 4:2:0 (HEVC RExt 4:4:4, VP9 profils 1 et 3, AV1 High et
// Professional, et sur RTX 50 la HEVC 4:2:2) : NVDEC la décode en yuv444p, p210 ou nv16, que l'ingestion
// TensorRT ne prend pas en mémoire CUDA (NV12, P010, P016 seulement). Le décodage logiciel la convertit. Le
// format de la piste fait foi ; inconnu, le profil.
bool chroma_beyond_420(const AVCodecParameters& av);

}  // namespace kirari::media
