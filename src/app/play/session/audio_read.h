// L'audio d'un fichier lu à part de la lecture, en mono 8 kHz : un démultiplexeur et un décodeur à lui, sur
// la première piste audio décodable. Pour comparer des épisodes (theme_search.h) et caler des sous-titres sur
// la parole (subtitle_sync.h). Rien ne touche à la lecture en cours.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <stop_token>
#include <vector>

#include "core/types.h"
#include "media/demuxer.h"
#include "media/track.h"

namespace kirari::app::play {

struct OpenedAudio {
  media::Demuxer demuxer;
  media::TrackInfo track;
};

// Le fichier ouvert sur sa première piste audio décodable, seule lue. Le fil appelant passe en fond.
std::expected<OpenedAudio, Refusal> open_audio(const std::filesystem::path& file);

// Le mono 8 kHz (audio::kFingerprintRate) de la piste de from_us à to_us, au plus, remis morceau par morceau
// à each. Refus : piste sans décodeur, seek refusé, lecture fautive, Cancelled.
std::expected<void, Refusal> decode_each(media::Demuxer& demuxer, const media::TrackInfo& track,
                                         std::int64_t from_us, std::int64_t to_us,
                                         const std::stop_token& stop,
                                         const std::function<void(std::span<const float>)>& each);

// Le même mono, gardé en entier.
std::expected<std::vector<float>, Refusal> decode_span(media::Demuxer& demuxer, const media::TrackInfo& track,
                                                       std::int64_t from_us, std::int64_t to_us,
                                                       const std::stop_token& stop);

}  // namespace kirari::app::play
