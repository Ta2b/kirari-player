// Opening et ending par comparaison de deux épisodes (theme_search.h) : démultiplexeur et décodeur audio à
// part de la lecture, sortie mono 8 kHz par libswresample, empreinte et passage commun du module audio.
#include "app/play/session/theme_search.h"

#include <vector>

#include "app/play/session/audio_read.h"
#include "audio/common_passage.h"
#include "media/demuxer.h"

namespace kirari::app::play {
namespace {

ThemeRange to_range(double start_s, double end_s, std::int64_t offset_us) {
  return ThemeRange{.start_us = offset_us + static_cast<std::int64_t>(start_s * 1e6),
                    .end_us = offset_us + static_cast<std::int64_t>(end_s * 1e6)};
}

}  // namespace

std::expected<EpisodeAudio, Refusal> read_episode_audio(const std::filesystem::path& file,
                                                        const std::stop_token& stop,
                                                        const std::atomic<std::int64_t>* late_frames) {
  auto opened = open_audio(file, stop);
  if (!opened) return std::unexpected(std::move(opened.error()));
  media::Demuxer* demuxer = &opened->demuxer;
  const media::TrackInfo& audio_track = opened->track;
  const std::int64_t duration = demuxer->duration_us();
  if (duration <= 0) return refuse(RefusalCode::SeekFailed, "durée de l'épisode inconnue");

  EpisodeAudio out{.duration_us = duration};
  ReadPace pace(*demuxer, late_frames);
  // Un épisode court : la moitié chacun, pour que l'ending ne soit pas cherché dans l'opening.
  auto head = decode_span(*demuxer, audio_track, 0, std::min(duration / 2, kThemeHeadUs), stop, &pace);
  if (!head) return std::unexpected(std::move(head.error()));
  out.head = audio::fingerprint(*head);
  out.tail_from_us = std::max(duration / 2, duration - kThemeTailUs);
  auto tail = decode_span(*demuxer, audio_track, out.tail_from_us, duration, stop, &pace);
  if (!tail) return std::unexpected(std::move(tail.error()));
  out.tail = audio::fingerprint(*tail);
  return out;
}

std::expected<audio::Fingerprint, Refusal> read_theme_audio(const std::filesystem::path& file,
                                                            const std::stop_token& stop) {
  auto opened = open_audio(file, stop);
  if (!opened) return std::unexpected(std::move(opened.error()));
  auto mono = decode_span(opened->demuxer, opened->track, 0, kThemeAudioUs, stop);
  if (!mono) return std::unexpected(std::move(mono.error()));
  return audio::fingerprint(*mono);
}

EpisodeThemes find_theme(const EpisodeAudio& episode, const audio::Fingerprint& theme, bool opening,
                         const std::stop_token& stop) {
  EpisodeThemes found;
  const audio::Fingerprint& where = opening ? episode.head : episode.tail;
  const std::int64_t offset = opening ? 0 : episode.tail_from_us;
  if (const auto passage = audio::longest_common_passage(where, theme, {}, stop)) {
    (opening ? found.opening : found.ending) = to_range(passage->a_start, passage->a_end, offset);
  }
  return found;
}

ThemePair compare_episodes(const EpisodeAudio& first, const EpisodeAudio& second,
                           const std::stop_token& stop) {
  ThemePair pair;
  if (const auto opening = audio::longest_common_passage(first.head, second.head, {}, stop)) {
    pair.first.opening = to_range(opening->a_start, opening->a_end, 0);
    pair.second.opening = to_range(opening->b_start, opening->b_end, 0);
  }
  if (const auto ending = audio::longest_common_passage(first.tail, second.tail, {}, stop)) {
    pair.first.ending = to_range(ending->a_start, ending->a_end, first.tail_from_us);
    pair.second.ending = to_range(ending->b_start, ending->b_end, second.tail_from_us);
  }
  return pair;
}

}  // namespace kirari::app::play
