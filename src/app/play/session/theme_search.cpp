// Opening et ending par comparaison de deux épisodes (theme_search.h) : démultiplexeur et décodeur audio à
// part de la lecture, sortie mono 8 kHz par libswresample, empreinte et passage commun du module audio.
#include "app/play/session/theme_search.h"

#include <algorithm>
#include <future>
#include <optional>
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

std::int64_t head_end_us(std::int64_t duration_us) {
  return std::min(duration_us / 2, kThemeHeadUs);
}

// Un passage de where (qui commence à where_us) retrouvé dans other (à other_us) : les deux plages ; faux
// s'il n'y en a pas.
bool place(const audio::Fingerprint& where, std::int64_t where_us, const audio::Fingerprint& other,
           std::int64_t other_us, std::optional<ThemeRange>& where_range,
           std::optional<ThemeRange>& other_range, const std::stop_token& stop) {
  if (where.bits.empty() || other.bits.empty()) return false;
  const auto passage = audio::longest_common_passage(where, other, {}, stop);
  if (!passage) return false;
  where_range = to_range(passage->a_start, passage->a_end, where_us);
  other_range = to_range(passage->b_start, passage->b_end, other_us);
  return true;
}

}  // namespace

std::expected<EpisodeAudio, Refusal> read_episode_head(const std::filesystem::path& file,
                                                       const std::stop_token& stop,
                                                       const std::atomic<std::int64_t>* late_frames) {
  auto opened = open_audio(file, stop);
  if (!opened) return std::unexpected(std::move(opened.error()));
  const std::int64_t duration = opened->demuxer.duration_us();
  if (duration <= 0) return refuse(RefusalCode::SeekFailed, "durée de l'épisode inconnue");
  // Un épisode court : la moitié chacun, pour que l'ending ne soit pas cherché dans l'opening.
  EpisodeAudio out{.tail_from_us = std::max(duration / 2, duration - kThemeTailUs), .duration_us = duration};
  ReadPace pace(opened->demuxer, late_frames);
  auto head = decode_span(opened->demuxer, opened->track, 0, head_end_us(duration), stop, &pace);
  if (!head) return std::unexpected(std::move(head.error()));
  out.head = audio::fingerprint(*head);
  return out;
}

std::expected<void, Refusal> read_episode_tail(const std::filesystem::path& file, EpisodeAudio& episode,
                                               const std::stop_token& stop,
                                               const std::atomic<std::int64_t>* late_frames) {
  auto opened = open_audio(file, stop);
  if (!opened) return std::unexpected(std::move(opened.error()));
  ReadPace pace(opened->demuxer, late_frames);
  auto tail =
      decode_span(opened->demuxer, opened->track, episode.tail_from_us, episode.duration_us, stop, &pace);
  if (!tail) return std::unexpected(std::move(tail.error()));
  episode.tail = audio::fingerprint(*tail);
  return {};
}

std::expected<EpisodeAudio, Refusal> read_episode_audio(const std::filesystem::path& file,
                                                        const std::stop_token& stop,
                                                        const std::atomic<std::int64_t>* late_frames) {
  // Le début et la fin se lisent en même temps, chacun avec son démultiplexeur : la fin ne dépend que de la
  // durée, connue à l'ouverture.
  auto opened = open_audio(file, stop);
  if (!opened) return std::unexpected(std::move(opened.error()));
  const std::int64_t duration = opened->demuxer.duration_us();
  if (duration <= 0) return refuse(RefusalCode::SeekFailed, "durée de l'épisode inconnue");
  EpisodeAudio tail_part{.tail_from_us = std::max(duration / 2, duration - kThemeTailUs),
                         .duration_us = duration};
  auto tail =
      std::async(std::launch::async, [&] { return read_episode_tail(file, tail_part, stop, late_frames); });
  auto episode = read_episode_head(file, stop, late_frames);
  auto tail_read = tail.get();
  if (!episode) return episode;
  if (!tail_read) return std::unexpected(std::move(tail_read.error()));
  episode->tail = std::move(tail_part.tail);
  return episode;
}

ThemePair compare_episodes(const EpisodeAudio& first, const EpisodeAudio& second,
                           const std::stop_token& stop) {
  ThemePair pair;
  compare_heads(pair, first, second, stop);
  compare_tails(pair, first, second, stop);
  return pair;
}

void compare_heads(ThemePair& pair, const EpisodeAudio& first, const EpisodeAudio& second,
                   const std::stop_token& stop) {
  place(first.head, 0, second.head, 0, pair.first.opening, pair.second.opening, stop);
}

void compare_tails(ThemePair& pair, const EpisodeAudio& first, const EpisodeAudio& second,
                   const std::stop_token& stop) {
  place(first.tail, first.tail_from_us, second.tail, second.tail_from_us, pair.first.ending,
        pair.second.ending, stop);
}

std::expected<audio::Fingerprint, Refusal> read_episode_middle(const std::filesystem::path& file,
                                                               const EpisodeAudio& episode,
                                                               const std::stop_token& stop,
                                                               const std::atomic<std::int64_t>* late_frames) {
  const std::int64_t from = head_end_us(episode.duration_us);
  if (episode.tail_from_us <= from) return audio::Fingerprint{};
  auto opened = open_audio(file, stop);
  if (!opened) return std::unexpected(std::move(opened.error()));
  ReadPace pace(opened->demuxer, late_frames);
  auto mono = decode_span(opened->demuxer, opened->track, from, episode.tail_from_us, stop, &pace);
  if (!mono) return std::unexpected(std::move(mono.error()));
  return audio::fingerprint(*mono);
}

bool complete_from_middle(ThemePair& pair, const EpisodeAudio& first, const EpisodeAudio& second,
                          const audio::Fingerprint& middle, bool middle_of_first,
                          const std::stop_token& stop) {
  const EpisodeAudio& owner = middle_of_first ? first : second;
  const EpisodeAudio& other = middle_of_first ? second : first;
  EpisodeThemes& in_owner = middle_of_first ? pair.first : pair.second;
  EpisodeThemes& in_other = middle_of_first ? pair.second : pair.first;
  const std::int64_t middle_us = head_end_us(owner.duration_us);
  bool added = false;
  // L'opening : le début de l'autre, joué tard dans celui-ci ; l'ending : sa fin, jouée plus tôt.
  if (!pair.first.opening)
    added = place(other.head, 0, middle, middle_us, in_other.opening, in_owner.opening, stop);
  if (!pair.first.ending)
    added =
        place(other.tail, other.tail_from_us, middle, middle_us, in_other.ending, in_owner.ending, stop) ||
        added;
  return added;
}

std::expected<audio::Fingerprint, Refusal> read_theme_audio(const std::filesystem::path& file,
                                                            const std::stop_token& stop) {
  auto opened = open_audio(file, stop);
  if (!opened) return std::unexpected(std::move(opened.error()));
  auto mono = decode_span(opened->demuxer, opened->track, 0, kThemeAudioUs, stop);
  if (!mono) return std::unexpected(std::move(mono.error()));
  return audio::fingerprint(*mono);
}

std::int64_t episode_middle_us(const EpisodeAudio& episode) {
  return head_end_us(episode.duration_us);
}

std::optional<ThemeRange> find_in(const audio::Fingerprint& where, std::int64_t where_us,
                                  const audio::Fingerprint& theme, const std::stop_token& stop) {
  if (where.bits.empty() || theme.bits.empty()) return std::nullopt;
  const auto passage = audio::longest_common_passage(where, theme, {}, stop);
  if (!passage) return std::nullopt;
  return to_range(passage->a_start, passage->a_end, where_us);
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

}  // namespace kirari::app::play
