// Opening et ending par comparaison de deux épisodes (theme_search.h) : démultiplexeur et décodeur audio à
// part de la lecture, sortie mono 8 kHz par libswresample, empreinte et passage commun du module audio.
#include "app/play/session/theme_search.h"

#include <array>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <span>
#include <vector>

#include "app/play/player/bridges.h"
#include "audio/common_passage.h"
#include "audio/decoder.h"
#include "core/thread_role.h"
#include "media/demuxer.h"

namespace kirari::app::play {
namespace {

using Clock = std::chrono::steady_clock;

// Le rythme d'une lecture (kThemeBytesPerSecond, kThemeHoldUs).
class Pace {
 public:
  Pace(const media::Demuxer& demuxer, const std::atomic<std::int64_t>* late)
      : demuxer_(demuxer), late_(late), seen_(late != nullptr ? late->load(std::memory_order_relaxed) : 0) {
    restart();
  }

  // Attend ce qu'il faut avant le paquet suivant ; faux si l'arrêt est demandé.
  bool wait(const std::stop_token& stop) {
    if (late_ != nullptr) {
      if (const std::int64_t late = late_->load(std::memory_order_relaxed); late > seen_) {
        seen_ = late;
        if (!sleep(std::chrono::microseconds(kThemeHoldUs), stop)) return false;
        restart();
      }
    }
    const auto due = start_ + std::chrono::microseconds((demuxer_.bytes_read() - start_bytes_) * 1'000'000 /
                                                        kThemeBytesPerSecond);
    if (const auto now = Clock::now(); due > now) return sleep(due - now, stop);
    return !stop.stop_requested();
  }

 private:
  void restart() {
    start_ = Clock::now();
    start_bytes_ = demuxer_.bytes_read();
  }
  // Une attente que l'arrêt interrompt aussitôt.
  static bool sleep(Clock::duration time, const std::stop_token& stop) {
    std::mutex mutex;
    std::condition_variable_any wake;
    std::unique_lock lock(mutex);
    wake.wait_for(lock, stop, time, [] { return false; });
    return !stop.stop_requested();
  }

  const media::Demuxer& demuxer_;
  const std::atomic<std::int64_t>* late_;
  std::int64_t seen_ = 0;
  Clock::time_point start_;
  std::int64_t start_bytes_ = 0;
};

// Le mono 8 kHz de la piste track de from_us à to_us, au plus ; pace : nullptr pour lire sans se retenir.
std::expected<std::vector<float>, Refusal> decode_span(media::Demuxer& demuxer, const media::TrackInfo& track,
                                                       std::int64_t from_us, std::int64_t to_us,
                                                       const std::stop_token& stop, Pace* pace = nullptr) {
  auto codec = audio_codec_info(track);
  if (!codec) return std::unexpected(std::move(codec.error()));
  auto decoder = audio::AudioDecoder::open(
      *codec, audio::PcmFormat{.sample_rate = audio::kFingerprintRate, .channels = 1});
  if (!decoder) return std::unexpected(std::move(decoder.error()));
  if (from_us > 0) {
    if (auto placed = demuxer.seek_file(from_us, track.index); !placed)
      return std::unexpected(std::move(placed.error()));
  }
  const auto wanted =
      static_cast<std::size_t>(static_cast<double>(to_us - from_us) * audio::kFingerprintRate / 1'000'000.0);
  std::vector<float> mono;
  mono.reserve(wanted);
  const auto keep = [&](std::vector<audio::PcmBlock>&& blocks) {
    for (audio::PcmBlock& block : blocks) {
      block.drop_before(from_us, audio::kFingerprintRate);
      for (const float sample : block.samples) {
        if (mono.size() >= wanted) return;
        mono.push_back(sample);
      }
    }
  };
  while (mono.size() < wanted) {
    if (stop.stop_requested() || (pace != nullptr && !pace->wait(stop)))
      return refuse(RefusalCode::Cancelled, "recherche des génériques interrompue");
    auto packet = demuxer.read();
    if (!packet) return std::unexpected(std::move(packet.error()));
    if (!*packet) {  // fin du fichier
      if (auto rest = decoder->drain()) keep(std::move(*rest));
      break;
    }
    if ((*packet)->track != track.index) continue;
    auto blocks = decoder->decode(audio_packet(**packet));
    if (!blocks) continue;  // un paquet abîmé n'arrête pas la recherche
    keep(std::move(*blocks));
  }
  return mono;
}

ThemeRange to_range(double start_s, double end_s, std::int64_t offset_us) {
  return ThemeRange{.start_us = offset_us + static_cast<std::int64_t>(start_s * 1e6),
                    .end_us = offset_us + static_cast<std::int64_t>(end_s * 1e6)};
}

struct OpenedAudio {
  media::Demuxer demuxer;
  media::TrackInfo track;
};

// Le fichier ouvert sur sa première piste audio décodable, seule lue.
std::expected<OpenedAudio, Refusal> open_audio(const std::filesystem::path& file,
                                               const std::stop_token& stop) {
  set_thread_role(ThreadRole::Background);
  auto demuxer = media::Demuxer::open(file, {.attachments = false}, stop);
  if (!demuxer) return std::unexpected(std::move(demuxer.error()));
  const media::TrackInfo* track = nullptr;
  for (const media::TrackInfo& candidate : demuxer->tracks())
    if (candidate.kind == media::TrackKind::Audio && audio_codec_info(candidate)) {
      track = &candidate;
      break;
    }
  if (track == nullptr) return refuse(RefusalCode::TrackUnavailable, "aucune piste audio décodable");
  const media::TrackInfo audio_track = *track;
  const std::array<int, 1> keep{audio_track.index};
  if (auto ok = demuxer->keep_only(keep); !ok) return std::unexpected(std::move(ok.error()));
  return OpenedAudio{std::move(*demuxer), audio_track};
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
  Pace pace(*demuxer, late_frames);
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
