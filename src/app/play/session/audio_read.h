// L'audio d'un fichier lu à part de la lecture, en mono 8 kHz : un démultiplexeur et un décodeur à lui, sur
// la première piste audio décodable. Pour comparer des épisodes (theme_search.h) et caler des sous-titres sur
// la parole (subtitle_sync.h). Rien ne touche à la lecture en cours ; la lecture du fichier se retient
// (ReadPace) pour ne pas lui prendre le disque.
#pragma once

#include <atomic>
#include <chrono>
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

// La lecture se retient pour ne pas gêner la vidéo : un remux de Blu-ray à 40 Mb/s fait lire près de 3 Go
// pour onze minutes d'audio, pistes vidéo sautées comprises.
inline constexpr std::int64_t kReadBytesPerSecond = 24LL << 20;  // au plus 24 Mio/s depuis le disque
inline constexpr std::int64_t kReadHoldUs = 5'000'000;           // à l'arrêt dès qu'une image saute

// Le rythme d'une lecture : au plus kReadBytesPerSecond, et à l'arrêt kReadHoldUs quand late (le compte des
// images sautées ou manquées de la lecture, FrameStats) monte ; late peut être nul.
class ReadPace {
 public:
  ReadPace(const media::Demuxer& demuxer, const std::atomic<std::int64_t>* late);
  // Attend ce qu'il faut avant le paquet suivant ; faux si l'arrêt est demandé.
  bool wait(const std::stop_token& stop);

 private:
  using Clock = std::chrono::steady_clock;
  void restart();

  const media::Demuxer& demuxer_;
  const std::atomic<std::int64_t>* late_;
  std::int64_t seen_ = 0;
  Clock::time_point start_;
  std::int64_t start_bytes_ = 0;
};

struct OpenedAudio {
  media::Demuxer demuxer;
  media::TrackInfo track;
};

// Le fichier ouvert sur sa première piste audio décodable, seule lue. Le fil appelant passe en fond.
std::expected<OpenedAudio, Refusal> open_audio(const std::filesystem::path& file,
                                               const std::stop_token& stop);

// Le mono 8 kHz (audio::kFingerprintRate) de la piste de from_us à to_us, au plus, remis morceau par morceau
// à each ; pace : nul pour lire sans se retenir. Refus : piste sans décodeur, seek refusé, lecture fautive,
// Cancelled.
std::expected<void, Refusal> decode_each(media::Demuxer& demuxer, const media::TrackInfo& track,
                                         std::int64_t from_us, std::int64_t to_us,
                                         const std::stop_token& stop,
                                         const std::function<void(std::span<const float>)>& each,
                                         ReadPace* pace = nullptr);

// Le même mono, gardé en entier.
std::expected<std::vector<float>, Refusal> decode_span(media::Demuxer& demuxer, const media::TrackInfo& track,
                                                       std::int64_t from_us, std::int64_t to_us,
                                                       const std::stop_token& stop, ReadPace* pace = nullptr);

}  // namespace kirari::app::play
