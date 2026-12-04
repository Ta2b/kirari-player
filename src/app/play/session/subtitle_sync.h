// Caler un sous-titre externe sur l'audio de la vidéo (lot 4 du chantier interface ; premier vœu du fil « une
// fonction pour 2026 » de r/Stremio) : la parole de tout l'épisode (audio/speech.h) contre les répliques du
// fichier (audio/subtitle_offset.h, la méthode de ffsubsync). Demandé au menu, fait en fond par
// SubtitleSyncJob pendant que la lecture continue ; le décalage trouvé devient le délai des sous-titres, que
// l'on peut annuler. Rien ne sort de la machine.
#pragma once

#include <expected>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>

#include "audio/subtitle_offset.h"
#include "core/types.h"

namespace kirari::app::play {

// Le plus grand décalage cherché : celui du délai des sous-titres (limits::kSubtitleDelayMs).
inline constexpr std::int64_t kSyncMaxShiftUs = 30'000'000;

// Le décalage qui cale subtitles sur la parole de video. Refus : vidéo sans audio, fichier de sous-titres
// illisible ou vide, calage pas net (TrackUnavailable), Cancelled.
std::expected<audio::OffsetFound, Refusal> sync_to_audio(const std::filesystem::path& video,
                                                         const std::filesystem::path& subtitles,
                                                         const std::stop_token& stop);

// Un calage en fond, un à la fois ; le lecteur lit le résultat à son tour (finished).
class SubtitleSyncJob {
 public:
  SubtitleSyncJob() = default;
  SubtitleSyncJob(const SubtitleSyncJob&) = delete;
  SubtitleSyncJob& operator=(const SubtitleSyncJob&) = delete;

  // Lance le calage ; un calage en cours est arrêté et remplacé.
  void start(std::filesystem::path video, std::filesystem::path subtitles);
  void cancel();
  bool running() const;
  // Le résultat une fois fini, rendu une seule fois.
  std::optional<std::expected<audio::OffsetFound, Refusal>> finished();

 private:
  mutable std::mutex mutex_;
  std::optional<std::expected<audio::OffsetFound, Refusal>> done_;
  bool running_ = false;
  std::jthread worker_;  // en dernier : arrêté et rejoint avant le reste
};

}  // namespace kirari::app::play
