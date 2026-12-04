// L'opening et l'ending d'un épisode sans chapitres, trouvés en comparant son audio à celui d'un épisode
// voisin du dossier (la méthode du plugin Intro Skipper de Jellyfin) : les six
// premières minutes de l'un contre celles de l'autre donnent l'opening, les cinq dernières l'ending
// (audio/common_passage.h). Rien ne sort de la machine ; seul l'audio est décodé, en fond.
#pragma once

#include <atomic>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <stop_token>

#include "app/play/session/chapters.h"
#include "audio/fingerprint.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::int64_t kThemeHeadUs =
    360'000'000;  // l'opening se cherche dans les 6 premières minutes
inline constexpr std::int64_t kThemeTailUs = 300'000'000;  // l'ending dans les 5 dernières

// L'empreinte du début et de la fin d'un épisode.
struct EpisodeAudio {
  audio::Fingerprint head;  // depuis 0
  audio::Fingerprint tail;  // depuis tail_from_us
  std::int64_t tail_from_us = 0;
  std::int64_t duration_us = 0;
};

// La lecture se retient pour ne pas gêner la vidéo : un remux de Blu-ray à 40 Mb/s fait lire près de 3 Go
// pour onze minutes d'audio, pistes vidéo sautées comprises.
inline constexpr std::int64_t kThemeBytesPerSecond = 24LL << 20;  // au plus 24 Mio/s depuis le disque
inline constexpr std::int64_t kThemeHoldUs = 5'000'000;           // à l'arrêt dès qu'une image saute

// Décode la première piste audio de file (début et fin) en mono 8 kHz et en tire les empreintes. late_frames
// : le compte des images sautées ou manquées de la lecture (FrameStats) ; s'il monte, la lecture du fichier
// s'arrête kThemeHoldUs. Refus : fichier illisible, pas d'audio décodable, durée inconnue, Cancelled.
std::expected<EpisodeAudio, Refusal> read_episode_audio(
    const std::filesystem::path& file, const std::stop_token& stop,
    const std::atomic<std::int64_t>* late_frames = nullptr);

struct ThemePair {
  EpisodeThemes first;
  EpisodeThemes second;
};

// L'opening et l'ending communs à deux épisodes, pour chacun d'eux ; rien de trouvé si stop est demandé.
ThemePair compare_episodes(const EpisodeAudio& first, const EpisodeAudio& second,
                           const std::stop_token& stop = {});

// --- Un générique seul (animethemes.h) ---

inline constexpr std::int64_t kThemeAudioUs = 180'000'000;  // un générique version longue tient en 3 min

// L'empreinte d'un fichier audio de générique, ses kThemeAudioUs premières secondes au plus.
std::expected<audio::Fingerprint, Refusal> read_theme_audio(const std::filesystem::path& file,
                                                            const std::stop_token& stop);
// Ce générique retrouvé dans le début (opening vrai) ou la fin de l'épisode ; rien s'il n'y est pas.
EpisodeThemes find_theme(const EpisodeAudio& episode, const audio::Fingerprint& theme, bool opening,
                         const std::stop_token& stop = {});

}  // namespace kirari::app::play
