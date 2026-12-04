// L'opening et l'ending d'un épisode sans chapitres, trouvés en comparant son audio à celui d'un épisode
// voisin du dossier (lot 3 du chantier interface ; la méthode du plugin Intro Skipper de Jellyfin) : les six
// premières minutes de l'un contre celles de l'autre donnent l'opening, les cinq dernières l'ending
// (audio/common_passage.h). Rien ne sort de la machine ; seul l'audio est décodé, en fond.
#pragma once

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

// Décode la première piste audio de file (début et fin) en mono 8 kHz et en tire les empreintes. Refus :
// fichier illisible, pas d'audio décodable, durée inconnue, Cancelled.
std::expected<EpisodeAudio, Refusal> read_episode_audio(const std::filesystem::path& file,
                                                        const std::stop_token& stop);

struct ThemePair {
  EpisodeThemes first;
  EpisodeThemes second;
};

// L'opening et l'ending communs à deux épisodes, pour chacun d'eux.
ThemePair compare_episodes(const EpisodeAudio& first, const EpisodeAudio& second);

}  // namespace kirari::app::play
