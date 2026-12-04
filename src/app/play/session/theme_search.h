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

// Décode la première piste audio de file (début et fin) en mono 8 kHz et en tire les empreintes. late_frames
// : le compte des images sautées ou manquées de la lecture (FrameStats) ; s'il monte, la lecture du fichier
// ralentit kSlowUs (audio_read.h). Refus : fichier illisible, pas d'audio décodable, durée inconnue,
// Cancelled.
std::expected<EpisodeAudio, Refusal> read_episode_audio(
    const std::filesystem::path& file, const std::stop_token& stop,
    const std::atomic<std::int64_t>* late_frames = nullptr);

// Le début seul (tail vide, tail_from_us et duration_us posés), puis la fin dans le même EpisodeAudio : la
// comparaison dit l'opening avant d'avoir lu les fins. Mêmes refus que read_episode_audio.
std::expected<EpisodeAudio, Refusal> read_episode_head(
    const std::filesystem::path& file, const std::stop_token& stop,
    const std::atomic<std::int64_t>* late_frames = nullptr);
std::expected<void, Refusal> read_episode_tail(const std::filesystem::path& file, EpisodeAudio& episode,
                                               const std::stop_token& stop,
                                               const std::atomic<std::int64_t>* late_frames = nullptr);

struct ThemePair {
  EpisodeThemes first;
  EpisodeThemes second;
};

// L'opening et l'ending communs à deux épisodes, pour chacun d'eux ; rien de trouvé si stop est demandé.
// compare_heads ne remplit que l'opening, compare_tails que l'ending.
ThemePair compare_episodes(const EpisodeAudio& first, const EpisodeAudio& second,
                           const std::stop_token& stop = {});
void compare_heads(ThemePair& pair, const EpisodeAudio& first, const EpisodeAudio& second,
                   const std::stop_token& stop = {});
void compare_tails(ThemePair& pair, const EpisodeAudio& first, const EpisodeAudio& second,
                   const std::stop_token& stop = {});

// L'empreinte du milieu de l'épisode, entre son début et sa fin : un premier épisode joue souvent son opening
// tard, après une longue introduction (Komi-san, épisode 1 : à 17 min 30). Vide pour un épisode court dont le
// début et la fin se touchent. Même refus que read_episode_audio.
std::expected<audio::Fingerprint, Refusal> read_episode_middle(
    const std::filesystem::path& file, const EpisodeAudio& episode, const std::stop_token& stop,
    const std::atomic<std::int64_t>* late_frames = nullptr);

// Ce qui manque encore à first, cherché dans un milieu : le début (pour l'opening) et la fin (pour l'ending)
// de other retrouvés dans middle, le milieu de first (first_has_middle) ou celui de other. Vrai si quelque
// chose a été ajouté.
bool complete_from_middle(ThemePair& pair, const EpisodeAudio& first, const EpisodeAudio& second,
                          const audio::Fingerprint& middle, bool middle_of_first,
                          const std::stop_token& stop = {});

// --- Un générique seul (animethemes.h) ---

inline constexpr std::int64_t kThemeAudioUs = 180'000'000;  // un générique version longue tient en 3 min

// L'empreinte d'un fichier audio de générique, ses kThemeAudioUs premières secondes au plus.
std::expected<audio::Fingerprint, Refusal> read_theme_audio(const std::filesystem::path& file,
                                                            const std::stop_token& stop);
// Où commence le milieu de l'épisode (read_episode_middle).
std::int64_t episode_middle_us(const EpisodeAudio& episode);
// Ce générique retrouvé dans where, qui commence à where_us dans l'épisode ; rien s'il n'y est pas.
std::optional<ThemeRange> find_in(const audio::Fingerprint& where, std::int64_t where_us,
                                  const audio::Fingerprint& theme, const std::stop_token& stop = {});
// Ce générique retrouvé dans le début (opening vrai) ou la fin de l'épisode ; rien s'il n'y est pas.
EpisodeThemes find_theme(const EpisodeAudio& episode, const audio::Fingerprint& theme, bool opening,
                         const std::stop_token& stop = {});

}  // namespace kirari::app::play
