// L'opening et l'ending d'un épisode retrouvés grâce à AnimeThemes (api.animethemes.moe, base de génériques
// d'anime), en option et éteint par défaut : la série est cherchée par son identifiant MyAnimeList
// (anilist.h), l'audio de son opening et de son ending est téléchargé (quelques Mo, a.animethemes.moe), puis
// retrouvé dans le son de l'épisode par la même empreinte que la comparaison d'épisodes (theme_search.h).
// Ne part sur le réseau que l'identifiant de la série.
//
// Non vérifié de bout en bout : l'API répondait 503 (vérification Cloudflare) depuis la machine de
// développement. Les noms de champs suivent la documentation de l'API (type, episodes, link).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/session/chapters.h"
#include "app/play/session/theme_search.h"
#include "core/types.h"

namespace kirari::app::play {

// Au-delà, ce n'est pas l'audio d'un générique (90 s en Ogg Vorbis font 2 à 3 Mo).
inline constexpr std::int64_t kThemeAudioBytes = std::int64_t{12} << 20;

// --- Questions et réponses (sans réseau) ---

// Le corps JSON de la question GraphQL : les génériques de l'anime d'identifiant MyAnimeList mal_id.
std::string animethemes_query(int mal_id);

struct ThemeAudio {
  bool opening = true;   // OP, sinon ED
  std::string episodes;  // « 1-12 », « 2, 4-6 », vide : toute la série
  std::string link;      // https://a.animethemes.moe/….ogg
  bool operator==(const ThemeAudio&) const = default;
};

// Les audios d'opening et d'ending de la réponse, dans son ordre.
std::vector<ThemeAudio> animethemes_audio(std::string_view answer);
// « 1-12 », « 2, 4-6 », « 13- », vide : l'épisode y est-il ?
bool covers_episode(std::string_view episodes, int episode);
// L'opening (opening vrai) ou l'ending à télécharger pour cet épisode : le premier qui le couvre.
const ThemeAudio* theme_for(const std::vector<ThemeAudio>& themes, bool opening, int episode);

// --- Réseau ---

// Les génériques de l'épisode retrouvés dans son son (mine), puis dans son milieu (middle, lu seulement si
// le début ou la fin ne les a pas ; nul s'il ne se lit pas) : l'opening d'un premier épisode joué tard. work
// : un dossier où poser les audios le temps de les lire. Une série inconnue rend des génériques vides.
using MiddleReader = std::function<const audio::Fingerprint*()>;
std::expected<EpisodeThemes, Refusal> ask_animethemes(int mal_id, int episode, const EpisodeAudio& mine,
                                                      const MiddleReader& middle,
                                                      const std::filesystem::path& work,
                                                      const std::stop_token& stop);

}  // namespace kirari::app::play
