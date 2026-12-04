// La série et le numéro d'épisode lus dans un nom de fichier d'anime (« [Groupe] Titre - 05 (1080p).mkv »,
// « Titre S02E05.mkv », « Titre.EP05.mkv ») : la question posée à AniList puis AniSkip (aniskip.h). Une
// lecture au mieux, sans liste de groupes ni de séries : un nom mal lu ne trouve rien, il ne trompe pas.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace kirari::app::play {

struct EpisodeName {
  std::string title;  // sans groupe, qualité ni numéro ; le dossier quand le nom n'a que le numéro
  int season = 0;     // 0 : pas écrit
  int episode = 0;    // à partir de 1
  bool film = false;  // un film (« Titre 2025 1080p ») : sans numéro, compté comme l'épisode 1 en ligne
  bool operator==(const EpisodeName&) const = default;
};

// Le titre et l'épisode d'un nom (sans extension) ; sans numéro d'épisode, un film si une année suit le titre
// (« Chainsaw.Man.The.Movie.Reze.Arc.2025.1080p ») ; rien sinon.
std::optional<EpisodeName> episode_name(std::string_view stem, std::string_view folder = {});
std::optional<EpisodeName> file_episode_name(const std::filesystem::path& file);

// Deux fichiers de la même série : un titre et une saison lus dans les deux noms, égaux sans tenir compte de
// la casse. Un dossier mélangé (des épisodes de séries différentes, un film) n'a pas de voisin pour les
// génériques.
bool same_series(const std::filesystem::path& a, const std::filesystem::path& b);

// Ce qu'on cherche dans AniList : le titre, et « Season N » au-delà de la première saison.
std::string series_search(const EpisodeName& name);

}  // namespace kirari::app::play
